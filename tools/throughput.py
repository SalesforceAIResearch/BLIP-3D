#!/usr/bin/env python
# Copyright (c) 2026, Salesforce, Inc.
# SPDX-License-Identifier: CC-BY-NC-4.0
#
# Licensed under the Creative Commons Attribution-NonCommercial 4.0
# International License (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
#     https://creativecommons.org/licenses/by-nc/4.0/legalcode
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Throughput profile of one training config on one GPU: where a step spends its time, samples/s, tokens/s, MFU.

    python tools/throughput.py configs/train/s2_shape.yaml --steps 40
    python tools/throughput.py configs/train/s2_shape.yaml --attn flash_attn        # FlashAttention-2 instead of 3
    python tools/throughput.py configs/train/s2_shape.yaml --no-fused               # stock norm/modulate kernels
    python tools/throughput.py configs/train/s2_shape.yaml --no-prefetch            # encode the condition in line

It builds the model and the data exactly as ``tools/train.py`` does and runs forward + backward on real batches.
No optimizer step, no checkpoint, no logging service; nothing is written unless ``--out`` is given. The numbers are
per GPU and leave out what only exists in a multi-GPU run (gradient all-reduce, rank skew).

Step time is split into
  data     waiting for the dataloader (0 when the workers keep up)
  cond     the frozen Qwen3-VL + DINOv3 encode. With the prefetch on, this is only the part of the encode that the
           previous step did not hide.
  model    forward + backward of the trainable module

MFU = achieved model FLOP/s over the GPU's peak (``--peak-tflops``, default 989 for H100/H200 bf16). Model FLOPs are
counted analytically, for the flow only, as 3 x forward (forward + backward; recomputation by gradient checkpointing
is not counted):
  forward = 2 * (linear weights of the flow) * tokens
          + per block 4 * d * sum_b n_b^2          self-attention
          + per block 4 * d * sum_b n_b * m_b      cross-attention to m_b condition tokens
It is an estimate for comparing settings on the same config, not a hardware benchmark. Reported for the
single-flow stages (S1, S2); the unified model (S3) reports times and throughput only.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, key.sub=value")
    ap.add_argument("--steps", type=int, default=40, help="measured steps")
    ap.add_argument("--warmup", type=int, default=5, help="steps run before measuring")
    ap.add_argument("--attn", default=None, help="attention backend (default flash_attn_3; flash_attn = FA2)")
    ap.add_argument("--no-fused", action="store_true", help="disable the fused Triton norm-modulate / gate kernels")
    ap.add_argument("--no-prefetch", action="store_true", help="encode the condition in line with the step")
    ap.add_argument("--peak-tflops", type=float, default=989.0)
    ap.add_argument("--out", default=None, help="write the result as JSON")
    return ap.parse_args()


A = parse()

from blip3d.utils import backend  # noqa: E402

backend.setup("train", attn=A.attn)
if A.no_fused:
    os.environ["FUSED_MODULATE"] = "0"      # read by trellis2 at import

import torch  # noqa: E402

from blip3d.cond.assemble import collate as cond_collate  # noqa: E402
from blip3d.cond.encoder import DINO_DEFAULT, QWEN_DEFAULT, CondEncoder  # noqa: E402
from blip3d.data.collate import to_sparse  # noqa: E402
from blip3d.train.config import load_config  # noqa: E402
from blip3d.train.prefetch import LiveCondPrefetch  # noqa: E402
from blip3d.utils.paths import get_paths, resolve_hf_snapshot  # noqa: E402


class InlineCond:
    """The condition encoded inside the step (what the prefetch replaces)."""

    def __init__(self, dl, enc, device):
        self.dl, self.enc, self.device = dl, enc, device

    def __iter__(self):
        for batch in self.dl:
            batch["cond"] = cond_collate(self.enc.encode(batch.pop("prep")), device=self.device)
            yield batch


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def to_device(v, dev):
    if torch.is_tensor(v):
        return v.to(dev, non_blocking=True)
    if hasattr(v, "feats") and hasattr(v, "to"):
        return v.to(dev)
    return v


def flow_dims(flow):
    lin = sum(m.weight.numel() for m in flow.modules() if isinstance(m, torch.nn.Linear))
    return lin, int(flow.model_channels), int(flow.num_blocks)


def tokens_of(batch, kind):
    """Per-sample token counts of the flow's input."""
    if kind == "ss":
        B = batch["ss"].shape[0]
        return [int(batch["ss"][0, 0].numel())] * B
    st = batch["shape" if kind == "shape" else "tex"]
    B = len(batch["ids"])
    return torch.bincount(st.coords[:, 0].long(), minlength=B).tolist()


def main():
    r = load_config(A.config, A.set)
    r.init, r.resume = None, None      # speed does not depend on the weights: start from the released flow
    paths = get_paths()
    dev = "cuda"
    qwen = resolve_hf_snapshot(QWEN_DEFAULT, paths.hf_cache)
    dino = resolve_hf_snapshot(DINO_DEFAULT, paths.hf_cache)

    if r.stage == "s3":
        from blip3d.train.build_unified import build_unified_trainable
        model = build_unified_trainable(r, paths.trellis2_ckpt)
    else:
        from blip3d.train.build import build_tower
        model = build_tower(r, paths.trellis2_ckpt)
    if os.environ.get("BLIP3D_MEM_GB"):        # cap this process when the GPU is shared
        tot_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, float(os.environ["BLIP3D_MEM_GB"]) / tot_gb), 0)
    model.to(dev).train()

    from blip3d.data import build_mixture
    mix = build_mixture(r.data_path(), per_gpu_bs=r.compute.per_gpu_bs, seed=r.seed, resume_step=0,
                        compat_replay=r.compat.data_replay, align_points=r.road, qwen_path=qwen)
    gc.collect()
    gc.freeze()
    dl = torch.utils.data.DataLoader(mix.dataset, batch_size=r.compute.per_gpu_bs, collate_fn=mix.collate_fn,
                                     num_workers=mix.num_workers)
    enc = CondEncoder(qwen, dino, device=dev, full_model_hidden=r.compat.full_model_hidden)
    loader = InlineCond(dl, enc, dev) if A.no_prefetch else LiveCondPrefetch(dl, enc, dev)

    tower = r.stage != "s3"
    if tower:
        lin, d, nblk = flow_dims(model.flow)
    params = [p for p in model.parameters() if p.requires_grad]
    rows = []
    torch.cuda.reset_peak_memory_stats()
    it = iter(loader)
    t_prev = sync()
    for step in range(A.warmup + A.steps):
        # the prefetch launches the next batch's encode inside next(); what is left of the encode when the step
        # needs it shows up as wait time here, together with the dataloader wait
        batch = next(it)
        t_data = sync()
        batch = {k: to_device(v, dev) for k, v in to_sparse(batch).items()}
        t_in = sync()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with model.memory_context() if hasattr(model, "memory_context") else torch.enable_grad():
                loss, _ = model(batch)
        loss.backward()
        for p in params:
            p.grad = None
        t_end = sync()
        row = {"fetch": t_data - t_prev, "model": t_end - t_in, "step": t_end - t_prev,
               "B": len(batch["ids"]), "task": batch.get("task")}
        if tower:
            n = tokens_of(batch, r.tower)
            m = batch["cond"]["qwen_mask"].sum(1).tolist() if "qwen_mask" in batch["cond"] else None
            row["tokens"] = sum(n)
            row["n"], row["m"] = n, m
        rows.append(row)
        t_prev = t_end
    rows = rows[A.warmup:]

    S = len(rows)
    tot = sum(x["step"] for x in rows)
    res = {
        "config": r.name, "stage": r.stage, "tower": r.tower, "per_gpu_bs": r.compute.per_gpu_bs,
        "attn": os.environ["ATTN_BACKEND"], "fused": os.environ.get("FUSED_MODULATE", "1") == "1",
        "prefetch": not A.no_prefetch, "steps": S, "gpu": torch.cuda.get_device_name(0),
        "step_s": tot / S,
        "fetch_s": sum(x["fetch"] for x in rows) / S,
        "model_s": sum(x["model"] for x in rows) / S,
        "samples_per_s": sum(x["B"] for x in rows) / tot,
        "peak_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
    }
    if tower:
        res["tokens_per_s"] = sum(x["tokens"] for x in rows) / tot
        res["tokens_per_sample"] = sum(x["tokens"] for x in rows) / sum(x["B"] for x in rows)
    print(f"\n[throughput] {r.name} | bs {res['per_gpu_bs']} | attn {res['attn']} | fused {res['fused']} | "
          f"prefetch {res['prefetch']} | {res['gpu']}")
    print(f"  step   {res['step_s'] * 1e3:8.1f} ms   = fetch (data + unhidden cond encode) "
          f"{res['fetch_s'] * 1e3:.1f} ms + model {res['model_s'] * 1e3:.1f} ms")
    print(f"  {res['samples_per_s']:.2f} samples/s" + (f"   {res['tokens_per_s'] / 1e3:.1f}k tokens/s   "
          f"({res['tokens_per_sample']:.0f} tokens/sample)" if tower else ""))
    print(f"  peak memory {res['peak_mem_gb']:.1f} GB")
    if A.out:
        json.dump(res, open(A.out, "w"), indent=2)
    return res, rows, (lin, d, nblk) if tower else None


def mfu(res, rows, dims, cond_tokens):
    lin, d, nblk = dims
    fwd = 0.0
    for x in rows:
        n = x["n"]
        m = cond_tokens(x)
        fwd += 2.0 * lin * sum(n)
        fwd += nblk * 4.0 * d * sum(a * a for a in n)
        fwd += nblk * 4.0 * d * sum(a * b for a, b in zip(n, m))
    flops = 3.0 * fwd
    tot = res["step_s"] * res["steps"]
    return flops / tot / 1e12


if __name__ == "__main__":
    res, rows, dims = main()
    if dims is not None:
        # condition length per sample: the assembled sequence is not kept on the batch, so use the encoder's token
        # count when present and fall back to 0 (drops the cross-attention term)
        def cond_tokens(x):
            return x["m"] if x.get("m") else [0] * len(x["n"])
        t = mfu(res, rows, dims, cond_tokens)
        res["achieved_tflops"], res["mfu"] = t, t / A.peak_tflops
        print(f"  model FLOP/s {t:.0f} TFLOP/s   MFU {100 * t / A.peak_tflops:.1f}% of {A.peak_tflops:.0f}")
        if A.out:
            json.dump(res, open(A.out, "w"), indent=2)
