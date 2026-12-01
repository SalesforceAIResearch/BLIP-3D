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

"""GPU stage: staged voxels -> shape latents (512, 1024), PBR latent (512), sparse-structure latent (64).

One worker per GPU (set ``CUDA_VISIBLE_DEVICES``). The encoders run in small subprocess batches: a degenerate asset
that crashes the CUDA context costs its batch, not the chunk. Latents are published to the dataset root in the
TRELLIS.2 layout and the staged voxels are deleted.
"""
from __future__ import annotations

import os
import shutil

from ..config import Config
from ..fq import FileQueue
from ._common import SHAPE_ENC, SS_ENC, TEX_ENC, Heartbeat, build_metadata, rows_of, scratch_dir, tool
from .voxelize import VOXEL_DIRS, staging


def _batched(cfg: Config, script: str, extra, root: str, shas, log, batch: int, timeout: float) -> None:
    for i in range(0, len(shas), batch):
        part = os.path.join(root, f"_batch_{i}.txt")
        with open(part, "w") as f:
            f.write("\n".join(shas[i:i + batch]))
        rc = tool(cfg, script, ["--root", root, "--instances", part, "--rank", "0", "--world_size", "1"] + extra, log,
                  dataset=False, timeout=timeout)
        if rc != 0:
            log.write(f"\n[data_toolkit] {script} batch at {i} failed (rc {rc}); continuing\n")
            log.flush()


def latent_dirs(with_1024: bool = True):
    d = [f"shape_latents/{SHAPE_ENC}_512", f"pbr_latents/{TEX_ENC}_512", f"ss_latents/{SS_ENC}_64"]
    return d + ([f"shape_latents/{SHAPE_ENC}_1024"] if with_1024 else [])


def process(q: FileQueue, claimed: str, cfg: Config) -> bool:
    name, rows = q.name(claimed), rows_of(q, claimed)
    sd = staging(cfg, name)
    if not os.path.isdir(sd):
        print(f"[encode] {name}: no staged voxels", flush=True)
        return False
    shas = [s for s, _ in rows]
    batch = int(os.environ.get("B3D_ENCODE_BATCH", "50"))
    timeout = float(os.environ.get("B3D_ENCODE_TIMEOUT", "600"))
    root = scratch_dir(cfg, "enc_" + os.path.splitext(name)[0])
    try:
        shutil.copy(os.path.join(sd, "metadata.csv"), root)
        for d in VOXEL_DIRS:
            if os.path.isdir(os.path.join(sd, d)):
                shutil.copytree(os.path.join(sd, d), os.path.join(root, d))
        has_1024 = os.path.isdir(os.path.join(root, "dual_grid_1024"))
        with open(os.path.join(root, "stage.log"), "w") as log, Heartbeat(q, claimed):
            build_metadata(cfg, root, log)
            _batched(cfg, "encode_shape_latent.py", ["--resolution", "512"], root, shas, log, batch, timeout)
            build_metadata(cfg, root, log)
            if has_1024:
                _batched(cfg, "encode_shape_latent.py", ["--resolution", "1024"], root, shas, log, batch, timeout)
                build_metadata(cfg, root, log)
            _batched(cfg, "encode_pbr_latent.py", ["--resolution", "512"], root, shas, log, batch, timeout)
            # the sparse structure is the occupancy of the shape latent's coordinates (the 1024 one when present)
            src = f"{SHAPE_ENC}_{1024 if has_1024 else 512}"
            _batched(cfg, "encode_ss_latent.py", ["--shape_latent_name", src, "--resolution", "64"], root, shas, log,
                     batch, timeout)
        published = 0
        for d in latent_dirs(has_1024):
            src_d, dst_d = os.path.join(root, d), os.path.join(cfg.root, d)
            if not os.path.isdir(src_d):
                continue
            os.makedirs(dst_d, exist_ok=True)
            for f in os.listdir(src_d):
                if f.endswith(".npz"):
                    shutil.move(os.path.join(src_d, f), os.path.join(dst_d, f))
                    published += 1
        have = set(os.listdir(os.path.join(cfg.root, f"shape_latents/{SHAPE_ENC}_512"))) \
            if os.path.isdir(os.path.join(cfg.root, f"shape_latents/{SHAPE_ENC}_512")) else set()
        ok = sum(f"{s}.npz" in have for s in shas)
        print(f"[encode] {name}: {ok}/{len(shas)} assets, {published} latent files", flush=True)
        if not ok:
            shutil.copy(os.path.join(root, "stage.log"), os.path.join(cfg.queue_dir("encode"), f"{name}.log"))
            return False
        shutil.rmtree(sd, ignore_errors=True)
        return True
    finally:
        shutil.rmtree(root, ignore_errors=True)
