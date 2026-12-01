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

"""BLIP-3D data toolkit.

    python -m data_toolkit index    --root DATA [--raw raw]         # hash the meshes under DATA/raw -> metadata.csv
    python -m data_toolkit seed     STAGE --root DATA               # cut the pending assets into queue chunks
    python -m data_toolkit work     STAGE --root DATA               # one worker; run as many as you like, anywhere
    python -m data_toolkit run      STAGE --root DATA --workers 8 [--gpus 0,1,2,3]   # N workers on this machine
    python -m data_toolkit status   --root DATA
    python -m data_toolkit retry    STAGE --root DATA               # failed chunks back to the queue
    python -m data_toolkit collect  --root DATA                     # merge scores and captions
    python -m data_toolkit select   --root DATA --out keep.txt      # the BLIP-3D quality filter
    python -m data_toolkit manifest --root DATA --out train.jsonl [--only keep.txt]

Conversion stages: ``voxelize`` (CPU) -> ``encode`` (GPU, fed by voxelize), and ``render`` (CPU or GPU), independent
of the two. Scoring stages, all on the renders and one GPU per worker: ``aesthetic``, ``judge``,
``caption_holistic``, ``caption_texture``, ``consistency`` (also needs the latents).
One machine and many machines use the same commands: every worker claims chunks from ``DATA/_queue/STAGE`` by atomic
rename, so the only requirement for a cluster is that all nodes see ``DATA``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

from .config import Config
from .fq import FileQueue

STAGES = ("voxelize", "encode", "render", "aesthetic", "judge", "caption_holistic", "caption_texture", "consistency")
NEEDS_RENDERS = STAGES[3:]
SYNTH = ("synth_gen", "synth_qc", "synth_recon")
MESH_EXT = (".glb", ".gltf", ".fbx", ".obj", ".blend", ".ply", ".stl", ".usdz", ".dae")


def _stage(name: str):
    import importlib
    return importlib.import_module(f".stages.{name}", __package__)


def _metadata(cfg: Config):
    p = os.path.join(cfg.root, "metadata.csv")
    if not os.path.exists(p):
        sys.exit(f"{p} not found: run `python -m data_toolkit index --root {cfg.root}` first")
    rows = []
    with open(p) as f:
        head = f.readline().strip().split(",")
        i_sha, i_lp = head.index("sha256"), head.index("local_path")
        for line in f:
            c = line.rstrip("\n").split(",")
            if len(c) > max(i_sha, i_lp) and c[i_lp]:
                rows.append((c[i_sha], c[i_lp]))
    return rows


def _listdir(p: str) -> set:
    return set(os.listdir(p)) if os.path.isdir(p) else set()


def cmd_index(a):
    cfg = Config.load(a.root)
    raw = os.path.join(cfg.root, a.raw)
    out = os.path.join(cfg.root, "metadata.csv")
    seen = {}
    if os.path.exists(out):
        seen = {lp: sha for sha, lp in _metadata(cfg)}
    n_new = 0
    for d, _, files in os.walk(raw):
        for fn in files:
            if not fn.lower().endswith(MESH_EXT):
                continue
            lp = os.path.relpath(os.path.join(d, fn), cfg.root)
            if lp in seen:
                continue
            h = hashlib.sha256()
            with open(os.path.join(d, fn), "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            seen[lp] = h.hexdigest()
            n_new += 1
    by_sha = {}
    for lp, sha in sorted(seen.items()):
        by_sha.setdefault(sha, lp)          # byte-identical files are one asset
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        f.write("sha256,local_path\n")
        for sha, lp in by_sha.items():
            f.write(f"{sha},{lp}\n")
    os.replace(tmp, out)
    print(f"{out}: {len(by_sha)} assets ({n_new} new files hashed, {len(seen) - len(by_sha)} duplicates dropped)")


def cmd_seed(a):
    cfg = Config.load(a.root)
    rows = _metadata(cfg)
    if a.stage == "encode":
        sys.exit("encode chunks are produced by the voxelize stage; seed voxelize instead")
    if a.stage in SYNTH:
        sys.exit("synthetic data is seeded from prompts: python -m data_toolkit synth-seed --root DATA --prompts FILE")
    if a.only:
        only = {l.strip() for l in open(a.only) if l.strip()}
        rows = [r for r in rows if r[0] in only]
    mod = _stage(a.stage)
    done = mod.done(cfg)
    todo = [r for r in rows if r[0] not in done]
    if a.stage in NEEDS_RENDERS:            # scoring reads the conditioning renders
        rendered = _stage("render").done(cfg)
        todo = [r for r in todo if r[0] in rendered]
    size = a.chunk or mod.CHUNK
    q = FileQueue(cfg.queue_dir(a.stage), cfg.stale_s)
    known, n = q.known(), 0
    for i in range(0, len(todo), size):
        part = todo[i:i + size]
        name = hashlib.sha1("".join(s for s, _ in part).encode()).hexdigest()[:16] + ".txt"
        if name in known:
            continue                        # the same chunk is already queued, running or finished
        q.put(name, [f"{s},{lp}" for s, lp in part])
        n += 1
    print(f"{a.stage}: {len(rows)} assets, {len(done & {r[0] for r in rows})} already done, "
          f"{n} chunks of up to {size} queued")


def cmd_synth_seed(a):
    """Rows of a prompt file -> synth_gen chunks. Rows whose latent exists are skipped; ``qwen`` rows go to their own
    chunks so a worker never needs both generators."""
    cfg = Config.load(a.root)
    q = FileQueue(cfg.queue_dir("synth_gen"), cfg.stale_s)
    known, n, n_rows, skipped = q.known(), 0, 0, 0
    have = _listdir(os.path.join(cfg.root, "latent"))
    groups = {}
    for line in open(a.prompts):
        if not line.strip():
            continue
        r = json.loads(line)
        if "uid" not in r:
            r["uid"] = hashlib.sha1(f"{r.get('concept')}|{r['prompt']}|{r.get('vi', 0)}".encode()).hexdigest()[:20]
        if r["uid"] in have:
            skipped += 1
            continue
        groups.setdefault(r.get("gen_model", "zimage"), []).append(r)
    for model, rows in groups.items():
        for i in range(0, len(rows), a.chunk):
            part = rows[i:i + a.chunk]
            name = f"{model}_" + hashlib.sha1("".join(r["uid"] for r in part).encode()).hexdigest()[:16] + ".jsonl"
            if name in known:
                continue
            q.put(name, [json.dumps(r) for r in part])
            n, n_rows = n + 1, n_rows + len(part)
    print(f"synth_gen: {n_rows} rows in {n} chunks queued ({skipped} already reconstructed)")


def cmd_work(a):
    cfg = Config.load(a.root)
    q = FileQueue(cfg.queue_dir(a.stage), cfg.stale_s)
    process = _stage(a.stage).process
    idle_since = None
    while True:
        q.reclaim_stale()
        claimed = q.claim()
        if claimed is None:
            idle_since = idle_since or time.time()
            if time.time() - idle_since >= a.idle_exit:
                print(f"[{a.stage}] queue empty for {a.idle_exit:.0f}s; exit", flush=True)
                return
            time.sleep(min(20.0, max(1.0, a.idle_exit)))
            continue
        idle_since = None
        try:
            ok = bool(process(q, claimed, cfg))
        except Exception as e:              # one bad chunk must not take the worker down
            print(f"[{a.stage}] {q.name(claimed)}: {type(e).__name__}: {e}", flush=True)
            ok = False
        q.finish(claimed, ok)


def cmd_run(a):
    gpus = [g for g in (a.gpus or "").split(",") if g]
    procs = []
    for i in range(a.workers):
        env = dict(os.environ)
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = gpus[i % len(gpus)]
        procs.append(subprocess.Popen([sys.executable, "-m", "data_toolkit", "work", a.stage, "--root", a.root,
                                       "--idle-exit", str(a.idle_exit)], env=env))
        time.sleep(a.stagger)               # staggered starts: N simultaneous model loads thrash shared storage
    sys.exit(max(p.wait() for p in procs))


def cmd_status(a):
    cfg = Config.load(a.root)
    for s in STAGES + SYNTH:
        if os.path.isdir(cfg.queue_dir(s)):
            c = FileQueue(cfg.queue_dir(s), cfg.stale_s).counts()
            print(f"{s:17s} " + "  ".join(f"{k} {v}" for k, v in c.items()))


def cmd_retry(a):
    cfg = Config.load(a.root)
    print(f"{a.stage}: {FileQueue(cfg.queue_dir(a.stage), cfg.stale_s).retry_failed()} chunks back in the queue")


def cmd_collect(a):
    from .collect import collect
    cfg = Config.load(a.root)
    print(f"{cfg.root}/scores.jsonl, captions.jsonl: " + ", ".join(f"{k} {v}" for k, v in collect(cfg.root).items()))


def cmd_select(a):
    from .collect import select
    cfg = Config.load(a.root)
    r = select(cfg.root, a.out, min_aesthetic=None if a.no_aesthetic else a.min_aesthetic, vlm=not a.no_vlm,
               consistency=not a.no_consistency)
    print(f"{a.out}: kept {r['kept']} of {r['scored']} scored assets; dropped " +
          ", ".join(f"{k} {v}" for k, v in r["dropped"].items()))


def cmd_manifest(a):
    from .stages._common import SHAPE_ENC, SS_ENC, TEX_ENC
    cfg = Config.load(a.root)
    d_ss, d_sh = os.path.join(cfg.root, f"ss_latents/{SS_ENC}_64"), os.path.join(cfg.root, f"shape_latents/{SHAPE_ENC}_512")
    d_pbr, d_r = os.path.join(cfg.root, f"pbr_latents/{TEX_ENC}_512"), os.path.join(cfg.root, "renders_cond")
    ss, sh, pbr, rend = _listdir(d_ss), _listdir(d_sh), _listdir(d_pbr), _listdir(d_r)
    captions = {}
    only = {l.strip() for l in open(a.only) if l.strip()} if a.only else None
    scores = {}
    if os.path.exists(os.path.join(cfg.root, "scores.jsonl")):
        for line in open(os.path.join(cfg.root, "scores.jsonl")):
            r = json.loads(line)
            scores[r["sha256"]] = r
    cap_path = a.captions or (os.path.join(cfg.root, "captions.jsonl")
                              if os.path.exists(os.path.join(cfg.root, "captions.jsonl")) else None)
    if cap_path:
        for line in open(cap_path):
            r = json.loads(line)
            captions[r["sha256"]] = r["captions"]
    n = n_tex = 0
    with open(a.out, "w") as f:
        for sha, _ in _metadata(cfg):
            k = f"{sha}.npz"
            if k not in ss or k not in sh or sha not in rend or (only is not None and sha not in only):
                continue
            row = {"sha256": sha, "ss_latent_64": os.path.join(d_ss, k), "shape_latent_512": os.path.join(d_sh, k),
                   "renders_dir": os.path.join(d_r, sha), "n_views": 16}
            if k in pbr:
                row["pbr_latent_512"] = os.path.join(d_pbr, k)
                n_tex += 1
            if sha in captions:
                row["captions"] = captions[sha]
            sc = scores.get(sha, {})
            if sc.get("aesthetic_score") is not None:
                row["aesthetic_score"] = sc["aesthetic_score"]
            if "vlm" in sc:
                row["vlm"] = sc["vlm"]
            f.write(json.dumps(row) + "\n")
            n += 1
    print(f"{a.out}: {n} assets ({n_tex} with a PBR latent, {sum(1 for _ in captions)} captions available)")


def main():
    ap = argparse.ArgumentParser(prog="python -m data_toolkit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, stage=False):
        p = sub.add_parser(name)
        if stage:
            p.add_argument("stage", choices=STAGES + SYNTH)
        p.add_argument("--root", required=True, help="dataset directory (shared by all workers)")
        p.set_defaults(fn=fn)
        return p

    add("index", cmd_index).add_argument("--raw", default="raw", help="mesh directory, relative to --root")
    p = add("seed", cmd_seed, True)
    p.add_argument("--chunk", type=int, default=None, help="assets per chunk")
    p.add_argument("--only", default=None, help="file of sha256 to restrict to, one per line")
    add("work", cmd_work, True).add_argument("--idle-exit", type=float, default=1800,
                                             help="exit after the queue has been empty this many seconds")
    p = add("run", cmd_run, True)
    p.add_argument("--workers", type=int, required=True)
    p.add_argument("--gpus", default=None, help="comma-separated GPU ids, assigned to workers in turn")
    p.add_argument("--idle-exit", type=float, default=1800)
    p.add_argument("--stagger", type=float, default=2.0, help="seconds between worker starts")
    p = add("synth-seed", cmd_synth_seed)
    p.add_argument("--prompts", required=True, help="jsonl of {concept, prompt, gen_model, vi}")
    p.add_argument("--chunk", type=int, default=40)
    add("status", cmd_status)
    add("retry", cmd_retry, True)
    p = add("manifest", cmd_manifest)
    p.add_argument("--out", required=True)
    p.add_argument("--captions", default=None, help="jsonl of {sha256, captions}; default <root>/captions.jsonl")
    p.add_argument("--only", default=None, help="file of sha256 to keep (the output of `select`)")
    add("collect", cmd_collect)
    p = add("select", cmd_select)
    p.add_argument("--out", required=True, help="file of selected sha256")
    p.add_argument("--min-aesthetic", type=float, default=4.5)
    p.add_argument("--no-aesthetic", action="store_true")
    p.add_argument("--no-vlm", action="store_true")
    p.add_argument("--no-consistency", action="store_true")
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
