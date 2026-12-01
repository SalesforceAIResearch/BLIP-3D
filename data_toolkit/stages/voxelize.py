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

"""CPU stage: mesh -> mesh/PBR dumps -> dual grid (shape voxels) -> PBR voxels, per chunk, in node-local scratch.

The voxels are staged under ``<root>/_voxel_staging/<chunk>/`` and the chunk is handed to the ``encode`` queue.
Runs on machines without a GPU. Fixes carried by the TRELLIS.2 toolkit this stage calls:
missing textures are re-linked before dumping, flat base-colour factors are written in sRGB like textures
(``PBR_SRGB_FIX``, on by default), and each asset has a hard time limit so one degenerate mesh cannot stall a chunk.
"""
from __future__ import annotations

import os
import shutil
import time

from ..config import Config
from ..fq import FileQueue
from ._common import (Heartbeat, build_metadata, ensure_dump_blender, rows_of, scratch_dir, tool,
                      write_chunk_metadata)

CHUNK = 100
VOXEL_DIRS = ("dual_grid_512", "dual_grid_1024", "pbr_voxels_512")


def staging(cfg: Config, name: str) -> str:
    return os.path.join(cfg.root, "_voxel_staging", os.path.splitext(name)[0])


def done(cfg: Config) -> set:
    from ._common import SHAPE_ENC
    d = os.path.join(cfg.root, f"shape_latents/{SHAPE_ENC}_512")
    return {f[:-4] for f in os.listdir(d)} if os.path.isdir(d) else set()


def process(q: FileQueue, claimed: str, cfg: Config) -> bool:
    name, rows = q.name(claimed), rows_of(q, claimed)
    enc_q = FileQueue(cfg.queue_dir("encode"), cfg.stale_s)
    backlog = int(os.environ.get("B3D_ENCODE_BACKLOG", "400"))
    while enc_q.backlog() > backlog:        # do not outrun the encoders: staged voxels are large
        q.touch(claimed)
        time.sleep(30)
    ensure_dump_blender()
    root = scratch_dir(cfg, "vox_" + os.path.splitext(name)[0])
    inst = write_chunk_metadata(root, rows)
    workers = os.environ.get("B3D_DUMP_WORKERS", "4")
    shape_res = os.environ.get("B3D_SHAPE_RES", "512,1024")
    common = ["--root", root, "--instances", inst, "--rank", "0", "--world_size", "1"]
    limits = {"TRELLIS_DUAL_GRID_TIMEOUT": os.environ.get("TRELLIS_DUAL_GRID_TIMEOUT", "300"),
              "TRELLIS_VOXELIZE_TIMEOUT": os.environ.get("TRELLIS_VOXELIZE_TIMEOUT", "900")}
    try:
        with open(os.path.join(root, "stage.log"), "w") as log, Heartbeat(q, claimed):
            src = ["--download_root", cfg.root]
            tool(cfg, "dump_mesh.py", common + src + ["--max_workers", workers], log)
            build_metadata(cfg, root, log)
            tool(cfg, "dump_pbr.py", common + src + ["--max_workers", workers], log)
            build_metadata(cfg, root, log)
            tool(cfg, "dual_grid.py", common + ["--resolution", shape_res, "--max_workers", "1"], log,
                 cpu_only=True, extra_env=limits)
            build_metadata(cfg, root, log)
            tool(cfg, "voxelize_pbr.py", common + ["--resolution", "512", "--max_workers", "1"], log,
                 cpu_only=True, extra_env=limits)
            build_metadata(cfg, root, log)
        sd = staging(cfg, name)
        shutil.rmtree(sd, ignore_errors=True)
        os.makedirs(sd)
        staged = 0
        for d in VOXEL_DIRS:
            if os.path.isdir(os.path.join(root, d)):
                shutil.copytree(os.path.join(root, d), os.path.join(sd, d))
                staged += sum(f.endswith(".vxz") for f in os.listdir(os.path.join(sd, d)))
        if not staged:
            shutil.copy(os.path.join(root, "stage.log"), os.path.join(cfg.queue_dir("voxelize"), f"{name}.log"))
            shutil.rmtree(sd, ignore_errors=True)
            return False
        shutil.copy(os.path.join(root, "metadata.csv"), sd)
        with open(os.path.join(sd, "chunk.csv"), "w") as f:
            f.write("\n".join(f"{s},{lp}" for s, lp in rows) + "\n")
        enc_q.put(name, [f"{s},{lp}" for s, lp in rows])
        print(f"[voxelize] {name}: {staged} voxel files staged", flush=True)
        return True
    finally:
        shutil.rmtree(root, ignore_errors=True)
