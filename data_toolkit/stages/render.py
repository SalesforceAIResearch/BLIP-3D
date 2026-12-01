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

"""CPU (or GPU) stage: conditioning renders, 16 views per asset, ``<root>/renders_cond/<sha256>/{000..015}.webp`` and
``transforms.json``.

Cameras follow TRELLIS.2's ``render_cond``: a Hammersley sequence on the sphere with a random offset, and a random
radius / field of view per view (10 to 70 degrees). One Blender process renders a whole chunk.

Differences from the upstream renderer:
* ``use_persistent_data`` is off. With it on, Cycles reused a freed image block across the assets of one process and
  later assets were rendered with an earlier asset's texture (25 of 43 wrong in a controlled chunk, 0 of 43 with it
  off). Do not turn it back on for speed.
* 16 samples with denoising instead of 32 (about 1.7x faster at matching quality); ``COND_SAMPLES`` changes it.
* Blender 3.0.1 is the recommended renderer: 3.6 and 4.5 reload the denoiser on every frame and run about 2x slower.
  3.0.1 cannot write WebP, so frames are rendered as PNG and converted here.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess

import numpy as np

from ..config import HERE, Config
from ..fq import FileQueue
from ._common import Heartbeat, rows_of, scratch_dir

CHUNK = 25
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]


def _radical_inverse(base: int, n: int) -> float:
    val, inv, f = 0.0, 1.0 / base, 1.0 / base
    while n > 0:
        val += (n % base) * f
        n //= base
        f *= inv
    return val


def _sphere_hammersley(n: int, num: int, offset):
    u, v = n / num + offset[0] / num, _radical_inverse(PRIMES[0], n) + offset[1]
    u = 2 * u if u < 0.25 else 2 / 3 * u + 1 / 3
    return v * 2 * np.pi, np.arccos(1 - 2 * u) - np.pi / 2


def cond_views(n: int, rng: np.random.Generator):
    off = (rng.random(), rng.random())
    r_min, r_max = np.sqrt(3) / 2 / np.sin(70 / 360 * np.pi), np.sqrt(3) / 2 / np.sin(10 / 360 * np.pi)
    out = []
    for i in range(n):
        yaw, pitch = _sphere_hammersley(i, n, off)
        r = 1 / np.sqrt(rng.uniform(1 / r_max ** 2, 1 / r_min ** 2))
        out.append({"yaw": float(yaw), "pitch": float(pitch), "radius": float(r),
                    "fov": float(2 * np.arcsin(np.sqrt(3) / 2 / r))})
    return out


def done(cfg: Config) -> set:
    d = os.path.join(cfg.root, "renders_cond")
    return {x for x in os.listdir(d) if not x.startswith(".")} if os.path.isdir(d) else set()


def process(q: FileQueue, claimed: str, cfg: Config) -> bool:
    from PIL import Image

    name, rows = q.name(claimed), rows_of(q, claimed)
    n_views = int(os.environ.get("COND_VIEWS", "16"))
    threads = os.environ.get("B3D_BLENDER_THREADS", "4")
    out_root = os.path.join(cfg.root, "renders_cond")
    sd = scratch_dir(cfg, "render_" + os.path.splitext(name)[0])
    rng = np.random.default_rng()
    try:
        manifest = [{"object": os.path.join(cfg.root, lp), "output_folder": os.path.join(sd, sha),
                     "views": cond_views(n_views, rng)} for sha, lp in rows]
        mf = os.path.join(sd, "manifest.json")
        json.dump(manifest, open(mf, "w"))
        env = dict(os.environ, MANIFEST=mf, IMG_FORMAT="PNG", RESOLUTION=os.environ.get("COND_RESOLUTION", "1024"),
                   COND_SAMPLES=os.environ.get("COND_SAMPLES", "16"),
                   CYCLES_DEVICE=os.environ.get("CYCLES_DEVICE", "CPU"),
                   TRELLIS_BLENDER_THREADS=threads, OMP_NUM_THREADS=threads)
        if cfg.blender_libs:
            env["LD_LIBRARY_PATH"] = cfg.blender_libs + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        with open(os.path.join(sd, "blender.log"), "w") as log, Heartbeat(q, claimed):
            subprocess.run([cfg.blender_render, "-t", threads, "-b", "-P", os.path.join(HERE, "blender", "batch_cond.py")],
                           env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=float(os.environ.get("B3D_RENDER_TIMEOUT", "10800")))
        ok = 0
        quality = int(os.environ.get("COND_WEBP_QUALITY", "90"))
        for it in manifest:
            src, sha = it["output_folder"], os.path.basename(it["output_folder"])
            pngs = sorted(f for f in os.listdir(src) if f.endswith(".png")) if os.path.isdir(src) else []
            if len(pngs) != n_views or not os.path.exists(os.path.join(src, "transforms.json")):
                continue                    # a partial asset is not published; it is picked up by the next seed
            tmp = os.path.join(out_root, f".{sha}.tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            os.makedirs(tmp)
            for p in pngs:
                Image.open(os.path.join(src, p)).save(os.path.join(tmp, p[:-4] + ".webp"), "WEBP", quality=quality)
            shutil.copy(os.path.join(src, "transforms.json"), tmp)
            dst = os.path.join(out_root, sha)
            shutil.rmtree(dst, ignore_errors=True)
            os.rename(tmp, dst)
            ok += 1
        print(f"[render] {name}: {ok}/{len(rows)} assets", flush=True)
        if not ok:
            shutil.copy(os.path.join(sd, "blender.log"), os.path.join(cfg.queue_dir("render"), f"{name}.log"))
        return ok > 0
    except subprocess.TimeoutExpired:
        print(f"[render] {name}: Blender timed out", flush=True)
        return False
    finally:
        shutil.rmtree(sd, ignore_errors=True)
