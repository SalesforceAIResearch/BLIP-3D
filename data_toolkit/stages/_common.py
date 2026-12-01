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

"""Helpers shared by the conversion stages."""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
from typing import List, Sequence, Tuple

from ..config import Config
from ..fq import FileQueue

SHAPE_ENC = "shape_enc_next_dc_f16c32_fp16"
TEX_ENC = "tex_enc_next_dc_f16c32_fp16"
SS_ENC = "ss_enc_conv3d_16l8_fp16"


def rows_of(q: FileQueue, claimed: str) -> List[Tuple[str, str]]:
    """Chunk lines are ``sha256,local_path``."""
    return [tuple(l.split(",", 1)) for l in q.read(claimed)]


class Heartbeat:
    """Touches the claim while a chunk is being worked on, so a long chunk is not mistaken for a dead worker."""

    def __init__(self, q: FileQueue, claimed: str, every_s: float = 60.0):
        self.q, self.claimed, self.every_s = q, claimed, every_s
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.wait(self.every_s):
            self.q.touch(self.claimed)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()


def tool(cfg: Config, script: str, args: Sequence[str], log, *, cpu_only: bool = False, dataset: bool = True,
         timeout: float = None, extra_env: dict = None) -> int:
    """Run one TRELLIS.2 toolkit script. Stages that take a dataset name get our ``Local`` adapter."""
    cmd = [cfg.python, os.path.join(cfg.toolkit, script)] + (["Local"] if dataset else []) + list(args)
    env = cfg.toolkit_env(cpu_only=cpu_only)
    env.update(extra_env or {})
    # run inside the chunk's scratch directory: the toolkit writes side files (errors.txt) to its working directory
    args = list(args)
    cwd = args[args.index("--root") + 1] if "--root" in args else cfg.scratch
    try:
        return subprocess.run(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                              timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        log.write(f"\n[data_toolkit] {script} timed out after {timeout}s\n")
        return -1


def build_metadata(cfg: Config, root: str, log) -> None:
    """Refresh ``<root>/metadata.csv`` flags from the outputs on disk (what the next stage filters on)."""
    tool(cfg, "build_metadata.py", ["--root", root], log)


DUMP_BLENDER_DIR = "/tmp/blender-4.5.1-linux-x64"          # where the TRELLIS.2 toolkit looks for its Blender
DUMP_BLENDER_URL = "https://download.blender.org/release/Blender4.5/blender-4.5.1-linux-x64.tar.xz"


def ensure_dump_blender() -> None:
    """Make Blender 4.5.1 available where the toolkit expects it, once per machine, under a lock.

    The toolkit installs it on first use without one, so several workers starting together each see a half-extracted
    directory and dump nothing. ``B3D_BLENDER_DUMP`` (a directory holding the ``blender`` binary) is linked into
    place instead of downloading."""
    import fcntl
    exe = os.path.join(DUMP_BLENDER_DIR, "blender")
    if os.path.exists(exe) and os.path.exists(DUMP_BLENDER_DIR + ".ready"):
        return
    with open("/tmp/.b3d_blender.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not os.path.exists(DUMP_BLENDER_DIR + ".ready"):
            src = os.environ.get("B3D_BLENDER_DUMP")
            if src and not os.path.exists(exe):
                if os.path.lexists(DUMP_BLENDER_DIR):
                    shutil.rmtree(DUMP_BLENDER_DIR, ignore_errors=True)
                os.symlink(os.path.abspath(src), DUMP_BLENDER_DIR)
            elif not os.path.exists(exe):
                tar = DUMP_BLENDER_DIR + ".tar.xz"
                subprocess.run(["wget", "-q", "-O", tar, os.environ.get("B3D_BLENDER_URL", DUMP_BLENDER_URL)], check=True)
                subprocess.run(["tar", "-xf", tar, "-C", "/tmp"], check=True)
                os.remove(tar)
            open(DUMP_BLENDER_DIR + ".ready", "w").close()


def scratch_dir(cfg: Config, tag: str) -> str:
    d = os.path.join(cfg.scratch, f"b3d_{tag}_{os.getpid()}")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    return d


def write_chunk_metadata(root: str, rows: Sequence[Tuple[str, str]]) -> str:
    with open(os.path.join(root, "metadata.csv"), "w") as f:
        f.write("sha256,local_path\n")
        for sha, lp in rows:
            f.write(f"{sha},{lp}\n")
    inst = os.path.join(root, "instances.txt")
    with open(inst, "w") as f:
        f.write("\n".join(s for s, _ in rows))
    return inst
