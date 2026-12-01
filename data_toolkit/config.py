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

"""Settings of the data toolkit. Every value is an environment variable with a default; nothing is hard-coded.

| variable | default | meaning |
|---|---|---|
| ``B3D_TRELLIS_TOOLKIT`` | ``third_party/TRELLIS.2/data_toolkit`` | the TRELLIS.2 data toolkit the conversion stages call |
| ``B3D_PYTHON`` | this interpreter | python used for the toolkit's stage scripts |
| ``B3D_SCRATCH`` | ``/dev/shm`` if present, else the system temp dir | node-local scratch for a chunk in progress |
| ``B3D_BLENDER_RENDER`` | ``blender`` | Blender binary for conditioning renders (3.0.1 recommended) |
| ``B3D_BLENDER_LIBS`` | unset | extra ``LD_LIBRARY_PATH`` for Blender on headless nodes |
| ``B3D_STALE_S`` | 3600 | seconds after which an untouched claim returns to the queue |
"""
from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


@dataclass
class Config:
    root: str
    toolkit: str
    python: str
    scratch: str
    blender_render: str
    blender_libs: str
    stale_s: float

    @classmethod
    def load(cls, root: str) -> "Config":
        e = os.environ.get
        scratch = e("B3D_SCRATCH") or ("/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir())
        return cls(root=os.path.abspath(root),
                   toolkit=os.path.abspath(e("B3D_TRELLIS_TOOLKIT") or os.path.join(REPO, "third_party", "TRELLIS.2",
                                                                                      "data_toolkit")),
                   python=e("B3D_PYTHON") or sys.executable, scratch=scratch,
                   blender_render=e("B3D_BLENDER_RENDER") or "blender", blender_libs=e("B3D_BLENDER_LIBS") or "",
                   stale_s=float(e("B3D_STALE_S") or 3600))

    def queue_dir(self, stage: str) -> str:
        return os.path.join(self.root, "_queue", stage)

    def toolkit_env(self, cpu_only: bool = False) -> dict:
        """Environment for a TRELLIS.2 toolkit stage: our dataset adapter on the path, the CPU shim when asked."""
        env = dict(os.environ)
        pp = [os.path.join(HERE, "adapters"), self.toolkit]
        if cpu_only:                        # lets o_voxel import on a node without a GPU (no-op when one is present)
            pp.insert(0, os.path.join(HERE, "env", "cpu_shim"))
        env["PYTHONPATH"] = os.pathsep.join(pp + [env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
        if self.blender_libs:
            env["LD_LIBRARY_PATH"] = self.blender_libs + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        return env
