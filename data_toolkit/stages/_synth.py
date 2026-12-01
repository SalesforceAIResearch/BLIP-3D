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

"""Shared pieces of the synthetic-data stages (BLIP3D-Synthetic): text -> image -> quality gate -> 3D latents.

A row is ``{"uid", "concept", "prompt", "gen_model", "vi"}`` (plus the caption tiers written by the prompt expansion);
chunks are JSON lines. Layout under the dataset root:

    gen/<uid>.webp                    the generated image, object on white (kept: it is the image half of the pair)
    latent/<uid>/{ss,shape,tex}.npz   same keys and dtypes as the latents of real assets (tex.npz is written last
                                      and marks the asset as complete)

Each stage publishes the rows that survive it to the next stage's queue, so the three run concurrently.
Generation is deterministic (seed ``vi`` per row, seed 0 for the reconstruction): a lost image can be regenerated
bit-for-bit from its row.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

from ..config import Config
from ..fq import FileQueue


def rows_of(q: FileQueue, claimed: str) -> List[Dict]:
    return [json.loads(l) for l in q.read(claimed)]


def image_path(cfg: Config, uid: str) -> str:
    return os.path.join(cfg.root, "gen", f"{uid}.webp")


def latent_dir(cfg: Config, uid: str) -> str:
    return os.path.join(cfg.root, "latent", uid)


def forward(cfg: Config, stage: str, name: str, rows: List[Dict]) -> None:
    if rows:
        FileQueue(cfg.queue_dir(stage), cfg.stale_s).put(name, [json.dumps(r) for r in rows])
