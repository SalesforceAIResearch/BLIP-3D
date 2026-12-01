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

"""GPU stage: LAION aesthetic score of the first conditioning view (the score TRELLIS.2 training gates on at 4.5).

CLIP ViT-L/14 (OpenAI weights) + the LAION aesthetic V2 linear head ``sac+logos+ava1-l14-linearMSE.pth``; point
``B3D_AESTHETIC_HEAD`` at that file. ``force_quick_gelu`` is required: recent open_clip versions default to the
standard GELU, which silently gives different features with the OpenAI weights.
"""
from __future__ import annotations

import os

from .. import results
from ..config import Config
from ..fq import FileQueue
from ._common import rows_of

CHUNK = 2000
_M = {}


def done(cfg: Config) -> set:
    return results.covered(cfg.root, "aesthetic")


def _model():
    if not _M:
        import open_clip
        import torch
        import torch.nn as nn
        head_path = os.environ.get("B3D_AESTHETIC_HEAD")
        if not head_path:
            raise RuntimeError("set B3D_AESTHETIC_HEAD to sac+logos+ava1-l14-linearMSE.pth")
        clip, _, pre = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", force_quick_gelu=True)
        head = nn.Sequential(nn.Linear(768, 1024), nn.Dropout(0.2), nn.Linear(1024, 128), nn.Dropout(0.2),
                             nn.Linear(128, 64), nn.Dropout(0.1), nn.Linear(64, 16), nn.Linear(16, 1))
        sd = torch.load(head_path, map_location="cpu", weights_only=True)
        head.load_state_dict({k.replace("layers.", ""): v for k, v in sd.items()})
        _M.update(clip=clip.eval().cuda(), head=head.eval().cuda(), pre=pre, torch=torch)
    return _M


def process(q: FileQueue, claimed: str, cfg: Config) -> bool:
    from PIL import Image
    m = _model()
    torch = m["torch"]
    rows = rows_of(q, claimed)
    out, batch = [], int(os.environ.get("B3D_AESTHETIC_BATCH", "256"))
    for i in range(0, len(rows), batch):
        shas, ims = [], []
        for sha, _ in rows[i:i + batch]:
            p = os.path.join(cfg.root, "renders_cond", sha, "000.webp")
            try:
                # the alpha channel is dropped, not composited: this is how the scores behind the 4.5
                # threshold were computed
                ims.append(m["pre"](Image.open(p).convert("RGB")))
                shas.append(sha)
            except Exception:
                out.append({"sha256": sha, "aesthetic_score": None, "note": "no_render"})
        if ims:
            with torch.no_grad(), torch.autocast("cuda"):
                f = m["clip"].encode_image(torch.stack(ims).cuda()).float()
                s = m["head"](f / f.norm(dim=-1, keepdim=True)).squeeze(-1).float().cpu().tolist()
            out += [{"sha256": a, "aesthetic_score": round(b, 4)} for a, b in zip(shas, s)]
        q.touch(claimed)
    results.write(cfg.root, "aesthetic", q.name(claimed), out)
    print(f"[aesthetic] {q.name(claimed)}: {len(out)} assets", flush=True)
    return True
