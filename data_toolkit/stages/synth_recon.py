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

"""GPU stage: image -> TRELLIS.2 latents, without decoding a mesh.

Runs the released TRELLIS.2-4B image-to-3D pipeline at 512 with seed 0 and keeps what training needs: the
sparse-structure latent (captured from the first sampler) and the shape and material latents. The decode to a mesh is
skipped. The latents are written with the keys and dtypes of the real-asset latents, so both mix in one manifest.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from ..config import Config
from ..fq import FileQueue
from . import _synth

_M = {}


def _pipe(cfg: Config):
    if not _M:
        sys.path.insert(0, os.path.dirname(cfg.toolkit))
        from trellis2.pipelines import Trellis2ImageTo3DPipeline
        pipe = Trellis2ImageTo3DPipeline.from_pretrained(os.environ.get("B3D_TRELLIS2_CKPT", "microsoft/TRELLIS.2-4B"))
        pipe.cuda()
        holder = {}
        sample = pipe.sparse_structure_sampler.sample

        def capture(*a, **k):
            out = sample(*a, **k)
            holder["z_s"] = out.samples.detach().float().cpu().numpy()
            return out
        pipe.sparse_structure_sampler.sample = capture
        pipe.decode_latent = lambda *a, **k: None
        _M.update(pipe=pipe, holder=holder)
    return _M["pipe"], _M["holder"]


def process(q: FileQueue, claimed: str, cfg: Config) -> bool:
    from PIL import Image
    pipe, holder = _pipe(cfg)
    rows, n = _synth.rows_of(q, claimed), 0
    for r in rows:
        uid, img = r["uid"], _synth.image_path(cfg, r["uid"])
        d = _synth.latent_dir(cfg, uid)
        if os.path.exists(os.path.join(d, "tex.npz")) or not os.path.exists(img):
            continue
        holder.clear()
        _, (shape, tex, _res) = pipe.run(Image.open(img).convert("RGB"), preprocess_image=True, pipeline_type="512",
                                          seed=0, return_latent=True)
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, "ss.npz"), z=holder["z_s"][0].astype(np.float32))
        np.savez(os.path.join(d, "shape.npz"), coords=shape.coords.cpu().numpy()[:, 1:].astype(np.uint8),
                 feats=shape.feats.float().cpu().numpy())
        tmp = os.path.join(d, ".tex.npz")
        np.savez(tmp, coords=tex.coords.cpu().numpy()[:, 1:].astype(np.uint8), feats=tex.feats.float().cpu().numpy())
        os.replace(tmp, os.path.join(d, "tex.npz"))             # last file = the asset is complete
        n += 1
        q.touch(claimed)
    print(f"[synth_recon] {q.name(claimed)}: {n} reconstructed, {len(rows) - n} skipped", flush=True)
    return True
