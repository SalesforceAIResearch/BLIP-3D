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

"""GPU stage: text-to-image. One object, centred, on white.

``gen_model`` of a row picks the generator: ``zimage`` (Z-Image-Turbo, 9 steps, the default for everyday objects) or
``qwen`` (Qwen-Image, 40 steps, for concepts where structure matters: topology, anatomy, science). A worker loads the
models named in ``B3D_GEN_MODELS`` (default ``zimage``) and should be fed from the matching queue; loading both costs
about 60 GB per worker. The background is removed with rembg (u2net) and replaced by white.
"""
from __future__ import annotations

import os

from ..config import Config
from ..fq import FileQueue
from . import _synth

STYLE = (", single object, centered, on a blank white background, matte opaque material, high detail, "
         "physically based render")
_M = {}


def _models():
    if not _M:
        import torch
        from rembg import new_session
        want = set(os.environ.get("B3D_GEN_MODELS", "zimage").split(","))
        _M.update(torch=torch, session=new_session("u2net"), qwen=None, zimage=None)
        if "qwen" in want:
            from diffusers import QwenImagePipeline
            _M["qwen"] = QwenImagePipeline.from_pretrained("Qwen/Qwen-Image", torch_dtype=torch.bfloat16).to("cuda")
        if "zimage" in want:
            from diffusers import ZImagePipeline
            _M["zimage"] = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo",
                                                          torch_dtype=torch.bfloat16).to("cuda")
    return _M


def _generate(m, r):
    g = m["torch"].Generator("cuda").manual_seed(int(r.get("vi", 0)))
    if r.get("gen_model") == "qwen":
        if m["qwen"] is None:
            raise RuntimeError("a qwen row reached a worker without Qwen-Image (set B3D_GEN_MODELS=qwen)")
        return m["qwen"](prompt=r["prompt"] + STYLE, num_inference_steps=40, true_cfg_scale=4.0, generator=g,
                         height=1024, width=1024).images[0]
    if m["zimage"] is None:
        raise RuntimeError("a zimage row reached a worker without Z-Image (set B3D_GEN_MODELS=zimage)")
    return m["zimage"](prompt=r["prompt"] + STYLE, num_inference_steps=9, guidance_scale=1.0, generator=g,
                       height=1024, width=1024).images[0]


def process(q: FileQueue, claimed: str, cfg: Config) -> bool:
    from PIL import Image
    from rembg import remove
    m = _models()
    rows = _synth.rows_of(q, claimed)
    os.makedirs(os.path.join(cfg.root, "gen"), exist_ok=True)
    for r in rows:
        out = _synth.image_path(cfg, r["uid"])
        if os.path.exists(out):
            continue
        fg = remove(_generate(m, r), session=m["session"])
        white = Image.new("RGB", fg.size, (255, 255, 255))
        white.paste(fg, mask=fg.split()[-1])
        tmp = out + ".tmp"
        white.save(tmp, format="WEBP", quality=95, method=4)
        os.replace(tmp, out)
        q.touch(claimed)
    _synth.forward(cfg, "synth_qc", q.name(claimed), rows)
    print(f"[synth_gen] {q.name(claimed)}: {len(rows)} images", flush=True)
    return True
