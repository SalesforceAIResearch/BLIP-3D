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

"""GPU stage: does the conditioning render show the material that the PBR latent stores?

The render (network input) and the latent (training target) come from two different programs, and they can disagree:
the render lost its materials (grey image, colourful target), kept materials the dump lost (the reverse), or shows
another asset's texture. Training on such a pair teaches the model to ignore its input, so the pair is flagged.

Per asset: decode the base colour of the PBR latent on the shape latent's voxels, and compare it with the foreground
pixels of the renders.

| verdict | rule |
|---|---|
| ``BUG`` | render saturation < 0.06 and target saturation > 0.12 (render went grey) |
| ``BUG_partial`` | render saturation < 0.12 and target saturation > 0.35 (some parts lost their material) |
| ``REVERSE`` | render saturation > 0.12 and target saturation < 0.06 (target went grey) |
| ``MISMATCH`` | chromaticity histograms differ by >= 0.55 and hue histograms by >= 0.40 (wrong texture) |
| ``FINE_GREY`` | both nearly colourless (Lab chroma < 6): a genuinely grey asset, kept |
| ``FINE`` | otherwise |

The saturation thresholds were set by eye on a stratified gallery; the histogram thresholds on a hand-audited set
(11 of 12 known wrong-texture assets caught), so a small share of wrong textures passes.
"""
from __future__ import annotations

import os

import numpy as np

from .. import results
from ..config import Config
from ..fq import FileQueue
from ._common import SHAPE_ENC, TEX_ENC, rows_of

CHUNK = 500
VIEWS = ("005.webp", "008.webp", "011.webp")
NC = 32
_M = {}


def done(cfg: Config) -> set:
    return results.covered(cfg.root, "consistency")


def _models(cfg: Config):
    if not _M:
        import sys
        sys.path.insert(0, os.path.dirname(cfg.toolkit))
        import torch
        import trellis2.models as models
        import trellis2.modules.sparse as sp
        torch.set_grad_enabled(False)
        base = os.environ.get("B3D_TRELLIS2_CKPT", "microsoft/TRELLIS.2-4B")
        _M.update(torch=torch, sp=sp,
                  shape=models.from_pretrained(f"{base}/ckpts/shape_dec_next_dc_f16c32_fp16").eval().cuda(),
                  tex=models.from_pretrained(f"{base}/ckpts/tex_dec_next_dc_f16c32_fp16").eval().cuda())
    return _M


def saturation(rgb: np.ndarray) -> np.ndarray:
    mx, mn = rgb.max(1), rgb.min(1)
    return np.where(mx > 1e-6, (mx - mn) / (mx + 1e-6), 0.0)


def _rgb2lab(rgb):
    r = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = r @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def _blur(h):
    k = np.array([0.25, 0.5, 0.25])
    h = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 0, h)
    h = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, h)
    return h / max(h.sum(), 1e-9)


def descriptor(rgb: np.ndarray) -> dict:
    """Colour descriptor that survives shading: a histogram of normalised chromaticity (r, g over r+g+b), which a
    per-pixel brightness change leaves untouched, and a saturation-weighted hue histogram. Shadow and blown-out
    pixels are left out."""
    rgb = np.clip(rgb, 0, 1)
    s = rgb.sum(1)
    keep = (s > 0.12) & (rgb.min(1) < 0.85)
    if keep.sum() < 50:
        keep = s > 0.02
    p, sk = rgb[keep], s[keep] + 1e-6
    idx = np.clip((p[:, 0] / sk * NC).astype(int), 0, NC - 1) * NC + np.clip((p[:, 1] / sk * NC).astype(int), 0, NC - 1)
    ch = _blur(np.bincount(idx, minlength=NC * NC).astype(np.float64).reshape(NC, NC))
    lab = _rgb2lab(rgb)
    hue = np.degrees(np.arctan2(lab[keep][:, 2], lab[keep][:, 1])) % 360
    hh = np.bincount((hue / 20).astype(int) % 18, weights=saturation(p), minlength=18)
    hh = np.convolve(np.concatenate([hh[-1:], hh, hh[:1]]), [0.25, 0.5, 0.25], mode="valid")
    return {"h": ch, "hue": hh / max(hh.sum(), 1e-9), "chroma": float(np.hypot(lab[:, 1], lab[:, 2]).mean()),
            "sat": float(saturation(rgb).mean())}


def _render_pixels(d: str):
    from PIL import Image
    px = []
    for v in VIEWS:
        try:
            im = np.asarray(Image.open(os.path.join(d, v)).convert("RGBA"), dtype=np.float32)
        except Exception:
            continue
        fg = im[..., 3] > 128
        if fg.sum() >= 200:
            px.append(im[..., :3][fg] / 255.0)
    if not px:
        return None
    px = np.concatenate(px)
    return px[np.random.RandomState(0).choice(len(px), 200000, replace=False)] if len(px) > 200000 else px


def verdict(cond: dict, gt: dict):
    d_h = float(0.5 * np.abs(cond["h"] - gt["h"]).sum())
    d_hue = float(0.5 * np.abs(cond["hue"] - gt["hue"]).sum())
    cs, gs = cond["sat"], gt["sat"]
    if cs < 0.06 and gs > 0.12:
        v = "BUG"
    elif cs < 0.12 and gs > 0.35:
        v = "BUG_partial"
    elif cs > 0.12 and gs < 0.06:
        v = "REVERSE"
    elif cond["chroma"] < 6 and gt["chroma"] < 6:
        v = "FINE_GREY"
    elif d_h >= 0.55 and d_hue >= 0.40:
        v = "MISMATCH"
    else:
        v = "FINE"
    return v, d_h, d_hue


def process(q: FileQueue, claimed: str, cfg: Config) -> bool:
    m = _models(cfg)
    torch, sp = m["torch"], m["sp"]

    def load(p):
        d = np.load(p)
        c = torch.from_numpy(d["coords"].astype(np.int32))
        return sp.SparseTensor(torch.from_numpy(d["feats"]).float(),
                               torch.cat([torch.zeros(c.shape[0], 1, dtype=torch.int32), c], -1)).cuda()

    out = []
    for i, (sha, _) in enumerate(rows_of(q, claimed)):
        rec = {"sha256": sha}
        sf = os.path.join(cfg.root, f"shape_latents/{SHAPE_ENC}_512/{sha}.npz")
        tf = os.path.join(cfg.root, f"pbr_latents/{TEX_ENC}_512/{sha}.npz")
        px = _render_pixels(os.path.join(cfg.root, "renders_cond", sha))
        if px is None:
            rec["verdict"] = "NO_RENDER"
        elif not (os.path.exists(sf) and os.path.exists(tf)):
            rec["verdict"] = "NO_PBR"                     # no material target, so nothing to contradict
            rec["cond_sat"] = round(float(saturation(px).mean()), 4)
        else:
            try:
                _, subs = m["shape"](load(sf), return_subs=True)
                bc = ((m["tex"](load(tf), guide_subs=subs).feats[:, :3].float() + 1) / 2).clamp(0, 1).cpu().numpy()
                if len(bc) > 300000:
                    bc = bc[np.random.RandomState(0).choice(len(bc), 300000, replace=False)]
                cd, gd = descriptor(px), descriptor(bc)
                v, d_h, d_hue = verdict(cd, gd)
                rec.update(verdict=v, cond_sat=round(cd["sat"], 4), gt_sat=round(gd["sat"], 4),
                           d_chroma_hist=round(d_h, 4), d_hue_hist=round(d_hue, 4))
            except Exception as e:
                torch.cuda.empty_cache()
                rec.update(verdict="DECODE_ERROR", error=repr(e)[:120])
        out.append(rec)
        if i % 50 == 0:
            q.touch(claimed)
    results.write(cfg.root, "consistency", q.name(claimed), out)
    print(f"[consistency] {q.name(claimed)}: {len(out)} assets", flush=True)
    return True
