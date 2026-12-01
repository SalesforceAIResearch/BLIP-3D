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

"""Merge the per-chunk results into the tables the selection and the training manifest read.

    <root>/scores.jsonl     one row per asset: aesthetic score, the judge's fields, the consistency verdict
    <root>/captions.jsonl   {sha256, captions: [long, medium, short, long + texture]}

The VLM answers are stored raw and parsed here. The model wraps its JSON in a markdown fence; a record is accepted
only if every required field is present and valid (scores are integers 1-10, enums are from the prompt's lists), so a
well-formed answer with an invented label or an out-of-range score counts as a parse failure, not as data.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

from . import results

SCORES = ("structural_score", "texture_score", "aesthetic_score", "part_complexity", "detail_complexity",
          "color_richness")
VALIDITY = {"single_object", "multi_object", "scene", "scan_artifact", "text_or_logo", "abstract", "other"}
STYLE = {"realistic", "stylized", "cartoon", "lowpoly_flat", "scan", "pixel", "sculpt"}
RECOMMENDED = {"yes", "no", "maybe"}
BAD_CONSISTENCY = {"BUG", "BUG_partial", "REVERSE", "MISMATCH"}


def parse_json(text: Optional[str]) -> Optional[Dict]:
    """First balanced JSON object in a model answer (thinking block and markdown fence removed)."""
    if not text:
        return None
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        text = text[4:] if text.startswith("json") else text
        text = text.rsplit("```", 1)[0] if "```" in text else text
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            try:
                return json.loads(text[start:i + 1])
            except Exception:
                return None
    return None


def parse_judge(text: Optional[str]) -> Optional[Dict]:
    p = parse_json(text)
    if p is None:
        return None
    for k in SCORES:
        if isinstance(p.get(k), str):
            try:
                p[k] = int(p[k])
            except ValueError:
                return None
        if not isinstance(p.get(k), int) or not 1 <= p[k] <= 10:
            return None
    if p.get("validity") not in VALIDITY or p.get("style") not in STYLE or p.get("recommended") not in RECOMMENDED:
        return None
    if not isinstance(p.get("issues"), list):
        return None
    return p


def collect(root: str) -> Dict[str, int]:
    rows: Dict[str, Dict] = {}
    stat = {"judge_ok": 0, "judge_failed": 0, "captions": 0, "caption_failed": 0}

    def row(sha):
        return rows.setdefault(sha, {"sha256": sha})

    for r in results.read(root, "aesthetic"):
        row(r["sha256"])["aesthetic_score"] = r.get("aesthetic_score")
    for r in results.read(root, "consistency"):
        row(r["sha256"]).update({k: r[k] for k in ("verdict", "cond_sat", "gt_sat") if k in r})
    for r in results.read(root, "judge"):
        p = parse_judge(r.get("raw"))
        if p is None:
            stat["judge_failed"] += 1
            continue
        stat["judge_ok"] += 1
        row(r["sha256"])["vlm"] = {k: p[k] for k in SCORES + ("validity", "style", "recommended", "issues")}
        row(r["sha256"])["vlm"]["category"] = p.get("category")
    with open(os.path.join(root, "scores.jsonl"), "w") as f:
        for r in rows.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stat["scored"] = len(rows)

    hol = {r["sha256"]: parse_json(r.get("raw")) for r in results.read(root, "caption_holistic")}
    tex = {r["sha256"]: parse_json(r.get("raw")) for r in results.read(root, "caption_texture")}
    with open(os.path.join(root, "captions.jsonl"), "w") as f:
        for sha, h in hol.items():
            if not h or not all(isinstance(h.get(k), str) and h[k] for k in
                                ("caption_long", "caption_medium", "caption_short")):
                stat["caption_failed"] += 1
                continue
            t = (tex.get(sha) or {}).get("texture_caption")
            long = h["caption_long"]
            # four tiers; the last adds the material description, and falls back to the long caption without one
            caps = [long, h["caption_medium"], h["caption_short"], f"{long} {t}" if isinstance(t, str) and t else long]
            f.write(json.dumps({"sha256": sha, "captions": caps}, ensure_ascii=False) + "\n")
            stat["captions"] += 1
    return stat


def select(root: str, out: str, *, min_aesthetic: float = 4.5, vlm: bool = True, consistency: bool = True) -> Dict:
    """The selection used for BLIP-3D: LAION aesthetic >= 4.5, the judge recommends the asset and calls it a single
    object, and the render agrees with the material target. A missing score keeps the asset only when that filter
    is switched off."""
    kept, n, why = [], 0, {"aesthetic": 0, "vlm": 0, "consistency": 0}
    for line in open(os.path.join(root, "scores.jsonl")):
        r = json.loads(line)
        n += 1
        a = r.get("aesthetic_score")
        if min_aesthetic is not None and (a is None or a < min_aesthetic):
            why["aesthetic"] += 1
            continue
        if vlm and not (r.get("vlm", {}).get("recommended") == "yes" and r["vlm"].get("validity") == "single_object"):
            why["vlm"] += 1
            continue
        if consistency and r.get("verdict") in BAD_CONSISTENCY:
            why["consistency"] += 1
            continue
        kept.append(r["sha256"])
    with open(out, "w") as f:
        f.write("\n".join(kept) + ("\n" if kept else ""))
    return {"scored": n, "kept": len(kept), "dropped": why}
