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

"""GPU stage: a VLM decides whether a generated image shows the concept it was asked for.

Requirements: exactly one object, plain background, complete (not cropped), no text or watermark, and the defining
feature of the concept present. A few structurally demanding concepts have their own criterion; everything else uses
the generic one. An answer that cannot be parsed counts as a fail. Only passing rows go on to reconstruction; in
production about half of the generated images passed, so generate about 1.7x the number of assets you want.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re

from .. import results
from ..config import Config
from ..fq import FileQueue
from . import _synth

CRITERIA = {
    "mobius_strip": "a single CLOSED ribbon loop with a half-twist looping back onto itself. A non-closed wavy sheet FAILS.",
    "klein_bottle": "a bottle whose neck bends back and passes THROUGH the body wall. A plain bottle FAILS.",
    "gyroid_lattice": "a porous 3D lattice with smoothly curved interconnected channels. A solid object or flat sheet FAILS.",
    "trefoil_knot": "ONE continuous closed tube tied in a three-lobed knot. Two linked rings FAIL; an open rope FAILS.",
    "human_brain": "an anatomical brain with cortical folds and two hemispheres. A smooth blob FAILS.",
    "anatomical_heart": "an anatomically realistic heart with chambers/vessels. A valentine heart shape FAILS.",
    "molecule": "a ball-and-stick model: spheres connected by stick bonds. Spheres without bonds FAIL.",
    "human_skeleton": "a full articulated human skeleton with skull, ribcage, limbs. Partial/non-human FAILS.",
}
GENERIC = "a clear single instance of the named concept, recognizable and complete."
PROMPT = ('You are a strict dataset QC inspector. The image was generated to depict: "{concept}".\n'
          'Acceptance criteria: {criteria}\nAlso require: exactly ONE object, plain background, '
          'complete (not cropped), no text/watermark.\nJudge strictly — if the defining feature is missing, FAIL.\n'
          'Output ONLY JSON: {{"verdict":"PASS" or "FAIL","reason":"<short>"}}\n/no_think')
_E = {}


def _engine():
    if not _E:
        from vllm import LLM
        # max_num_seqs: Qwen3.6 is a Mamba hybrid; with the default 1024 its state cache does not fit and CUDA graph
        # capture fails. A chunk is 40 images, so 64 is plenty.
        _E["llm"] = LLM(model=os.environ.get("B3D_VLM_MODEL", "Qwen/Qwen3.6-27B"), trust_remote_code=True,
                        tensor_parallel_size=1,
                        gpu_memory_utilization=float(os.environ.get("B3D_VLM_GPU_FRACTION", "0.9")),
                        max_model_len=8192, limit_mm_per_prompt={"image": 1}, max_num_seqs=64)
    return _E["llm"]


def _b64(path: str) -> str:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((768, 768))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def parse(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    d = None
    for m in re.finditer(r"\{[^{}]*\}", text, re.S):
        try:
            c = json.loads(m.group(0))
            if c.get("verdict") in ("PASS", "FAIL"):
                d = c
        except Exception:
            pass
    return d or {"verdict": "FAIL", "reason": "unparseable"}


def process(q: FileQueue, claimed: str, cfg: Config) -> bool:
    from vllm import SamplingParams
    llm = _engine()
    msgs, kept = [], []
    for r in _synth.rows_of(q, claimed):
        p = _synth.image_path(cfg, r["uid"])
        if not os.path.exists(p):
            continue
        key = (r.get("concept") or "").replace(" ", "_").replace("möbius", "mobius")
        text = PROMPT.format(concept=(r.get("concept") or "object").replace("_", " "),
                             criteria=CRITERIA.get(key, GENERIC))
        msgs.append([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64(p)}"}},
            {"type": "text", "text": text}]}])
        kept.append(r)
    passed, recs = [], []
    if msgs:
        outs = llm.chat(msgs, SamplingParams(temperature=0, top_p=1.0, max_tokens=256),
                        chat_template_kwargs={"enable_thinking": False})
        for r, o in zip(kept, outs):
            d = parse(o.outputs[0].text)
            recs.append({"sha256": r["uid"], "concept": r.get("concept"), "verdict": d["verdict"],
                         "reason": d.get("reason")})
            if d["verdict"] == "PASS":
                passed.append(r)
    results.write(cfg.root, "synth_qc", q.name(claimed), recs)
    _synth.forward(cfg, "synth_recon", q.name(claimed), passed)
    print(f"[synth_qc] {q.name(claimed)}: {len(passed)}/{len(kept)} pass", flush=True)
    return True
