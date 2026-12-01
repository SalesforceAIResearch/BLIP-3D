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

"""Multi-view VLM labelling with vLLM: the quality judge and the two captioners share this worker.

One worker = one GPU = one vLLM engine, loaded once and kept across chunks. Model: ``B3D_VLM_MODEL``
(default ``Qwen/Qwen3.6-27B``). The raw model output is stored untouched (``raw``); parsing happens in ``collect``,
so a prompt or parser change never needs a second GPU pass.
"""
from __future__ import annotations

import base64
import io
import os
from typing import Dict, List

from .. import results
from ..config import Config
from ..fq import FileQueue
from . import prompts
from ._common import rows_of

VIEWS8 = [f"{i:03d}.webp" for i in range(0, 16, 2)]          # 000, 002, ..., 014: even coverage of the sphere

TASKS: Dict[str, Dict] = {
    # scoring wants determinism and native-resolution detail; four evenly spaced views keep the token cost down
    "judge": dict(prompt=prompts.JUDGE, views=VIEWS8[::2], size=1024, temperature=0.0, top_p=1.0, max_tokens=280),
    "caption_holistic": dict(prompt=prompts.HOLISTIC, views=VIEWS8, size=512, temperature=0.1, top_p=0.9,
                             max_tokens=1400),
    "caption_texture": dict(prompt=prompts.TEXTURE, views=VIEWS8, size=512, temperature=0.1, top_p=0.9,
                            max_tokens=1400),
}
_E = {}


def _engine():
    if not _E:
        from vllm import LLM
        model = os.environ.get("B3D_VLM_MODEL", "Qwen/Qwen3.6-27B")
        _E["llm"] = LLM(model=model, trust_remote_code=True, tensor_parallel_size=1,
                        gpu_memory_utilization=float(os.environ.get("B3D_VLM_GPU_FRACTION", "0.85")),
                        max_model_len=24576, limit_mm_per_prompt={"image": 8}, enforce_eager=True)
        _E["chat_kwargs"] = {"enable_thinking": False} if "qwen3" in model.lower() else {}
    return _E


def _b64(path: str, side: int) -> str:
    from PIL import Image
    im = Image.open(path).convert("RGB")
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def run(task: str, q: FileQueue, claimed: str, cfg: Config) -> bool:
    from vllm import SamplingParams
    t, e = TASKS[task], _engine()
    sp = SamplingParams(temperature=t["temperature"], top_p=t["top_p"], max_tokens=t["max_tokens"])
    msgs, kept, out = [], [], []
    for sha, _ in rows_of(q, claimed):
        d = os.path.join(cfg.root, "renders_cond", sha)
        try:
            imgs = [_b64(os.path.join(d, v), t["size"]) for v in t["views"]]
        except Exception:
            out.append({"sha256": sha, "raw": None, "note": "no_render"})
            continue
        content: List[Dict] = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{x}"}} for x in imgs]
        content.append({"type": "text", "text": t["prompt"]})
        msgs.append([{"role": "user", "content": content}])
        kept.append(sha)
    q.touch(claimed)
    if msgs:
        outs = e["llm"].chat(msgs, sp, chat_template_kwargs=e["chat_kwargs"]) if e["chat_kwargs"] \
            else e["llm"].chat(msgs, sp)
        out += [{"sha256": s, "raw": o.outputs[0].text} for s, o in zip(kept, outs)]
    results.write(cfg.root, task, q.name(claimed), out)
    print(f"[{task}] {q.name(claimed)}: {len(out)} assets", flush=True)
    return True
