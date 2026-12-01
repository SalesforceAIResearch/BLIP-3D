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

"""Per-chunk result files for the scoring stages: ``<root>/_results/<stage>/<chunk>.jsonl``, one JSON per asset.

A chunk's file is written once, atomically, when the chunk finishes; ``collect`` merges them. Reading every file
gives the set of assets a stage has already covered, which is what ``seed`` skips.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable, Iterator


def directory(root: str, stage: str) -> str:
    d = os.path.join(root, "_results", stage)
    os.makedirs(d, exist_ok=True)
    return d


def write(root: str, stage: str, chunk: str, records: Iterable[Dict]) -> None:
    d = directory(root, stage)
    tmp = os.path.join(d, f".{chunk}.tmp")
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, os.path.join(d, os.path.splitext(chunk)[0] + ".jsonl"))


def read(root: str, stage: str) -> Iterator[Dict]:
    d = os.path.join(root, "_results", stage)
    if not os.path.isdir(d):
        return
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".jsonl"):
            for line in open(os.path.join(d, fn)):
                if line.strip():
                    yield json.loads(line)


def covered(root: str, stage: str) -> set:
    return {r["sha256"] for r in read(root, stage)}
