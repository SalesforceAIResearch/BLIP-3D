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

"""File queue shared by every stage: one chunk file moves queue/ -> claimed/ -> done/ | failed/ by atomic rename.

Any number of workers on any number of machines can drain the same queue as long as they see the same directory.
A worker that dies leaves its chunk in claimed/; chunks whose claim is older than ``stale_s`` go back to queue/
(a live worker touches its claim while it works). A chunk is a text file, one item per line.
"""
from __future__ import annotations

import os
import random
import socket
import time
import uuid
from typing import Iterable, List, Optional

STATES = ("queue", "claimed", "done", "failed")


class FileQueue:
    def __init__(self, root: str, stale_s: float = 3600.0):
        self.root, self.stale_s = root, stale_s
        for s in STATES:
            os.makedirs(os.path.join(root, s), exist_ok=True)
        self.wid = f"{socket.gethostname()}_{os.getpid()}_{uuid.uuid4().hex[:6]}"

    def _d(self, state: str) -> str:
        return os.path.join(self.root, state)

    # ---- producer ----
    def put(self, name: str, lines: Iterable[str]) -> str:
        """Publish a chunk atomically (written beside the queue, then renamed in)."""
        tmp = os.path.join(self.root, f".tmp_{uuid.uuid4().hex}")
        with open(tmp, "w") as f:
            f.write("\n".join(lines) + "\n")
        dst = os.path.join(self._d("queue"), name)
        os.replace(tmp, dst)
        return dst

    def known(self) -> set:
        """Names of every chunk the queue has ever held, in any state."""
        out = set(os.listdir(self._d("queue"))) | set(os.listdir(self._d("done"))) | set(os.listdir(self._d("failed")))
        out |= {c.split("__", 1)[-1] for c in os.listdir(self._d("claimed"))}
        return out

    # ---- consumer ----
    def claim(self) -> Optional[str]:
        """Path of a claimed chunk, or None when the queue is empty."""
        names = os.listdir(self._d("queue"))
        random.shuffle(names)
        for n in names[:32]:
            dst = os.path.join(self._d("claimed"), f"{self.wid}__{n}")
            try:
                os.rename(os.path.join(self._d("queue"), n), dst)
            except OSError:
                continue                    # another worker took it
            os.utime(dst, None)             # rename keeps the old mtime; the claim time is what staleness reads
            return dst
        return None

    @staticmethod
    def name(claimed_path: str) -> str:
        return os.path.basename(claimed_path).split("__", 1)[-1]

    @staticmethod
    def read(claimed_path: str) -> List[str]:
        return [l.strip() for l in open(claimed_path) if l.strip()]

    def touch(self, claimed_path: str) -> None:
        try:
            os.utime(claimed_path, None)
        except OSError:
            pass

    def finish(self, claimed_path: str, ok: bool) -> None:
        try:
            os.rename(claimed_path, os.path.join(self._d("done" if ok else "failed"), self.name(claimed_path)))
        except OSError:
            pass                            # reclaimed by someone else while we worked; their result stands

    def reclaim_stale(self) -> int:
        now, n = time.time(), 0
        for c in os.listdir(self._d("claimed")):
            p = os.path.join(self._d("claimed"), c)
            try:
                if now - os.path.getmtime(p) > self.stale_s:
                    os.rename(p, os.path.join(self._d("queue"), c.split("__", 1)[-1]))
                    n += 1
            except OSError:
                continue
        return n

    def retry_failed(self) -> int:
        n = 0
        for c in os.listdir(self._d("failed")):
            try:
                os.rename(os.path.join(self._d("failed"), c), os.path.join(self._d("queue"), c))
                n += 1
            except OSError:
                continue
        return n

    def counts(self) -> dict:
        return {s: len(os.listdir(self._d(s))) for s in STATES}

    def backlog(self) -> int:
        return len(os.listdir(self._d("queue")))
