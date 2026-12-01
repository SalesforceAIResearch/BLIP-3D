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

"""GPU stage ``caption_holistic``: see :mod:`data_toolkit.stages._vlm` and :mod:`data_toolkit.stages.prompts`."""
from .. import results
from . import _vlm

CHUNK = 500


def done(cfg):
    return results.covered(cfg.root, "caption_holistic")


def process(q, claimed, cfg):
    return _vlm.run("caption_holistic", q, claimed, cfg)
