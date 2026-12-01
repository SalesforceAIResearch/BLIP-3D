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

"""Training data: manifests -> per-modality tasks -> a rank-synced task mixture -> batches.

    from blip3d.data import build_mixture
    mix = build_mixture("configs/data/v12_ss.yaml", per_gpu_bs=4, seed=0, resume_step=step,
                        align_points=True, qwen_path=qwen_dir)
    loader = DataLoader(mix.dataset, batch_size=4, collate_fn=mix.collate_fn, num_workers=mix.num_workers)

TRELLIS.2 must be importable (``blip3d.utils.backend.setup``) before the first batch is built.
"""
from .collate import Collator, collate
from .mixture import Mixture, MixtureIterableDataset, build_mixture, load_config, task_configs
from .task import IM_VIEW_WEIGHTS, TaskConfig, ThreeDTask

__all__ = ["build_mixture", "Mixture", "MixtureIterableDataset", "load_config", "task_configs",
           "TaskConfig", "ThreeDTask", "IM_VIEW_WEIGHTS", "collate", "Collator"]
