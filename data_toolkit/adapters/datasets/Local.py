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

"""Dataset adapter for assets already on disk: ``<root>/metadata.csv`` lists ``sha256,local_path`` and
``local_path`` is relative to ``<root>``. This is the interface the TRELLIS.2 toolkit stages import as
``datasets.<name>``; the toolkit is always called with the name ``Local``.
"""
import os

import pandas as pd


def add_args(parser):
    pass


def get_metadata(**kwargs):
    raise ValueError("Local expects <root>/metadata.csv (sha256,local_path) to exist; write it with "
                     "`python -m data_toolkit index`")


def foreach_instance(metadata, output_dir, func, max_workers=None, desc="Processing objects") -> pd.DataFrame:
    from concurrent.futures import ThreadPoolExecutor

    from tqdm import tqdm

    rows = metadata.to_dict("records")
    records = []
    with ThreadPoolExecutor(max_workers=max_workers or os.cpu_count()) as ex, tqdm(total=len(rows), desc=desc) as bar:
        def work(m):
            try:
                r = func(os.path.join(output_dir, m["local_path"]), m)
                if r is not None:
                    records.append(r)
            except Exception as e:
                print(f"Error processing object {m['sha256']}: {e}")
            bar.update()
        list(ex.map(work, rows))
    return pd.DataFrame.from_records(records)
