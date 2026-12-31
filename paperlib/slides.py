# Copyright 2026 Bioptimus
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Slide lists of the paper, and the names of the two scales in the stored tables."""

import pandas as pd

from paperlib import paths

# Dataset B: zero-shot prediction only, by technology.
DATASET_B = {
    "Visium": ["BRCA10X", "ZEN36"],
    "Xenium": ["TENX111", "TENX116", "TENX118", "TENX141", "TENX95"],
    "Xenium 5K": ["TENX157", "TENX143", "TENX158"],
}
DATASET_B_SLIDES = [slide for slides in DATASET_B.values() for slide in slides]
# Within-slide spatial-block cross-validation (illustration).
WITHIN_SLIDE = ["BRCA10X", "ZEN36", "MEND139"]
# File-name tag of each scale, and the column names of the stored per-gene tables.
METRIC = {"proportion": "pearson_tilde", "log1p": "pearson_log1p"}
PRECISION_COLUMN = {"proportion": "rho_OT_spotnorm", "log1p": "rho_OT_log1p_exact"}


def prad_samples() -> pd.DataFrame:
    """Returns the sample table of dataset A, indexed by slide."""
    return pd.read_csv(paths.HEST_BENCHMARK / "prad_samples.csv").set_index("sample_id")


def prad() -> list[str]:
    """Returns the 23 prostate Visium slides of dataset A, by patient then slide."""
    samples = prad_samples()
    return sorted(
        samples.index, key=lambda slide: (samples.loc[slide, "patient"], slide)
    )
