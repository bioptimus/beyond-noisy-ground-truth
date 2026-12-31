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

"""Folder layout, relative to the repository root.

The root of data/ and outputs/ can be moved with the NG_ROOT environment variable.
"""

import os
import pathlib

REPOSITORY = pathlib.Path(__file__).resolve().parents[1]
# Where data/ and outputs/ live.
ROOT = pathlib.Path(os.environ.get("NG_ROOT", REPOSITORY))
DATA = ROOT / "data"
# HEST-1k files: st/<slide>.h5ad, wsis/, metadata/.
HEST = DATA / "hest"
# HEST-Benchmark PRAD splits and sample table.
HEST_BENCHMARK = DATA / "hest_bench" / "PRAD"
OUTPUTS = ROOT / "outputs"
# M-Optimus v1.5 output per slide (zero-shot predictor and spot mask).
M_OPTIMUS_OUTPUTS = OUTPUTS / "m_optimus_spotcenter_v15"
# M-Optimus v1.5 embeddings per slide.
M_OPTIMUS_EMBEDDINGS = OUTPUTS / "m_optimus_spotcenter_emb_v15"
# Ridge predictions: <slide>_hest_all_v15.npz and <slide>_block_all_v15.npz.
RIDGE_PREDICTIONS = OUTPUTS / "cv_ridge"
# Gene symbol to Ensembl ID, for the Xenium panels.
SYMBOL_TO_ENSEMBL = REPOSITORY / "config" / "mygene_symbol_to_ensembl.json"

# Per-gene results, bundled in this repository (folder names of the original run).
CROSS_PATIENT_RESULTS = OUTPUTS / "results_hest_prad_all_v15"
PANEL_RESULTS = OUTPUTS / "results_hest_prad_v15"
DATASET_B_RESULTS = OUTPUTS / "results_other_v15"
WITHIN_SLIDE_RESULTS = OUTPUTS / "results_within_all_v15"
COUNT_SPLITTING_RESULTS = OUTPUTS / "results_csplit_all_v15"
ZERO_SHOT_COUNT_SPLITTING_RESULTS = OUTPUTS / "results_csplit_v15_zeroshot"
# Analysis tables of the paper (pi1 by group and bin, per slide, gene lists).
ANALYSIS_TABLES = OUTPUTS / "reorg"
