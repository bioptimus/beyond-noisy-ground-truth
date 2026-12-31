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

"""Compares the tables of analysis/pi1_and_genes.py with the paper's ones in outputs/.

Point estimates must match to 1e-8. The 95% interval bounds of the nine dataset-A rows
of pi1_estimates.csv are compared up to Monte Carlo error (3 points): the paper's run of
these settings was resumed across sessions, each restart re-seeding the shared
generator, so its slide resamples cannot be replayed exactly.

Usage: python verify/compare_tables.py [RECOMPUTED_DIR]  (default outputs/recomputed).
Exits with status 1 on a mismatch.
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# pylint: disable=wrong-import-position
from paperlib import paths

KEYS = {
    "pi1_estimates.csv": ["set", "scale"],
    "pi1_slides.csv": ["kind", "sid", "scale"],
    "reorg/summary.csv": ["kind", "setting", "scale", "bin_lo"],
    "reorg/perslide_pi1.csv": ["setting", "sid", "scale"],
}
for _predictor in ["finetuned", "zeroshot"]:
    for _scale in ["log", "prop"]:
        KEYS[f"reorg/genes_{_predictor}_{_scale}.csv"] = ["gene_id"]
MONTE_CARLO_TOLERANCE = 3.0


def compare_table(name, key, recomputed_dir):
    """Compares one table; returns whether it matches."""
    if not (recomputed_dir / name).exists():
        print(f"  --   {name}: not recomputed")
        return True
    recomputed = pd.read_csv(recomputed_dir / name)
    original = pd.read_csv(paths.OUTPUTS / name)
    original = original[[c for c in recomputed.columns if c in original.columns]]
    recomputed = recomputed[original.columns]
    recomputed = recomputed.sort_values(key, na_position="first").reset_index(drop=True)
    original = original.sort_values(key, na_position="first").reset_index(drop=True)
    if recomputed.shape != original.shape:
        print(f"  FAIL {name}: shape {recomputed.shape} vs {original.shape}")
        return False
    numeric = list(recomputed.select_dtypes("number").columns)
    text = [column for column in recomputed.columns if column not in numeric]
    matches = True
    if name == "pi1_estimates.csv":
        bounds = [column for column in numeric if column.endswith(("_lo", "_hi"))]
        error = np.nanmax(np.abs(recomputed[bounds].values - original[bounds].values))
        passed = error < MONTE_CARLO_TOLERANCE
        print(
            f"  {'ok  ' if passed else 'FAIL'} {name}: 95% interval bounds within "
            f"{error:.1f} points of the paper's (Monte Carlo)"
        )
        matches &= passed
        numeric = [column for column in numeric if column not in bounds]
    with np.errstate(invalid="ignore"):
        difference = recomputed[numeric].values.astype(float) - original[
            numeric
        ].values.astype(float)
        error = np.nanmax(np.abs(difference)) if numeric else 0.0
    same_text = all(
        (recomputed[column].astype(str) == original[column].astype(str)).all()
        for column in text
    )
    same_missing = (
        recomputed[numeric].isna().values == original[numeric].isna().values
    ).all()
    passed = error < 1e-8 and same_text and same_missing
    print(
        f"  {'ok  ' if passed else 'FAIL'} {name}: {len(recomputed)} rows, "
        f"max abs difference {error:.1e}"
    )
    return matches and passed


def main():
    if len(sys.argv) > 1:
        recomputed_dir = pathlib.Path(sys.argv[1])
    else:
        recomputed_dir = paths.OUTPUTS / "recomputed"
    num_failures = sum(
        not compare_table(name, key, recomputed_dir) for name, key in KEYS.items()
    )
    if num_failures:
        print(f"{num_failures} TABLES DIFFER")
        sys.exit(1)
    print("ALL TABLES MATCH")


if __name__ == "__main__":
    main()
