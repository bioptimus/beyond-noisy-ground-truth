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

"""Checks that noisyground reproduces the paper's stored per-gene results.

Needs the paper's inputs (counts, M-Optimus outputs, ridge predictions), so it runs
after the full pipeline, or with NG_ROOT pointing at a folder that holds them. For each
slide:
  * point estimates (rho_PO, rho_OT, D_hat, mean count) of every tested gene, both
    scales, every predictor: equal to the stored values to 1e-10;
  * bootstrap interval and p-value of a random subset of genes (all 1,000 resamples):
    equal to 1e-12 (a gene's resamples do not depend on the other genes tested);
  * q-values and rejections recomputed from the stored p-values;
  * count splitting (one slide): the half-depth test and the held-out check.

Usage: python verify/check_package_against_paper.py [--genes 30] [SLIDE ...]
"""

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# pylint: disable=wrong-import-position
import noisyground as ng
from paperlib import load
from paperlib import paths
from paperlib import slides

# For each slide: (results folder, predictor, gene set, ridge kind).
SETTINGS = {
    "MEND139": [
        (paths.CROSS_PATIENT_RESULTS, "finetuned", "all", "hest"),
        (paths.PANEL_RESULTS, "zeroshot", "panel", None),
        (paths.PANEL_RESULTS, "finetuned", "panel", "hest"),
        (paths.WITHIN_SLIDE_RESULTS, "finetuned", "all", "block"),
    ],
    "BRCA10X": [
        (paths.DATASET_B_RESULTS, "zeroshot", "panel", None),
        (paths.WITHIN_SLIDE_RESULTS, "finetuned", "all", "block"),
    ],
    "TENX111": [(paths.DATASET_B_RESULTS, "zeroshot", "panel", None)],
}


class Checker:
    """Prints one line per check and remembers the failures."""

    def __init__(self):
        self.failures = []

    def check(self, name, actual, expected, tolerance):
        actual = np.asarray(actual, float)
        expected = np.asarray(expected, float)
        error = float(np.nanmax(np.abs(actual - expected))) if len(actual) else 0.0
        passed = error <= tolerance
        print(f"  {'ok ' if passed else 'FAIL'} {name}: max abs difference {error:.2e}")
        if not passed:
            self.failures.append(name)


def check_slide(checker, name, num_genes):
    """Checks every setting of one slide."""
    slide = load.load_slide(name)
    position = {gene: i for i, gene in enumerate(slide.gene_ids)}
    for folder, predictor, gene_set, ridge_kind in SETTINGS[name]:
        for scale, metric in slides.METRIC.items():
            stored = pd.read_csv(
                folder / f"per_gene_results_{name}_{metric}_{predictor}.csv"
            )
            columns = np.array([position[gene] for gene in stored.gene_id])
            if set(load.select_genes(slide, gene_set)) != set(columns):
                raise RuntimeError(f"gene selection differs on {name}")
            counts = load.dense_counts(slide, columns)
            totals = slide.totals[slide.depth_ok]
            if predictor == "zeroshot":
                prediction = load.zero_shot(slide, columns)[scale]
            else:
                prediction = load.ridge(slide, columns, ridge_kind)[scale]
            print(
                f"{name} {folder.name} {predictor} {scale}: "
                f"{counts.shape[0]} spots, {counts.shape[1]} genes"
            )
            rho_po, rho_ot, d_hat = ng.point_estimates(
                counts, prediction, totals, scale
            )
            checker.check("rho_PO", rho_po, stored[f"rho_PO_{metric}"], 1e-10)
            checker.check(
                "rho_OT", rho_ot, stored[slides.PRECISION_COLUMN[scale]], 1e-10
            )
            checker.check("D_hat", d_hat, stored.D_hat, 1e-10)
            checker.check("mean_count", counts.mean(0), stored.mean_count, 1e-4)
            reject, q_values = ng.benjamini_hochberg(stored.p_one_sided.values)
            checker.check("q_value from stored p", q_values, stored.q_value, 1e-12)
            checker.check("reject", reject, stored.reject_fdr_5pct, 0)
            subset = np.sort(
                np.random.default_rng(0).choice(
                    len(stored), min(num_genes, len(stored)), replace=False
                )
            )
            results = ng.compare(
                counts[:, subset], prediction[:, subset], totals, scale
            )
            expected = stored.iloc[subset]
            checker.check(
                f"D_lo, D_hi, p ({len(subset)} genes)",
                np.r_[results.D_lower, results.D_upper, results.p_value],
                np.r_[expected.D_lo, expected.D_hi, expected.p_one_sided],
                1e-12,
            )


def check_count_splitting(checker, name, num_genes):
    """Checks the count-splitting results of one slide (cross-patient ridge)."""
    slide = load.load_slide(name)
    counts = slide.counts[slide.depth_ok].tocsr()
    first, second = ng.count_split(
        counts, np.random.default_rng([20261210, int(name[4:])])
    )
    first_totals, second_totals = ng.spot_totals(first), ng.spot_totals(second)
    kept = (first_totals > 0) & (second_totals > 0)
    position = {gene: i for i, gene in enumerate(slide.gene_ids)}
    for scale, metric in slides.METRIC.items():
        stored = pd.read_csv(
            paths.COUNT_SPLITTING_RESULTS / f"per_gene_{name}_{metric}.csv"
        )
        columns = [position[gene] for gene in stored.gene_id]
        first_counts = np.asarray(first.tocsc()[:, columns].todense())[kept]
        second_counts = np.asarray(second.tocsc()[:, columns].todense())[kept]
        prediction = load.ridge(slide, columns, "hest", rows=kept)[scale]
        print(
            f"{name} count splitting {scale}: "
            f"{first_counts.shape[0]} spots, {first_counts.shape[1]} genes"
        )
        _, _, d_hat = ng.point_estimates(
            first_counts, prediction, first_totals[kept], scale
        )
        checker.check("half-depth D_hat", d_hat, stored.D_hat, 1e-10)
        check = ng.heldout_check(
            prediction,
            first_counts,
            second_counts,
            first_totals[kept],
            second_totals[kept],
            scale,
        )
        checker.check(
            "held-out corr(O1,O2), corr(P,O2)",
            np.r_[check.corr_O1_O2, check.corr_P_O2],
            np.r_[stored.heldout_corr_O1_O2, stored.heldout_corr_P_O2],
            1e-10,
        )
        subset = np.sort(
            np.random.default_rng(0).choice(
                len(stored), min(num_genes, len(stored)), replace=False
            )
        )
        results = ng.compare(
            first_counts[:, subset],
            prediction[:, subset],
            first_totals[kept],
            scale,
            seed=20261211,
        )
        checker.check(
            f"half-depth p ({len(subset)} genes)",
            results.p_value,
            stored.p_one_sided.iloc[subset],
            1e-12,
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("slides", nargs="*", default=list(SETTINGS))
    parser.add_argument("--genes", type=int, default=30)
    parser.add_argument("--count-splitting-slide", default="MEND150")
    arguments = parser.parse_args()
    checker = Checker()
    for name in arguments.slides:
        check_slide(checker, name, arguments.genes)
    if arguments.count_splitting_slide:
        check_count_splitting(checker, arguments.count_splitting_slide, arguments.genes)
    if checker.failures:
        print(f"\n{len(checker.failures)} CHECKS FAILED: {checker.failures}")
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
