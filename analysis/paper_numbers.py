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

"""Counts quoted in Section 6, from the per-gene tables.

Significant pairs, slides with at least one, rejected pairs above the diagonal, and the
count-splitting confirmation rates. The pi1 estimates are in analysis/pi1_and_genes.py.
Proportion scale: every tested pair, then pairs with precision >= 0.15 (the set used in
the text and Table 4).

Usage: python analysis/paper_numbers.py  (prints; compare with
outputs/paper_numbers_v2.txt)
"""

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# pylint: disable=wrong-import-position
from paperlib import paths
from paperlib import slides
from paperlib import tables

DATASET_B_ORDER = [
    "ZEN36",
    "BRCA10X",
    "TENX111",
    "TENX116",
    "TENX118",
    "TENX141",
    "TENX95",
    "TENX157",
    "TENX143",
    "TENX158",
]


def print_counts(table, label, patient_1):
    """Prints one line of counts and returns the significant pairs."""
    significant = table.significant
    above_diagonal = table.reject & ~table.below_diagonal
    per_slide = significant.groupby(table.slide).sum()
    is_patient_1 = table.slide.isin(patient_1)
    nan = float("nan")
    percent_1 = 100 * significant[is_patient_1].mean() if is_patient_1.any() else nan
    percent_2 = (
        100 * significant[~is_patient_1].mean() if (~is_patient_1).any() else nan
    )
    print(
        f"  {label:38s} slides {table.slide.nunique():2d} pairs {len(table):6,d} "
        f"flagged {significant.sum():5,d} ({100 * significant.mean():4.1f}%) "
        f"slides>=1 {(per_slide > 0).sum():2d} above-diag {above_diagonal.sum():3d} "
        f"mean rhoPO {table.rho_PO.mean():.3f} "
        f"median rhoOT {table.rho_OT.median():.2f} "
        f"pt1/pt2 {percent_1:.1f}/{percent_2:.1f}"
    )
    return significant


def print_scale(scale, label, patient_1):
    """Prints the counts of every setting on one scale."""
    min_precision = 0.15 if "0.15" in label else None
    print(f"== {label} scale")
    print(" Cross-patient, all genes (ridge):")
    cross_patient = tables.load_results(
        paths.CROSS_PATIENT_RESULTS, "finetuned", scale, min_precision=min_precision
    )
    print_counts(cross_patient, "ridge (v1.5 embeddings)", patient_1)
    print(" Cross-patient, M-Optimus panel genes:")
    zero_shot = tables.load_results(
        paths.PANEL_RESULTS, "zeroshot", scale, min_precision=min_precision
    )
    ridge = tables.load_results(
        paths.PANEL_RESULTS, "finetuned", scale, min_precision=min_precision
    )
    zero_shot_flags = print_counts(zero_shot, "zero-shot M-Optimus v1.5", patient_1)
    ridge_flags = print_counts(ridge, "ridge (v1.5 embeddings)", patient_1)
    zero_shot_pairs = set(
        zip(zero_shot.slide[zero_shot_flags], zero_shot.gene_id[zero_shot_flags])
    )
    ridge_pairs = set(zip(ridge.slide[ridge_flags], ridge.gene_id[ridge_flags]))
    print(
        f"  overlap zero-shot & ridge flags: {len(zero_shot_pairs & ridge_pairs)} "
        f"of {len(zero_shot_pairs)} zero-shot flags"
    )
    print(" Other slides (zero-shot):")
    dataset_b = tables.load_results(
        paths.DATASET_B_RESULTS, "zeroshot", scale, min_precision=min_precision
    )
    for name in DATASET_B_ORDER:
        print_counts(dataset_b[dataset_b.slide == name], name, patient_1)
    print(" Within-slide ridge (v1.5):")
    within = tables.load_results(
        paths.WITHIN_SLIDE_RESULTS, "finetuned", scale, min_precision=min_precision
    )
    for name in sorted(within.slide.unique()):
        print_counts(within[within.slide == name], name, patient_1)


def print_count_splitting():
    """Prints how often half-depth flags are confirmed on the held-out half."""
    print("== Count splitting (half depth flags confirmed on held-out half)")
    settings = [
        ("ridge all genes v1.5", paths.COUNT_SPLITTING_RESULTS),
        ("zero-shot panel v1.5", paths.ZERO_SHOT_COUNT_SPLITTING_RESULTS),
    ]
    for name, folder in settings:
        for metric in ["log1p", "tilde"]:
            table = pd.concat(
                pd.read_csv(path)
                for path in sorted(folder.glob(f"per_gene_*_pearson_{metric}.csv"))
            )
            flagged = table.reject_below_diag.astype(bool)
            not_rejected = ~table.reject_fdr_5pct.astype(bool)
            print(
                f"  {name:22s} {metric:6s} pairs {len(table):6,d} half-depth flags "
                f"{flagged.sum():5,d} ({100 * flagged.mean():4.1f}%) confirmed "
                f"{100 * table.heldout_win[flagged].mean():5.1f}% vs not rejected "
                f"{100 * table.heldout_win[not_rejected].mean():5.1f}%"
            )


def main():
    samples = slides.prad_samples()
    patient_1 = set(samples[samples.patient == "patient 1"].index)
    for scale, label in [
        ("log1p", "log"),
        ("proportion", "prop"),
        ("proportion", "prop, precision >= 0.15"),
    ]:
        print_scale(scale, label, patient_1)
    print_count_splitting()


if __name__ == "__main__":
    main()
