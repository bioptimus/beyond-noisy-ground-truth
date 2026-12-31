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

"""How many genes, and which ones (Sections 6.2-6.4), from the per-gene tables alone.

  table4    pi1_estimates.csv: pi1 on dataset A (zero-shot and ridge on panel genes,
            ridge on all genes), both scales; 95% interval from 100 slide resamples,
            one generator shared in order. [Table 4, Figure 3]
  groups    reorg/summary.csv: pi1 by technology, zero-shot on dataset B (60 slide
            resamples). [Table 4, Figure 3]
  bins      reorg/summary.csv: pi1 by mean-count bin on dataset A. [Figure 5]
  slides    pi1_slides.csv: pi1 of single slides, interval from 60 gene resamples.
            [Figure 3, within-slide rows]
  perslide  reorg/perslide_pi1.csv: pi1 and median precision of each slide. [Figure 6]
  genes     reorg/genes_*.csv: gene-level combination across the slides of dataset A,
            genes tested on >= 5 slides. [Section 6.4, Table 5]
pi1 is noisyground.pi1. Proportion scale: pairs with an estimated precision
Corr(O / N, T / S) >= 0.15. File names and columns are those of the paper's tables in
outputs/.

Usage: python analysis/pi1_and_genes.py [--out DIR] [--only table4 genes ...]
"""

import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# pylint: disable=wrong-import-position
import noisyground as ng
from paperlib import paths
from paperlib import slides
from paperlib import tables

# The two scales as named in the analysis tables, and the minimum precision on each.
SCALE = {"prop": "proportion", "log": "log1p"}
MIN_PRECISION = {"prop": 0.15, "log": None}
DATASET_B_ORDER = [
    "BRCA10X",
    "ZEN36",
    "TENX111",
    "TENX116",
    "TENX118",
    "TENX141",
    "TENX95",
    "TENX157",
    "TENX143",
    "TENX158",
]
# Column names of the gene lists, as in the paper's tables.
GENE_COLUMNS = {
    "num_slides": "slides",
    "slides_positive": "slides_pos",
    "slides_significant": "slides_sig",
    "D_combined": "D_comb",
    "standard_error": "se_comb",
    "p_value": "p",
    "q_value": "q",
}
_START = time.time()


def _log(*parts):
    print(*parts, f"{time.time() - _START:.0f}s", flush=True)


def _pi1(table, num_resamples, seed, by_slide=True):
    return ng.pi1(
        table.D_hat.values,
        lower=table.D_lower.values,
        upper=table.D_upper.values,
        groups=table.slide.values if by_slide else None,
        num_resamples=num_resamples,
        seed=seed,
    )


def table4(output_dir):
    """pi1 on dataset A, in the order of the paper's run (one shared generator)."""
    rng = np.random.default_rng(0)
    rows = []
    settings = [
        ("zero-shot, panel genes", paths.PANEL_RESULTS, "zeroshot"),
        ("ridge, panel genes", paths.PANEL_RESULTS, "finetuned"),
        ("ridge, all genes", paths.CROSS_PATIENT_RESULTS, "finetuned"),
    ]
    scales = [
        ("log-count", "log1p", None),
        ("proportion", "proportion", None),
        ("proportion, Rmax>=0.15", "proportion", 0.15),
    ]
    for name, folder, predictor in settings:
        for label, scale, min_precision in scales:
            table = tables.load_results(
                folder, predictor, scale, min_precision=min_precision
            )
            estimate = _pi1(table, 100, rng)
            rows.append(
                {
                    "set": name,
                    "scale": label,
                    "n": len(table),
                    "rejected_pct": 100 * table.significant.mean(),
                    "point_above_pct": 100 * (table.D_hat > 0).mean(),
                    "EB_pct": 100 * estimate.pi1,
                    "EB_lo": 100 * estimate.pi1_lower,
                    "EB_hi": 100 * estimate.pi1_upper,
                    "EB_D002_pct": 100 * estimate["pi1_above_0.02"],
                    "EB_D002_lo": 100 * estimate["pi1_above_0.02_lower"],
                    "EB_D002_hi": 100 * estimate["pi1_above_0.02_upper"],
                }
            )
            _log("table4", name, label)
    pd.DataFrame(rows).to_csv(output_dir / "pi1_estimates.csv", index=False)


def _summary_row(table, **labels):
    estimate = _pi1(table, 60, 0)
    return {
        **labels,
        "n": len(table),
        "slides": table.slide.nunique(),
        "pi1": 100 * estimate.pi1,
        "lo": 100 * estimate.pi1_lower,
        "hi": 100 * estimate.pi1_upper,
        "pi1_002": 100 * estimate["pi1_above_0.02"],
        "sig_pct": 100 * table.significant.mean(),
    }


def groups_and_bins(output_dir, groups, bins):
    """pi1 by technology on dataset B, and by mean-count bin on dataset A."""
    rows = []
    if groups:
        for group, group_slides in slides.DATASET_B.items():
            for scale in ["log", "prop"]:
                table = tables.load_results(
                    paths.DATASET_B_RESULTS,
                    "zeroshot",
                    SCALE[scale],
                    group_slides,
                    MIN_PRECISION[scale],
                )
                setting = f"zero-shot, B {group}"
                rows.append(
                    _summary_row(table, kind="groups", setting=setting, scale=scale)
                )
                _log("groups", group, scale)
    if bins:
        settings = [
            ("finetuned", paths.CROSS_PATIENT_RESULTS),
            ("zeroshot", paths.PANEL_RESULTS),
        ]
        for predictor, folder in settings:
            for low, high in [(0.5, 1), (1, 2), (2, 5), (5, np.inf)]:
                for scale in ["log", "prop"]:
                    table = tables.load_results(
                        folder,
                        predictor,
                        SCALE[scale],
                        min_precision=MIN_PRECISION[scale],
                    )
                    in_bin = (table.mean_count >= low) & (table.mean_count < high)
                    table = table[in_bin].reset_index(drop=True)
                    setting = (
                        "cross-patient" if predictor == "finetuned" else "zero-shot"
                    )
                    rows.append(
                        _summary_row(
                            table,
                            kind="bins",
                            setting=setting,
                            scale=scale,
                            bin_lo=low,
                            bin_hi=high,
                        )
                    )
                    _log("bins", predictor, low, scale)
    columns = ["kind", "setting", "scale", "n", "slides", "pi1", "lo", "hi"]
    columns += ["pi1_002", "sig_pct", "bin_lo", "bin_hi"]
    summary = pd.DataFrame(rows).reindex(columns=columns)
    summary.to_csv(output_dir / "reorg" / "summary.csv", index=False)


def single_slides(output_dir):
    """pi1 of single slides, interval from resampling genes."""
    jobs = [
        ("within", paths.WITHIN_SLIDE_RESULTS, s, "finetuned")
        for s in slides.WITHIN_SLIDE
    ]
    jobs += [
        ("zeroshot", paths.DATASET_B_RESULTS, s, "zeroshot") for s in DATASET_B_ORDER
    ]
    rows = []
    for kind, folder, name, predictor in jobs:
        for scale in ["log", "prop"]:
            table = tables.load_results(
                folder, predictor, SCALE[scale], [name], MIN_PRECISION[scale]
            )
            estimate = _pi1(table, 60, 0, by_slide=False)
            rows.append(
                {
                    "kind": kind,
                    "sid": name,
                    "scale": scale,
                    "n": len(table),
                    "rejected_pct": 100 * table.significant.mean(),
                    "EB_pct": 100 * estimate.pi1,
                    "EB_lo": 100 * estimate.pi1_lower,
                    "EB_hi": 100 * estimate.pi1_upper,
                    "EB_D002_pct": 100 * estimate["pi1_above_0.02"],
                }
            )
    pd.DataFrame(rows).to_csv(output_dir / "pi1_slides.csv", index=False)
    _log("slides")


def per_slide(output_dir):
    """pi1 point estimate and median precision of every slide."""
    rows = []
    jobs = [
        ("cross-patient", paths.CROSS_PATIENT_RESULTS, "finetuned", slides.prad()),
        ("zero-shot", paths.PANEL_RESULTS, "zeroshot", slides.prad()),
        ("zero-shot", paths.DATASET_B_RESULTS, "zeroshot", DATASET_B_ORDER),
    ]
    for setting, folder, predictor, names in jobs:
        for scale in ["prop", "log"]:
            for name in names:
                table = tables.load_results(
                    folder, predictor, SCALE[scale], [name], MIN_PRECISION[scale]
                )
                standard_errors = ng.standard_error_from_interval(
                    table.D_lower, table.D_upper
                )
                grid, weights = ng.deconvolve(table.D_hat.values, standard_errors)
                rows.append(
                    {
                        "setting": setting,
                        "sid": name,
                        "scale": scale,
                        "n": len(table),
                        "pi1": 100 * weights[grid > 0].sum(),
                        "med_prec": table.rho_OT.median(),
                    }
                )
    pd.DataFrame(rows).to_csv(output_dir / "reorg" / "perslide_pi1.csv", index=False)
    _log("perslide")


def gene_lists(output_dir):
    """Gene-level combination across the slides of dataset A."""
    settings = [
        ("finetuned", paths.CROSS_PATIENT_RESULTS),
        ("zeroshot", paths.PANEL_RESULTS),
    ]
    for predictor, folder in settings:
        for scale in ["log", "prop"]:
            table = tables.load_results(
                folder, predictor, SCALE[scale], min_precision=MIN_PRECISION[scale]
            )
            genes = ng.combine_slides(
                table, gene_column="gene_id", slide_column="slide"
            )
            genes = genes.rename(columns=GENE_COLUMNS)
            genes.to_csv(output_dir / "reorg" / f"genes_{predictor}_{scale}.csv")
            _log(
                "genes",
                predictor,
                scale,
                "tested",
                len(genes),
                "rejected",
                int(genes.reject.sum()),
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default=str(paths.OUTPUTS / "recomputed"))
    parser.add_argument(
        "--only",
        nargs="*",
        default=["table4", "groups", "bins", "slides", "perslide", "genes"],
    )
    arguments = parser.parse_args()
    output_dir = pathlib.Path(arguments.out)
    (output_dir / "reorg").mkdir(parents=True, exist_ok=True)
    if "table4" in arguments.only:
        table4(output_dir)
    if "groups" in arguments.only or "bins" in arguments.only:
        groups_and_bins(
            output_dir, "groups" in arguments.only, "bins" in arguments.only
        )
    if "slides" in arguments.only:
        single_slides(output_dir)
    if "perslide" in arguments.only:
        per_slide(output_dir)
    if "genes" in arguments.only:
        gene_lists(output_dir)


if __name__ == "__main__":
    main()
