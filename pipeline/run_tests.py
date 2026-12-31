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

"""Per-gene tests of prediction against measurement, for every slide of a setting.

Settings (results folder; genes; predictors; slides):
  crosspatient  results_hest_prad_all_v15; all genes; ridge (other patient); dataset A
  panel         results_hest_prad_v15; M-Optimus panel; zero-shot and ridge; dataset A
  datasetB      results_other_v15; M-Optimus panel; zero-shot; dataset B
  within        results_within_all_v15; all genes; within-slide ridge; 3 slides
Genes: mean count >= 0.5 on the spots kept by the depth filter (N >= 0.1 x median N).
Both scales: proportion (P against O / N) and log-count (P against log(1 + O)). Pairs
bootstrap with 1,000 resamples, one-sided p-value, Benjamini-Hochberg at 5% per slide
(noisyground.compare). Writes per_gene_results_<slide>_<metric>_<predictor>.csv and
summary_<slide>_<metric>_<predictor>.json, with the column names of the paper's tables.

Usage: python pipeline/run_tests.py crosspatient [--slides MEND139 ...] [--out DIR]
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# pylint: disable=wrong-import-position
import noisyground as ng
from paperlib import load
from paperlib import paths
from paperlib import slides

SETTINGS = {
    "crosspatient": (
        paths.CROSS_PATIENT_RESULTS,
        "all",
        ["finetuned"],
        "hest",
        slides.prad,
    ),
    "panel": (
        paths.PANEL_RESULTS,
        "panel",
        ["zeroshot", "finetuned"],
        "hest",
        slides.prad,
    ),
    "datasetB": (
        paths.DATASET_B_RESULTS,
        "panel",
        ["zeroshot"],
        None,
        lambda: slides.DATASET_B_SLIDES,
    ),
    "within": (
        paths.WITHIN_SLIDE_RESULTS,
        "all",
        ["finetuned"],
        "block",
        lambda: slides.WITHIN_SLIDE,
    ),
}


def run_slide(name, gene_set, predictors, ridge_kind, output_dir, num_resamples):
    """Tests every gene of one slide, for each predictor and scale; writes tables."""
    start = time.time()
    slide = load.load_slide(name)
    columns = load.select_genes(slide, gene_set)
    counts = load.dense_counts(slide, columns)
    totals = slide.totals[slide.depth_ok]
    # Mean count as stored in the paper's tables (computed on the sparse matrix).
    mean_count = np.asarray(slide.counts[slide.depth_ok].mean(0)).ravel()[columns]
    messages = []
    for predictor in predictors:
        if predictor == "zeroshot":
            predictions = load.zero_shot(slide, columns)
        else:
            predictions = load.ridge(slide, columns, ridge_kind)
        for scale, metric in slides.METRIC.items():
            results = ng.compare(
                counts, predictions[scale], totals, scale, num_resamples=num_resamples
            )
            table = pd.DataFrame(
                {
                    "gene_id": slide.gene_ids[columns],
                    "gene_symbol": slide.symbols[columns],
                    "mean_count": mean_count,
                    f"rho_PO_{metric}": results.rho_PO.values,
                    slides.PRECISION_COLUMN[scale]: results.rho_OT.values,
                    "D_hat": results.D_hat.values,
                    "D_lo": results.D_lower.values,
                    "D_hi": results.D_upper.values,
                    "p_one_sided": results.p_value.values,
                    "q_value": results.q_value.values,
                    "reject_fdr_5pct": results.reject.values,
                }
            )
            table.to_csv(
                output_dir / f"per_gene_results_{name}_{metric}_{predictor}.csv",
                index=False,
            )
            summary = ng.summarize(results)
            above_diagonal = float((results.rho_PO > results.rho_OT).mean())
            stored_summary = {
                "sample_id": name,
                "predictor": predictor,
                "metric": metric,
                "n_spots": summary["num_spots"],
                "n_genes": summary["num_genes"],
                "n_reject": summary["num_reject"],
                "n_reject_below_diag": summary["num_significant"],
                "pct_reject_below_diag": summary["percent_significant"],
                "median_rho_OT": summary["median_rho_OT"],
                "median_rho_PO": summary["median_rho_PO"],
                "median_D": summary["median_D"],
                "frac_y_gt_x": above_diagonal,
            }
            summary_path = output_dir / f"summary_{name}_{metric}_{predictor}.json"
            summary_path.write_text(json.dumps(stored_summary))
            messages.append(f"{predictor}/{scale} {summary['num_significant']}")
    print(
        f"[{name}] {counts.shape[0]:,} spots, {counts.shape[1]:,} genes, "
        f"{time.time() - start:.0f}s; significant: {'; '.join(messages)}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("setting", choices=SETTINGS)
    parser.add_argument("--slides", nargs="*")
    parser.add_argument("--out")
    parser.add_argument("--num-resamples", type=int, default=1000)
    parser.add_argument("--redo", action="store_true")
    arguments = parser.parse_args()
    results_dir, gene_set, predictors, ridge_kind, default_slides = SETTINGS[
        arguments.setting
    ]
    output_dir = pathlib.Path(arguments.out) if arguments.out else results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in arguments.slides or default_slides():
        done = all(
            (output_dir / f"summary_{name}_{metric}_{predictor}.json").exists()
            for metric in slides.METRIC.values()
            for predictor in predictors
        )
        if done and not arguments.redo:
            continue
        run_slide(
            name, gene_set, predictors, ridge_kind, output_dir, arguments.num_resamples
        )


if __name__ == "__main__":
    main()
