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

"""Count-splitting check of the test on dataset A (Section 4.6 and Figure 8).

Every count is split binomially, O1 ~ Bin(O, 1/2), O2 = O - O1. The test is run on O1
alone (half depth); each gene it flags is checked on O2 with
Corr(P, h(O2)) > Corr(h(O1), h(O2)), which needs no estimator. Spots and genes are those
of the main analysis; spots with an empty half are dropped.
  --predictor finetuned: cross-patient ridge, all genes -> results_csplit_all_v15
  --predictor zeroshot: M-Optimus output, panel genes -> results_csplit_v15_zeroshot

Usage: python pipeline/run_count_splitting.py --predictor finetuned [--slides ...]
"""

import argparse
import json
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


def run_slide(name, predictor, reference_dir, output_dir, num_resamples):
    """Runs the half-depth test and the held-out check on one slide."""
    slide = load.load_slide(name)
    counts = slide.counts[slide.depth_ok].tocsr()
    first, second = ng.count_split(
        counts, np.random.default_rng([20261210, int(name[4:])])
    )
    first_totals, second_totals = ng.spot_totals(first), ng.spot_totals(second)
    kept = (first_totals > 0) & (second_totals > 0)
    # The genes of the main analysis.
    reference = pd.read_csv(
        reference_dir / f"per_gene_results_{name}_pearson_log1p_{predictor}.csv"
    )
    position = {gene: i for i, gene in enumerate(slide.gene_ids)}
    columns = [position[gene] for gene in reference.gene_id]
    first_counts = np.asarray(first.tocsc()[:, columns].todense())[kept]
    second_counts = np.asarray(second.tocsc()[:, columns].todense())[kept]
    if predictor == "zeroshot":
        predictions = load.zero_shot(slide, columns, rows=kept)
    else:
        predictions = load.ridge(slide, columns, "hest", rows=kept)
    summaries = []
    for scale, metric in slides.METRIC.items():
        results = ng.compare(
            first_counts,
            predictions[scale],
            first_totals[kept],
            scale,
            num_resamples=num_resamples,
            seed=20261211,
        )
        check = ng.heldout_check(
            predictions[scale],
            first_counts,
            second_counts,
            first_totals[kept],
            second_totals[kept],
            scale,
        )
        table = pd.DataFrame(
            {
                "gene_id": reference.gene_id,
                "gene_symbol": reference.gene_symbol,
                "rho_PO_half": results.rho_PO.values,
                "rho_OT_half": results.rho_OT.values,
                "D_hat": results.D_hat.values,
                "p_one_sided": results.p_value.values,
                "q_value": results.q_value.values,
                "reject_fdr_5pct": results.reject.values,
                "reject_below_diag": results.significant.values,
                "heldout_corr_O1_O2": check.corr_O1_O2.values,
                "heldout_corr_P_O2": check.corr_P_O2.values,
                "heldout_win": check.win.values,
            }
        )
        table.to_csv(output_dir / f"per_gene_{name}_{metric}.csv", index=False)
        flagged, win = results.significant.values, check.win.values
        margin = (check.corr_P_O2 - check.corr_O1_O2).values
        summary = {
            "sample_id": name,
            "metric": metric,
            "n_spots": int(kept.sum()),
            "n_genes": len(columns),
            "n_reject_half": int(flagged.sum()),
            "heldout_win_among_rejected": (
                float(win[flagged].mean()) if flagged.any() else float("nan")
            ),
            "heldout_win_among_not_rejected": float(win[~results.reject.values].mean()),
            "heldout_margin_rejected": (
                float(margin[flagged].mean()) if flagged.any() else float("nan")
            ),
        }
        (output_dir / f"summary_{name}_{metric}.json").write_text(json.dumps(summary))
        summaries.append(summary)
    print(
        f"[{name}] "
        + "; ".join(
            f"{s['metric']}: {s['n_reject_half']} flagged at half depth, "
            f"held-out win {s['heldout_win_among_rejected']:.2f}"
            for s in summaries
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--predictor", choices=["finetuned", "zeroshot"], default="finetuned"
    )
    parser.add_argument("--slides", nargs="*")
    parser.add_argument("--out")
    parser.add_argument("--num-resamples", type=int, default=1000)
    parser.add_argument("--redo", action="store_true")
    arguments = parser.parse_args()
    if arguments.predictor == "finetuned":
        reference_dir, default_dir = (
            paths.CROSS_PATIENT_RESULTS,
            paths.COUNT_SPLITTING_RESULTS,
        )
    else:
        reference_dir = paths.PANEL_RESULTS
        default_dir = paths.ZERO_SHOT_COUNT_SPLITTING_RESULTS
    output_dir = pathlib.Path(arguments.out) if arguments.out else default_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in arguments.slides or slides.prad():
        if (
            output_dir / f"summary_{name}_pearson_log1p.json"
        ).exists() and not arguments.redo:
            continue
        run_slide(
            name,
            arguments.predictor,
            reference_dir,
            output_dir,
            arguments.num_resamples,
        )


if __name__ == "__main__":
    main()
