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

"""Simulation check of pi1, the fraction of genes with D > 0 (Section 4.5, Table 1).

Model of Section 5: T ~ Gamma(mean, coefficient of variation), O | T ~ Poisson(T),
P = rho_PT standardized(T) + sqrt(1 - rho_PT^2) Z. The true D is rho_PT c - c^2 with
c = Corr(O, T). For each gene: D_hat with the Poisson estimator, 95% percentile
bootstrap interval (200 resamples of 1,000 spots) and one-sided p-value. Then
Benjamini-Hochberg at 5%, and pi1 by noisyground.pi1. Four scenarios for the
distribution of rho_PT, 20 replicate data sets of 400 genes each.

Writes <out>/pi1_sim/<scenario>_<replicate>.csv (per gene, reusing files already there)
and <out>/pi1_sim_summary.csv. With --summary-only, summarizes the per-gene files
bundled in outputs/pi1_sim (seconds); the full simulation takes about an hour.

Usage: python analysis/simulation_pi1.py [--out DIR] [--summary-only]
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

NUM_GENES = 400
NUM_SPOTS = 1000
NUM_RESAMPLES = 200
NUM_REPLICATES = 20
SCENARIOS = ["few_wins", "some_wins", "many_wins", "near_boundary"]


def _draw_rho_pt(scenario, rng, precision):
    """Draws the correlation of the prediction with the truth, one per gene."""
    if scenario == "few_wins":
        return rng.uniform(0.0, 0.75, NUM_GENES)
    if scenario == "some_wins":
        return rng.uniform(0.0, 1.0, NUM_GENES)
    if scenario == "many_wins":
        return rng.beta(4, 1.5, NUM_GENES)
    # Near the boundary: true D ~ N(-0.03, 0.03), most genes just below the parabola.
    true_d = rng.normal(-0.03, 0.03, NUM_GENES)
    return np.clip((true_d + precision**2) / precision, 0, 1)


def _row_correlations(first, second):
    first = first - first.mean(-1, keepdims=True)
    second = second - second.mean(-1, keepdims=True)
    norms = (first * first).sum(-1) * (second * second).sum(-1)
    return (first * second).sum(-1) / np.sqrt(norms + 1e-300)


def _d_hat(counts, prediction):
    """D_hat with the Poisson estimator, along the last axis."""
    mean, variance = counts.mean(-1), counts.var(-1, ddof=1)
    precision_squared = np.clip((variance - mean) / np.maximum(variance, 1e-12), 0, 1)
    return _row_correlations(prediction, counts) - precision_squared


def simulate_replicate(scenario, replicate):
    """Simulates one data set and returns its per-gene table."""
    rng = np.random.default_rng(1000 * SCENARIOS.index(scenario) + replicate)
    mean = np.exp(rng.uniform(np.log(0.5), np.log(5), NUM_GENES))
    variation = rng.uniform(0.3, 1.5, NUM_GENES)
    signal = (mean * variation) ** 2
    precision = np.sqrt(signal / (signal + mean))
    rho_pt = _draw_rho_pt(scenario, rng, precision)
    true_d = rho_pt * precision - precision**2
    rows = []
    for gene in range(NUM_GENES):
        shape = 1 / variation[gene] ** 2
        truth = rng.gamma(shape, mean[gene] / shape, NUM_SPOTS)
        counts = rng.poisson(truth).astype(float)
        standardized = (truth - truth.mean()) / truth.std()
        noise = rng.standard_normal(NUM_SPOTS)
        prediction = (
            rho_pt[gene] * standardized + np.sqrt(1 - rho_pt[gene] ** 2) * noise
        )
        index = rng.integers(0, NUM_SPOTS, (NUM_RESAMPLES, NUM_SPOTS))
        bootstrap = _d_hat(counts[index], prediction[index])
        lower, upper = np.quantile(bootstrap, [0.025, 0.975])
        p_value = (bootstrap <= 0).mean()
        rows.append((true_d[gene], _d_hat(counts, prediction), lower, upper, p_value))
    return pd.DataFrame(rows, columns=["D_true", "D_hat", "D_lo", "D_hi", "p"])


def summarize_replicate(table, scenario, replicate):
    """Compares pi1 and the Benjamini-Hochberg rejections with the truth."""
    estimate = ng.pi1(
        table.D_hat.values,
        lower=table.D_lo.values,
        upper=table.D_hi.values,
        num_resamples=60,
        seed=replicate,
    )
    true_pi1 = (table.D_true > 0).mean()
    reject, _ = ng.benjamini_hochberg(table.p.values, 0.05)
    false_discoveries = (reject & (table.D_true <= 0)).sum() / max(reject.sum(), 1)
    return {
        "scenario": scenario,
        "rep": replicate,
        "true_pi1": true_pi1,
        "EB": estimate.pi1,
        "EB_lo": estimate.pi1_lower,
        "EB_hi": estimate.pi1_upper,
        "covered": estimate.pi1_lower <= true_pi1 <= estimate.pi1_upper,
        "point_above": (table.D_hat > 0).mean(),
        "BH_rejected": reject.mean(),
        "BH_false_disc": false_discoveries,
        "true_D_002": (table.D_true > 0.02).mean(),
        "EB_D_002": estimate["pi1_above_0.02"],
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default=str(paths.OUTPUTS / "recomputed"))
    parser.add_argument("--summary-only", action="store_true")
    arguments = parser.parse_args()
    output_dir = pathlib.Path(arguments.out)
    if arguments.summary_only:
        simulation_dir = paths.OUTPUTS / "pi1_sim"
    else:
        simulation_dir = output_dir / "pi1_sim"
    simulation_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    rows = []
    for scenario in SCENARIOS:
        for replicate in range(NUM_REPLICATES):
            path = simulation_dir / f"{scenario}_{replicate}.csv"
            if not path.exists():
                if arguments.summary_only:
                    continue
                simulate_replicate(scenario, replicate).to_csv(path, index=False)
                print(scenario, replicate, f"{time.time() - start:.0f}s", flush=True)
            rows.append(summarize_replicate(pd.read_csv(path), scenario, replicate))
    if rows:
        summary = pd.DataFrame(rows)
        summary.to_csv(output_dir / "pi1_sim_summary.csv", index=False)
        columns = ["true_pi1", "EB", "point_above", "BH_rejected", "BH_false_disc"]
        columns += ["covered", "true_D_002", "EB_D_002"]
        print(summary.groupby("scenario")[columns].mean().round(3).to_string())
        print("replicates done:", len(summary))


if __name__ == "__main__":
    main()
