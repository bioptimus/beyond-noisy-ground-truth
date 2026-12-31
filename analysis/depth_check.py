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

"""Spot depth on the log-count scale (Section 6.3, "Spot depth"); needs the raw data.

On the log-count scale the truth g(T) includes the spot's overall capture, so part of
Corr(P, log(1 + O)) can come from predicting depth alone. For each slide: spread of log
depth, mean correlation of log(1 + O) with log depth, and mean Corr(P, log(1 + O))
before and after removing log depth from both (partial correlation), for the zero-shot
predictor (M-Optimus panel genes) and, on dataset A, the cross-patient ridge. Prints the
tables stored in outputs/depth_check_prad_v2.txt and outputs/depth_check_other_v2.txt.

Usage: python analysis/depth_check.py
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# pylint: disable=wrong-import-position
import noisyground as ng
from paperlib import load
from paperlib import paths
from paperlib import readers
from paperlib import slides


def _residuals(matrix, covariate):
    """Residuals of each column of ``matrix`` after regression on ``covariate``."""
    covariate = covariate - covariate.mean()
    matrix = matrix - matrix.mean(0)
    slopes = (covariate @ matrix) / (covariate @ covariate)
    return matrix - np.outer(covariate, slopes)


def _mean_correlation(first, second):
    return float(ng.column_correlations(first, second).mean())


def _depth_correlation(log_counts, log_depth):
    repeated = np.repeat(log_depth[:, None], log_counts.shape[1], 1)
    return _mean_correlation(log_counts, repeated)


def dataset_a_table():
    """Depth statistics of every slide of dataset A (zero-shot and ridge)."""
    rows = []
    # Order of the sample table, as in the stored output.
    for name in slides.prad_samples().index:
        slide = load.load_slide(name)
        columns = load.select_genes(slide, "panel")
        log_counts = np.log1p(load.dense_counts(slide, columns))
        log_depth = np.log(slide.totals[slide.depth_ok])
        zero_shot = load.zero_shot(slide, columns)["log1p"]
        ridge = load.ridge(slide, columns, "hest")["log1p"]
        outputs_path = (
            paths.M_OPTIMUS_OUTPUTS / f"paper-spotcenter-{name}" / f"{name}.zarr"
        )
        outputs = readers.read_zarr3_array(outputs_path / "outputs")
        predicted_total = outputs[slide.depth_ok].astype(float).sum(1)
        rows.append(
            {
                "sid": name,
                "cv_logN": float(log_depth.std()),
                "corr_logN_logtot": float(
                    np.corrcoef(log_depth, np.log(predicted_total))[0, 1]
                ),
                "corr_Y_logN": _depth_correlation(log_counts, log_depth),
                "zs": _mean_correlation(log_counts, zero_shot),
                "zs_partial": _mean_correlation(
                    _residuals(log_counts, log_depth), _residuals(zero_shot, log_depth)
                ),
                "ft": _mean_correlation(log_counts, ridge),
                "ft_partial": _mean_correlation(
                    _residuals(log_counts, log_depth), _residuals(ridge, log_depth)
                ),
            }
        )
    return pd.DataFrame(rows).set_index("sid")


def print_dataset_b():
    """Prints the depth statistics of six slides of dataset B (zero-shot)."""
    for name in ["TENX157", "TENX143", "TENX158", "TENX141", "ZEN36", "BRCA10X"]:
        slide = load.load_slide(name)
        columns = load.select_genes(slide, "panel")
        log_counts = np.log1p(load.dense_counts(slide, columns))
        totals = slide.totals[slide.depth_ok]
        log_depth = np.log(totals)
        zero_shot = load.zero_shot(slide, columns)["log1p"]
        partial = _mean_correlation(
            _residuals(log_counts, log_depth), _residuals(zero_shot, log_depth)
        )
        print(
            f"{name}: median UMI/spot {int(np.median(totals))}, sd log depth "
            f"{log_depth.std():.2f}, corr(Y, log depth) "
            f"{_depth_correlation(log_counts, log_depth):.2f}, zero-shot corr "
            f"{_mean_correlation(log_counts, zero_shot):.3f} -> depth removed "
            f"{partial:.3f}",
            flush=True,
        )


def main():
    pd.set_option("display.width", 200)
    print(dataset_a_table().round(3).to_string())
    print_dataset_b()


if __name__ == "__main__":
    main()
