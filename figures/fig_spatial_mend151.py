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

"""Figure 7: EPCAM and FOXA1 on slide MEND151 (needs its image, counts and predictions).

Panels: H&E, observed log(1 + count), observed smoothed over neighboring spots,
cross-patient ridge prediction and zero-shot M-Optimus output.

Usage: python figures/fig_spatial_mend151.py [--out DIR]
"""

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import tifffile
from scipy import spatial

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# pylint: disable=wrong-import-position
from paperlib import figure_style
from paperlib import load
from paperlib import paths
from paperlib import readers

pyplot = figure_style.pyplot
SLIDE = "MEND151"
GENES = ["EPCAM", "FOXA1"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(paths.OUTPUTS / "recomputed" / "figures"))
    output_dir = pathlib.Path(parser.parse_args().out)
    output_dir.mkdir(parents=True, exist_ok=True)
    slide = load.load_slide(SLIDE)
    _, _, _, coordinates = readers.read_h5ad_counts(paths.HEST / "st" / f"{SLIDE}.h5ad")
    keep = np.load(
        paths.M_OPTIMUS_OUTPUTS / f"paper-spotcenter-{SLIDE}" / f"{SLIDE}_keep_mask.npy"
    )
    coordinates = coordinates[keep][slide.depth_ok]
    ridge_results = pd.read_csv(
        paths.CROSS_PATIENT_RESULTS
        / f"per_gene_results_{SLIDE}_pearson_log1p_finetuned.csv"
    ).set_index("gene_symbol")
    zero_shot_results = pd.read_csv(
        paths.PANEL_RESULTS / f"per_gene_results_{SLIDE}_pearson_log1p_zeroshot.csv"
    ).set_index("gene_symbol")
    tiff = tifffile.TiffFile(next((paths.HEST / "wsis").glob(f"{SLIDE}.*")))
    page = tiff.pages[3]
    image = page.asarray()
    downsampling = tiff.pages[0].shape[1] / page.shape[1]
    points = coordinates / downsampling
    tree = spatial.cKDTree(coordinates)
    pitch = np.median(tree.query(coordinates, k=2)[0][:, 1])
    neighbors = tree.query_ball_point(coordinates, r=1.2 * pitch)
    x_range = (points[:, 0].min() - 30, points[:, 0].max() + 30)
    y_range = (points[:, 1].min() - 30, points[:, 1].max() + 30)
    figure, axes = pyplot.subplots(
        len(GENES), 5, figsize=(7.2, 3.3), gridspec_kw={"wspace": 0.04, "hspace": 0.22}
    )
    for row, gene in enumerate(GENES):
        columns = [int(np.where(slide.symbols == gene)[0][0])]
        observed = np.log1p(load.dense_counts(slide, columns)[:, 0])
        smoothed = np.array([observed[spots].mean() for spots in neighbors])
        ridge = load.ridge(slide, columns, "hest")["log1p"][:, 0]
        zero_shot = load.zero_shot(slide, columns)["log1p"][:, 0]
        panels = [
            (None, "H&E"),
            (observed, "Observed"),
            (smoothed, "Observed,\nsmoothed"),
            (ridge, "Ridge\n(other patient)"),
            (zero_shot, "Zero-shot\nM-Optimus"),
        ]
        for column, (values, title) in enumerate(panels):
            ax = axes[row, column]
            ax.imshow(image, alpha=1.0 if values is None else 0.35)
            ax.set_xlim(*x_range)
            ax.set_ylim(y_range[1], y_range[0])
            ax.set_axis_off()
            if values is not None:
                low, high = np.quantile(values, [0.01, 0.99])
                ax.scatter(
                    points[:, 0],
                    points[:, 1],
                    c=values,
                    s=1.6,
                    cmap="viridis",
                    vmin=low,
                    vmax=high,
                    lw=0,
                )
            if row == 0:
                ax.set_title(title, fontsize=8)
        axes[row, 0].text(
            -0.08,
            0.5,
            gene,
            transform=axes[row, 0].transAxes,
            rotation=90,
            va="center",
            ha="right",
            fontsize=9,
            fontstyle="italic",
        )
        ridge_row, zero_shot_row = ridge_results.loc[gene], zero_shot_results.loc[gene]
        axes[row, 4].text(
            1.03,
            0.5,
            f"Corr(Y,g(T)) = {ridge_row.rho_OT_log1p_exact:.2f}\n"
            f"ridge: Corr(P,Y) = {ridge_row.rho_PO_pearson_log1p:.2f}\n"
            f"zero-shot: {zero_shot_row.rho_PO_pearson_log1p:.2f}",
            transform=axes[row, 4].transAxes,
            va="center",
            fontsize=6.5,
        )
    figure.savefig(output_dir / "fig_spatial_MEND151.png")
    pyplot.close(figure)
    print("written", output_dir / "fig_spatial_MEND151.png")


if __name__ == "__main__":
    main()
