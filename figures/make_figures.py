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

"""Figures of Section 6 and Appendix B from the bundled tables (all but Figure 7).

  fig_pi1_forest.png              Figure 3   pi1 per setting (95% interval), both scales
  fig_prad_regime.png             Figure 4   cross-patient regime plots, dataset A
  fig_pi1_expression.png          Figure 5   pi1 by mean-count bin, dataset A
  fig_pi1_precision.png           Figure 6   per-slide pi1 against median precision
  fig_count_splitting.png         Figure 8   count-splitting check
  fig_prad_perslide.png           Figure 9   per-slide significant percentage
  fig_zeroshot_prad.png           Figure 10  zero-shot regime plots, dataset A
  fig_zeroshot_breast_rectal.png  Figure 11  zero-shot regime plots, BRCA10X and ZEN36
  fig_within_slide.png            Figure 12  within-slide regime plots
(figure numbers as in the v2 manuscript). The pi1 panels read pi1_estimates.csv,
pi1_slides.csv and reorg/ from --tables (default: the paper's tables in outputs/; use
outputs/recomputed after analysis/pi1_and_genes.py).

Usage: python figures/make_figures.py [--tables DIR] [--out DIR]
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd
from matplotlib import lines

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

# pylint: disable=wrong-import-position
from paperlib import figure_style
from paperlib import paths
from paperlib import slides
from paperlib import tables

pyplot = figure_style.pyplot
SCALE = {"prop": "proportion", "log": "log1p"}
TECHNOLOGY_COLORS = {
    "Visium, prostate": "#9fd3c7",
    "Visium, other tissue": "#0f7b6c",
    "Xenium": "#2a6fbb",
    "Xenium 5K": "#7a5bb5",
}


def _title(scale_key):
    return figure_style.TITLE[SCALE[scale_key]]


def forest(estimates, single_slides, summary, output_dir):
    """Figure 3: pi1 per setting, with the significant percentage."""

    def dataset_a(name, scale):
        label = "log-count" if scale == "log" else "proportion, Rmax>=0.15"
        row = estimates[(estimates.set == name) & (estimates.scale == label)].iloc[0]
        return row.EB_pct, row.EB_lo, row.EB_hi, row.EB_D002_pct, row.rejected_pct

    rows = [
        (
            "Cross-patient, dataset A (23)",
            figure_style.FOCAL,
            "main",
            {scale: dataset_a("ridge, all genes", scale) for scale in SCALE},
        ),
        (
            "Zero-shot, dataset A (23)",
            figure_style.ZERO_SHOT,
            "main",
            {scale: dataset_a("zero-shot, panel genes", scale) for scale in SCALE},
        ),
    ]
    for group, label in [
        ("B Visium", "Zero-shot, B Visium (2)"),
        ("B Xenium 5K", "Zero-shot, B Xenium 5K (3)"),
        ("B Xenium", "Zero-shot, B Xenium (5)"),
    ]:
        values = {}
        for scale in SCALE:
            selected = (
                (summary.kind == "groups")
                & (summary.setting == f"zero-shot, {group}")
                & (summary.scale == scale)
            )
            row = summary[selected].iloc[0]
            values[scale] = (row.pi1, row.lo, row.hi, row.pi1_002, row.sig_pct)
        rows.append((label, figure_style.ZERO_SHOT, "main", values))
    for name in slides.WITHIN_SLIDE:
        values = {}
        for scale in SCALE:
            selected = (
                (single_slides.kind == "within")
                & (single_slides.sid == name)
                & (single_slides.scale == scale)
            )
            row = single_slides[selected].iloc[0]
            values[scale] = (
                row.EB_pct,
                row.EB_lo,
                row.EB_hi,
                row.EB_D002_pct,
                row.rejected_pct,
            )
        rows.append((f"Within-slide, {name}", "#888888", "illustration", values))
    figure, axes = pyplot.subplots(
        1, 2, figsize=(7.2, 3.6), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    positions = np.arange(len(rows))[::-1].astype(float)
    positions[-3:] -= 0.5
    for ax, scale in zip(axes, ["prop", "log"]):
        for position, (_, color, _, values) in zip(positions, rows):
            pi1, lower, upper, above_002, significant = values[scale]
            ax.plot(
                [lower, upper],
                [position, position],
                color=color,
                lw=1.6,
                solid_capstyle="butt",
            )
            ax.plot(pi1, position, "o", color=color, ms=5.5, zorder=3)
            ax.plot(
                above_002,
                position,
                "o",
                mfc="white",
                mec=color,
                ms=4.5,
                zorder=3,
                mew=1,
            )
            ax.plot(significant, position, "x", color="black", ms=4.5, mew=1, zorder=4)
        ax.set_xlim(-2, 100)
        ax.set_title(_title(scale))
        ax.set_xlabel("Tested (slide, gene) pairs (%)")
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.axhline(positions[-3] + 0.75, color="#bbbbbb", lw=0.6, ls=":")
        ax.tick_params(axis="y", labelsize=8)
    axes[0].set_yticks(positions)
    axes[0].set_yticklabels([row[0] for row in rows])
    for tick_label, row in zip(axes[0].get_yticklabels(), rows):
        if row[2] == "illustration":
            tick_label.set_color("#555555")
    handles = [
        lines.Line2D(
            [],
            [],
            color="black",
            marker="o",
            ls="-",
            lw=1.6,
            ms=5,
            label=r"estimated, $\hat\pi_1$ (95% interval)",
        ),
        lines.Line2D(
            [],
            [],
            color="black",
            marker="o",
            ls="",
            mfc="white",
            ms=4.5,
            label=r"estimated, gain $D>0.02$",
        ),
        lines.Line2D(
            [],
            [],
            color="black",
            marker="x",
            ls="",
            ms=4.5,
            label="significant (FDR 5%)",
        ),
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.55, -0.08),
        fontsize=8,
    )
    figure.savefig(output_dir / "fig_pi1_forest.png")
    pyplot.close(figure)


def by_expression(summary, output_dir):
    """Figure 5: pi1 by mean-count bin on dataset A."""
    bins = summary[summary.kind == "bins"]
    figure, axes = pyplot.subplots(
        1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    for ax, scale in zip(axes, ["prop", "log"]):
        for setting, color, offset in [
            ("cross-patient", figure_style.FOCAL, -0.06),
            ("zero-shot", figure_style.ZERO_SHOT, 0.06),
        ]:
            selected = bins[(bins.setting == setting) & (bins.scale == scale)]
            selected = selected.sort_values("bin_lo")
            positions = np.arange(len(selected)) + offset
            ax.errorbar(
                positions,
                selected.pi1,
                yerr=[selected.pi1 - selected.lo, selected.hi - selected.pi1],
                color=color,
                marker="o",
                ms=4.5,
                lw=1.4,
                capsize=0,
                label=setting,
            )
        ax.set_xticks(range(4))
        ax.set_xticklabels(["0.5–1", "1–2", "2–5", "≥5"])
        ax.set_xlabel("Mean count per spot")
        ax.set_title(_title(scale))
        ax.set_ylim(-2, 60)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.margins(x=0.08)
        ax.tick_params(axis="y", labelsize=8)
    axes[0].set_ylabel(r"Estimated fraction $\hat\pi_1$ (%)")
    axes[1].legend(loc="upper right", fontsize=8)
    figure.savefig(output_dir / "fig_pi1_expression.png")
    pyplot.close(figure)


def by_precision(per_slide, output_dir):
    """Figure 6: per-slide pi1 against the median precision of the measurement."""
    technology = {"BRCA10X": "Visium, other tissue", "ZEN36": "Visium, other tissue"}
    technology.update({name: "Xenium" for name in slides.DATASET_B["Xenium"]})
    technology.update({name: "Xenium 5K" for name in slides.DATASET_B["Xenium 5K"]})
    per_slide = per_slide.assign(
        group=[technology.get(name, "Visium, prostate") for name in per_slide.sid]
    )
    figure, axes = pyplot.subplots(
        1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw={"wspace": 0.08}
    )
    for index, (ax, scale) in enumerate(zip(axes, ["prop", "log"])):
        cross_patient = per_slide[
            (per_slide.setting == "cross-patient") & (per_slide.scale == scale)
        ]
        ax.scatter(
            cross_patient.med_prec,
            cross_patient.pi1,
            marker="s",
            s=16,
            facecolor="none",
            edgecolor="#555555",
            lw=0.8,
            zorder=2,
        )
        for group, color in TECHNOLOGY_COLORS.items():
            zero_shot = per_slide[
                (per_slide.setting == "zero-shot")
                & (per_slide.scale == scale)
                & (per_slide.group == group)
            ]
            ax.scatter(
                zero_shot.med_prec, zero_shot.pi1, s=18, color=color, lw=0, zorder=3
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(-3, 100)
        precision_label = (
            r"$\widehat{\mathrm{Corr}}(\tilde O,\tilde T)$"
            if scale == "prop"
            else r"$\widehat{\mathrm{Corr}}(Y,g(T))$"
        )
        ax.set_xlabel("Median precision of a spot\n" + precision_label)
        ax.set_title(_title(scale))
        ax.grid(color="#eeeeee", lw=0.6)
        ax.set_axisbelow(True)
        figure_style.letter(ax, "ab"[index], dx=-0.12 if index else -0.2)
    axes[0].set_ylabel(r"Estimated fraction $\hat\pi_1$ (%)")
    handles = [
        lines.Line2D(
            [], [], ls="", marker="o", ms=4.5, color=color, label=f"zero-shot, {group}"
        )
        for group, color in TECHNOLOGY_COLORS.items()
    ]
    handles.append(
        lines.Line2D(
            [],
            [],
            ls="",
            marker="s",
            ms=4.5,
            mfc="none",
            mec="#555555",
            label="cross-patient, Visium, prostate",
        )
    )
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.2),
        fontsize=7.5,
    )
    figure.savefig(output_dir / "fig_pi1_precision.png")
    pyplot.close(figure)


def cross_patient_regime(prad, output_dir):
    """Figure 4: cross-patient regime plots (proportion: precision >= 0.15)."""
    figure, axes = pyplot.subplots(
        1, 2, figsize=(7.2, 3.7), gridspec_kw={"wspace": 0.3}
    )
    for index, (ax, scale) in enumerate(zip(axes, ["prop", "log"])):
        table = tables.load_results(
            paths.CROSS_PATIENT_RESULTS,
            "finetuned",
            SCALE[scale],
            prad,
            0.15 if scale == "prop" else None,
        )
        title = f"{_title(scale)}: {len(table):,} (slide, gene) pairs"
        figure_style.regime(ax, table, SCALE[scale], title)
        figure_style.letter(ax, "ab"[index])
    figure.savefig(output_dir / "fig_prad_regime.png")
    pyplot.close(figure)


def _per_slide_summaries(folder, predictor, scale, prad):
    metric = slides.METRIC[SCALE[scale]]
    summaries = [
        json.loads((folder / f"summary_{name}_{metric}_{predictor}.json").read_text())
        for name in prad
    ]
    return pd.DataFrame(summaries).set_index("sample_id").loc[prad]


def _patient_split(prad):
    samples = slides.prad_samples()
    return (samples.loc[prad, "patient"] == samples.loc[prad[0], "patient"]).sum() - 0.5


def per_slide_bars(prad, output_dir):
    """Figure 9: per-slide significant percentage, cross-patient."""
    figure, ax = pyplot.subplots(figsize=(7.2, 2.6))
    positions = np.arange(len(prad))
    width = 0.38
    for index, (scale, color) in enumerate(
        [("prop", figure_style.ORANGE), ("log", figure_style.BLUE)]
    ):
        summaries = _per_slide_summaries(
            paths.CROSS_PATIENT_RESULTS, "finetuned", scale, prad
        )
        ax.bar(
            positions + (index - 0.5) * width,
            summaries.pct_reject_below_diag,
            width,
            color=color,
            label=_title(scale),
        )
    split = _patient_split(prad)
    ax.axvline(split, color="black", lw=0.6, ls=":")
    ax.text(split / 2, 57, "patient 1 (trained on patient 2)", ha="center", fontsize=7)
    ax.text(
        (split + len(prad) - 1) / 2,
        57,
        "patient 2 (trained on patient 1)",
        ha="center",
        fontsize=7,
    )
    ax.set_ylim(0, 62)
    ax.set_xlim(-0.7, len(prad) - 0.3)
    ax.set_xticks(positions)
    ax.set_xticklabels(prad, rotation=60, ha="right")
    ax.set_ylabel("Significant genes (%)")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 0.86), fontsize=7)
    figure.savefig(output_dir / "fig_prad_perslide.png")
    pyplot.close(figure)


def zero_shot_dataset_a(prad, output_dir):
    """Figure 10: zero-shot regime plots and per-slide bars, dataset A."""
    figure = pyplot.figure(figsize=(7.2, 6.4))
    grid = figure.add_gridspec(
        2, 2, height_ratios=[1.15, 0.85], hspace=0.55, wspace=0.3
    )
    for index, scale in enumerate(["log", "prop"]):
        ax = figure.add_subplot(grid[0, index])
        table = tables.load_results(paths.PANEL_RESULTS, "zeroshot", SCALE[scale], prad)
        title = f"{_title(scale)}: {len(table):,} (slide, gene) pairs"
        figure_style.regime(ax, table, SCALE[scale], title)
        figure_style.letter(ax, "ab"[index])
    ax = figure.add_subplot(grid[1, :])
    positions = np.arange(len(prad))
    width = 0.2
    bars = [
        ("zero-shot, log-count", "zeroshot", "log", figure_style.BLUE, 1.0),
        ("ridge, log-count", "finetuned", "log", figure_style.BLUE, 0.35),
        ("zero-shot, proportion", "zeroshot", "prop", figure_style.ORANGE, 1.0),
        ("ridge, proportion", "finetuned", "prop", figure_style.ORANGE, 0.35),
    ]
    for index, (label, predictor, scale, color, alpha) in enumerate(bars):
        summaries = _per_slide_summaries(paths.PANEL_RESULTS, predictor, scale, prad)
        ax.bar(
            positions + (index - 1.5) * width,
            summaries.pct_reject_below_diag,
            width,
            color=color,
            alpha=alpha,
            label=label,
        )
    split = _patient_split(prad)
    ax.axvline(split, color="black", lw=0.6, ls=":")
    ax.text(split / 2, 61, "patient 1", ha="center", fontsize=7)
    ax.text((split + len(prad) - 1) / 2, 61, "patient 2", ha="center", fontsize=7)
    ax.set_ylim(0, 66)
    ax.set_xlim(-0.7, len(prad) - 0.3)
    ax.set_xticks(positions)
    ax.set_xticklabels(prad, rotation=60, ha="right")
    ax.set_ylabel("Genes where prediction\nis better (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=6.5, ncol=4)
    figure_style.letter(ax, "c", dx=-0.065)
    figure.savefig(output_dir / "fig_zeroshot_prad.png")
    pyplot.close(figure)


def _load_count_splitting(folder):
    parts = []
    for path in sorted(pathlib.Path(folder).glob("per_gene_*_pearson_*.csv")):
        table = pd.read_csv(path)
        table["slide"] = path.name.split("per_gene_")[1].split("_pearson")[0]
        table["scale"] = "log" if "log1p" in path.name else "prop"
        parts.append(table)
    return pd.concat(parts)


def count_splitting(output_dir):
    """Figure 8: count-splitting check."""
    ridge = _load_count_splitting(paths.COUNT_SPLITTING_RESULTS)
    zero_shot = _load_count_splitting(paths.ZERO_SHOT_COUNT_SPLITTING_RESULTS)
    figure, axes = pyplot.subplots(
        1, 3, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.55}
    )
    rng = np.random.default_rng(0)
    panels = [
        (axes[0], ridge, "Ridge (all genes)", "a"),
        (axes[1], zero_shot, "Zero-shot M-Optimus\n(panel genes)", "b"),
    ]
    for ax, table, title, panel_letter in panels:
        position = 0
        ticks, tick_labels = [], []
        for scale, color in [("log", figure_style.BLUE), ("prop", figure_style.ORANGE)]:
            on_scale = table[table.scale == scale]
            groups = [
                ("flagged", on_scale.reject_below_diag, 1.0),
                ("not\nflagged", ~on_scale.reject_fdr_5pct, 0.45),
            ]
            for group, mask, alpha in groups:
                selected = on_scale[mask]
                rate = selected.heldout_win.mean()
                ax.bar(position, 100 * rate, 0.7, color=color, alpha=alpha)
                per_slide = selected.groupby("slide").heldout_win.agg(["mean", "size"])
                per_slide = per_slide[per_slide["size"] >= 5]
                jitter = rng.uniform(-0.2, 0.2, len(per_slide))
                ax.scatter(
                    position + jitter,
                    100 * per_slide["mean"],
                    s=4,
                    color="black",
                    lw=0,
                    zorder=3,
                )
                ax.text(position, 104, f"{100 * rate:.0f}%", ha="center", fontsize=7)
                ticks.append(position)
                tick_labels.append(group)
                position += 1.15
            position += 0.6
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels, fontsize=6.5)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        transform = ax.get_xaxis_transform()
        ax.text(
            0.575,
            -0.32,
            "log-count",
            transform=transform,
            ha="center",
            fontsize=7,
            color=figure_style.BLUE,
        )
        ax.text(
            3.33,
            -0.32,
            "proportion",
            transform=transform,
            ha="center",
            fontsize=7,
            color=figure_style.ORANGE,
        )
        ax.set_title(title, pad=8)
        figure_style.letter(ax, panel_letter, dx=-0.3)
    axes[0].set_ylabel("Prediction better on\nheld-out half (%)")
    ax = axes[2]
    full_depth = {}
    for scale, scale_name in SCALE.items():
        metric = slides.METRIC[scale_name]
        pattern = f"summary_*_{metric}_finetuned.json"
        full_depth[scale] = sum(
            json.loads(path.read_text())["n_reject_below_diag"]
            for path in paths.CROSS_PATIENT_RESULTS.glob(pattern)
        )
    half_depth = {
        scale: int(ridge[ridge.scale == scale].reject_below_diag.sum())
        for scale in SCALE
    }
    num_pairs = int((ridge.scale == "log").sum())
    for index, (scale, color) in enumerate(
        [("log", figure_style.BLUE), ("prop", figure_style.ORANGE)]
    ):
        for offset, (value, alpha) in enumerate(
            [(full_depth[scale], 0.45), (half_depth[scale], 1.0)]
        ):
            position = index * 2.6 + offset
            ax.bar(position, 100 * value / num_pairs, 0.8, color=color, alpha=alpha)
            ax.text(
                position,
                100 * value / num_pairs + 0.5,
                f"{value:,}",
                ha="center",
                fontsize=6.5,
            )
    ax.set_xticks([0, 1, 2.6, 3.6])
    ax.set_xticklabels(["full\ndepth", "half\ndepth"] * 2, fontsize=6.5)
    transform = ax.get_xaxis_transform()
    ax.text(
        0.5,
        -0.32,
        "log-count",
        transform=transform,
        ha="center",
        fontsize=7,
        color=figure_style.BLUE,
    )
    ax.text(
        3.1,
        -0.32,
        "proportion",
        transform=transform,
        ha="center",
        fontsize=7,
        color=figure_style.ORANGE,
    )
    ax.set_ylabel("Pairs where prediction\nis better (%)")
    ax.set_ylim(0, 28)
    ax.set_title("Ridge: halving the\ndepth adds wins", pad=8)
    figure_style.letter(ax, "c", dx=-0.3)
    figure.savefig(output_dir / "fig_count_splitting.png")
    pyplot.close(figure)


def within_slide(output_dir):
    """Figure 12: within-slide regime plots on three Visium slides."""
    figure, axes = pyplot.subplots(
        1, 3, figsize=(7.2, 2.75), sharey=True, gridspec_kw={"wspace": 0.12}
    )
    panels = [
        ("BRCA10X", "Breast (10x Visium)"),
        ("ZEN36", "Rectum (ZEN36)"),
        ("MEND139", "Prostate (MEND139)"),
    ]
    for index, (name, label) in enumerate(panels):
        table = tables.load_results(
            paths.WITHIN_SLIDE_RESULTS, "finetuned", "log1p", [name]
        )
        num_significant, num_genes = figure_style.regime(
            axes[index],
            table,
            "log1p",
            label,
            background_size=4,
            significant_size=6,
            legend=False,
        )
        axes[index].text(
            0.03,
            0.95,
            f"{num_significant:,} of {num_genes:,} genes\n"
            f"({100 * num_significant / num_genes:.0f}%) better",
            transform=axes[index].transAxes,
            va="top",
            fontsize=7,
            color=figure_style.FOCAL,
        )
        if index:
            axes[index].set_ylabel("")
        figure_style.letter(axes[index], "abc"[index], dx=-0.2 if index == 0 else -0.08)
    handles = [
        lines.Line2D([], [], color="#888888", lw=0.9, label=r"$y=x$"),
        lines.Line2D([], [], color="black", lw=1.0, ls="--", label=r"$y=x^2$"),
    ]
    axes[2].legend(handles=handles, loc="lower right", fontsize=7)
    figure.savefig(output_dir / "fig_within_slide.png")
    pyplot.close(figure)


def zero_shot_breast_rectum(output_dir):
    """Figure 11: zero-shot regime plots, breast and rectum."""
    figure, axes = pyplot.subplots(
        2, 2, figsize=(7.2, 6.6), gridspec_kw={"hspace": 0.5, "wspace": 0.3}
    )
    for row, (name, tissue) in enumerate([("BRCA10X", "Breast"), ("ZEN36", "Rectum")]):
        for column, scale in enumerate(["log", "prop"]):
            table = tables.load_results(
                paths.DATASET_B_RESULTS, "zeroshot", SCALE[scale], [name]
            )
            title = f"{tissue} ({name})\n{_title(scale)}, {len(table):,} genes"
            figure_style.regime(axes[row, column], table, SCALE[scale], title)
            figure_style.letter(axes[row, column], "abcd"[2 * row + column])
    figure.savefig(output_dir / "fig_zeroshot_breast_rectal.png")
    pyplot.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tables", default=str(paths.OUTPUTS))
    parser.add_argument("--out", default=str(paths.OUTPUTS / "recomputed" / "figures"))
    arguments = parser.parse_args()
    table_dir = pathlib.Path(arguments.tables)
    output_dir = pathlib.Path(arguments.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    estimates = pd.read_csv(table_dir / "pi1_estimates.csv")
    single_slides = pd.read_csv(table_dir / "pi1_slides.csv")
    summary = pd.read_csv(table_dir / "reorg" / "summary.csv")
    per_slide = pd.read_csv(table_dir / "reorg" / "perslide_pi1.csv")
    prad = slides.prad()
    forest(estimates, single_slides, summary, output_dir)
    by_expression(summary, output_dir)
    by_precision(per_slide, output_dir)
    cross_patient_regime(prad, output_dir)
    per_slide_bars(prad, output_dir)
    zero_shot_dataset_a(prad, output_dir)
    count_splitting(output_dir)
    within_slide(output_dir)
    zero_shot_breast_rectum(output_dir)
    print("figures written to", output_dir)


if __name__ == "__main__":
    main()
