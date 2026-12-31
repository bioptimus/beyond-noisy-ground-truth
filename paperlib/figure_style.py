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

"""Shared style of the paper's figures."""

from matplotlib import pyplot

import noisyground as ng

pyplot.switch_backend("Agg")
pyplot.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "axes.titlelocation": "left",
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
    }
)
GREY = "#c4c4c4"
FOCAL = "#0f7b6c"
BLUE = "#2a6fbb"
ORANGE = "#e08a1e"
ZERO_SHOT = "#2a6fbb"
TITLE = {"log1p": "Log-count scale", "proportion": "Proportion scale"}


def letter(ax, text: str, dx: float = -0.13, dy: float = 1.04) -> None:
    """Writes a bold panel letter at the top left of the axes."""
    ax.text(
        dx,
        dy,
        text,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def regime(
    ax,
    table,
    scale: str,
    title: str,
    background_size=3,
    significant_size=5,
    legend=True,
) -> tuple[int, int]:
    """Draws the paper's regime plot (noisyground.regime_plot with fixed axes).

    Returns:
      The numbers of significant pairs and of pairs.
    """
    ng.regime_plot(
        table,
        ax=ax,
        scale=scale,
        title=title,
        legend=legend,
        background_size=background_size,
        significant_size=significant_size,
        ylim=(-0.3, 1.02),
    )
    return int(table.significant.sum()), len(table)
