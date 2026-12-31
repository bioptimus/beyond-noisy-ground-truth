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

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

# Use LaTeX-friendly fonts
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 12,
        "mathtext.fontset": "cm",
    }
)

ROOT = Path(__file__).resolve().parents[1]
OUT = (
    ROOT / "outputs" / "recomputed" / "figures"
)  # Figure 1 of the paper (schematic, no data)
OUT.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(6.5, 6.0))

# x-axis grid
x = np.linspace(0, 1, 400)

# Color choices
color_diag = "#1f77b4"  # blue for "Perfect prediction" (y = x)
color_vert = "#2ca02c"  # green for "Perfect experiment" (x = 1)
color_curve = "#d62728"  # red for y = x^2 boundary

# Shade the two regions
# Region "Prediction > Experiment": between y = x^2 and y = x (i.e., x^2 < y < x)
ax.fill_between(x, x**2, x, color=color_curve, alpha=0.10, linewidth=0)
# Region "Experiment > Prediction": below y = x^2
ax.fill_between(x, 0, x**2, color="#888888", alpha=0.10, linewidth=0)

# Plot y = x (diagonal: perfect prediction)
ax.plot(x, x, color=color_diag, linewidth=2, label=r"$y = x$  (perfect prediction)")

# Plot y = x^2 (boundary curve)
ax.plot(
    x,
    x**2,
    color=color_curve,
    linewidth=2,
    label=r"$y = x^2$  (prediction = experiment)",
)

# Plot x = 1 (vertical: perfect experiment)
ax.plot(
    [1, 1],
    [0, 1],
    color=color_vert,
    linewidth=2,
    label=r"$x = 1$  (perfect experiment)",
)

# --- Arrows and labels ---

# "Perfect prediction" arrow along y = x (pointing up-right toward (1,1))
arrow_diag = FancyArrowPatch(
    (0.55, 0.55),
    (0.78, 0.78),
    arrowstyle="->",
    mutation_scale=18,
    color=color_diag,
    linewidth=1.8,
)
ax.add_patch(arrow_diag)
ax.text(
    0.50,
    0.55,
    "Perfect prediction",
    color=color_diag,
    rotation=45,
    rotation_mode="anchor",
    ha="center",
    va="center",
    fontsize=15,
    fontweight="bold",
)

# "Perfect experiment" arrow along x = 1 (pointing up)
arrow_vert = FancyArrowPatch(
    (1.0, 0.30),
    (1.0, 0.65),
    arrowstyle="->",
    mutation_scale=18,
    color=color_vert,
    linewidth=1.8,
)
ax.add_patch(arrow_vert)
ax.text(
    0.965,
    0.48,
    "Perfect experiment",
    color=color_vert,
    rotation=90,
    rotation_mode="anchor",
    ha="center",
    va="center",
    fontsize=15,
    fontweight="bold",
)

# Region label: "Prediction > Experiment" (between y = x and y = x^2)
ax.text(
    0.5,
    0.38,
    r"Prediction $>$ Experiment",
    ha="center",
    va="center",
    fontsize=15,
    color=color_curve,
    style="italic",
    rotation=45,
)

# Region label: "Experiment > Prediction" (below y = x^2)
ax.text(
    0.65,
    0.25,
    r"Experiment $>$ Prediction",
    ha="center",
    va="center",
    fontsize=15,
    color="#444444",
    style="italic",
    rotation=45,
)

# Axes
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.02)
ax.set_aspect("equal")

ax.set_xlabel(
    r"$\mathrm{corr}(O, T) = \sqrt{\sigma_T^2 \,/\, (\sigma_T^2 + \mathbb{E}[\sigma^2_{O\mid T}])}$",
    fontsize=15,
)
ax.set_ylabel(r"$\mathrm{corr}(P, O)$", fontsize=15)

# Light grid, ticks at 0, 0.25, 0.5, 0.75, 1
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.6)

# Tidy spines
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)

plt.tight_layout()
plt.savefig(OUT / "regime_plot.pdf", bbox_inches="tight")
plt.savefig(OUT / "regime_plot.png", dpi=600, bbox_inches="tight")
print("Saved PDF and PNG.")
