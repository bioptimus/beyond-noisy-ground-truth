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

"""Reads the per-gene result tables (one CSV per slide, scale, predictor) together."""

from __future__ import annotations

import json
import pathlib

import pandas as pd

from paperlib import paths
from paperlib import slides

_SLIDE_ORDER = json.loads(
    (paths.REPOSITORY / "config" / "slide_order.json").read_text()
)


def load_results(
    folder: pathlib.Path,
    predictor: str,
    scale: str,
    slide_names=None,
    min_precision: float | None = None,
) -> pd.DataFrame:
    """Returns the long table of (slide, gene) pairs, with generic column names.

    Slides are read in the order recorded in config/slide_order.json when there is one:
    the order in which the paper's scripts read them, which the slide resampling of the
    pi1 intervals follows.

    Args:
      folder: Folder of the per-gene results.
      predictor: "finetuned" (ridge) or "zeroshot".
      scale: "proportion" or "log1p".
      slide_names: Optional subset of slides.
      min_precision: Keep pairs with rho_OT >= it (the paper uses 0.15 on the
        proportion scale).

    Returns:
      A DataFrame with the stored columns, a ``slide`` column, rho_PO, rho_OT, D_lower
      and D_upper in place of the stored names, and reject, below_diagonal and
      significant.
    """
    metric = slides.METRIC[scale]
    order = _SLIDE_ORDER.get(f"{pathlib.Path(folder).name}/{metric}/{predictor}")
    if order is None:
        pattern = f"per_gene_results_*_{metric}_{predictor}.csv"
        order = sorted(p.name.split("_")[3] for p in pathlib.Path(folder).glob(pattern))
    if slide_names is not None:
        order = [slide for slide in order if slide in set(slide_names)]
    tables = [
        pd.read_csv(
            pathlib.Path(folder) / f"per_gene_results_{slide}_{metric}_{predictor}.csv"
        ).assign(slide=slide)
        for slide in order
    ]
    table = pd.concat(tables, ignore_index=True).rename(
        columns={
            f"rho_PO_{metric}": "rho_PO",
            slides.PRECISION_COLUMN[scale]: "rho_OT",
            "D_lo": "D_lower",
            "D_hi": "D_upper",
        }
    )
    if min_precision is not None:
        table = table[table.rho_OT >= min_precision].reset_index(drop=True)
    table["below_diagonal"] = table.rho_PO <= table.rho_OT
    table["reject"] = table.reject_fdr_5pct.astype(bool)
    table["significant"] = table.reject & table.below_diagonal
    return table
