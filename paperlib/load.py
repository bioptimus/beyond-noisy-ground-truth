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

"""Counts and predictions of one slide, aligned on the same spots and genes."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
from scipy import sparse

import noisyground as ng
from paperlib import paths
from paperlib import readers


@dataclasses.dataclass
class Slide:
    """Counts of the spots kept by the M-Optimus run, all genes.

    Attributes:
      name: Slide name, e.g. "MEND139".
      counts: (spots x all genes) raw counts, CSC.
      symbols: Gene symbols.
      gene_ids: Ensembl IDs without version.
      totals: Spot totals over all genes.
      depth_ok: Spot filter, totals >= 0.1 x median total.
    """

    name: str
    counts: sparse.csc_matrix
    symbols: np.ndarray
    gene_ids: np.ndarray
    totals: np.ndarray
    depth_ok: np.ndarray


def _slide_dir(name: str):
    return paths.M_OPTIMUS_OUTPUTS / f"paper-spotcenter-{name}"


def load_slide(name: str) -> Slide:
    """Loads the counts of a slide, on the spots kept by the M-Optimus run."""
    counts, symbols, ensembl_ids, _ = readers.read_h5ad_counts(
        paths.HEST / "st" / f"{name}.h5ad"
    )
    keep = np.load(_slide_dir(name) / f"{name}_keep_mask.npy")
    counts = counts[keep].tocsc()
    if not str(ensembl_ids[0]).startswith("ENS"):  # Xenium: symbols only.
        symbol_to_ensembl = json.loads(paths.SYMBOL_TO_ENSEMBL.read_text())
        ensembl_ids = np.array([symbol_to_ensembl.get(str(g), "") for g in ensembl_ids])
    totals = ng.spot_totals(counts)
    gene_ids = np.array([readers.strip_version(g) for g in ensembl_ids])
    return Slide(name, counts, symbols, gene_ids, totals, ng.filter_spots(totals, 0.1))


def m_optimus_gene_ids(name: str) -> list[str]:
    """Returns the Ensembl IDs of the M-Optimus output genes, in output order."""
    names = readers.read_zarr3_array(
        _slide_dir(name) / f"{name}.zarr" / "output_gene_names"
    )
    return [readers.strip_version(str(gene)) for gene in names]


def select_genes(
    slide: Slide, gene_set: str = "all", min_mean: float = 0.5
) -> np.ndarray:
    """Returns the columns of the genes tested.

    Args:
      slide: The slide.
      gene_set: "all", or "panel" for the genes of the M-Optimus output panel only.
      min_mean: Minimum mean count on the depth-filtered spots.

    Returns:
      Column indices into ``slide.counts``.
    """
    mean_count = np.asarray(slide.counts[slide.depth_ok].mean(0)).ravel()
    tested = mean_count >= min_mean
    if gene_set == "panel":
        tested &= np.isin(slide.gene_ids, m_optimus_gene_ids(slide.name))
    return np.where(tested)[0]


def dense_counts(slide: Slide, columns) -> np.ndarray:
    """Returns the dense counts of the given genes on the depth-filtered spots."""
    return np.asarray(
        slide.counts[slide.depth_ok][:, columns].todense(), dtype=np.float64
    )


def zero_shot(slide: Slide, columns, rows=None) -> dict[str, np.ndarray]:
    """Returns the M-Optimus v1.5 output (expm1 scale) on both scales.

    log1p(output) on the log-count scale, and the output divided by its total over the
    model's output genes on the proportion scale.

    Args:
      slide: The slide.
      columns: Columns of the genes, into ``slide.counts``.
      rows: Optional selection of the depth-filtered spots.

    Returns:
      A dict from scale to (spots x genes) prediction.
    """
    outputs = readers.read_zarr3_array(
        _slide_dir(slide.name) / f"{slide.name}.zarr" / "outputs"
    )
    outputs = outputs[slide.depth_ok].astype(np.float64)
    if rows is not None:
        outputs = outputs[rows]
    position = {gene: i for i, gene in enumerate(m_optimus_gene_ids(slide.name))}
    genes = outputs[:, [position[g] for g in slide.gene_ids[columns]]]
    return {"proportion": genes / outputs.sum(1)[:, None], "log1p": np.log1p(genes)}


def ridge(
    slide: Slide, columns, kind: str = "hest", rows=None
) -> dict[str, np.ndarray]:
    """Returns the ridge predictions on M-Optimus embeddings, on both scales.

    Args:
      slide: The slide.
      columns: Columns of the genes, into ``slide.counts``.
      kind: "hest" (cross-patient) or "block" (within-slide spatial blocks).
      rows: Optional selection of the depth-filtered spots.

    Returns:
      A dict from scale to (spots x genes) prediction: the fit of O / N
      ("proportion") and of log(1 + O) ("log1p").
    """
    stored = np.load(
        paths.RIDGE_PREDICTIONS / f"{slide.name}_{kind}_all_v15.npz", allow_pickle=True
    )
    position = {gene: i for i, gene in enumerate(map(str, stored["gene_ids"]))}
    stored_columns = [position[g] for g in slide.gene_ids[columns]]
    predictions = {
        "proportion": stored["P_prop"][slide.depth_ok][:, stored_columns].astype(
            np.float64
        ),
        "log1p": stored["P_log"][slide.depth_ok][:, stored_columns].astype(np.float64),
    }
    if rows is not None:
        predictions = {scale: values[rows] for scale, values in predictions.items()}
    return predictions
