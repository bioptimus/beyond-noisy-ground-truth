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

"""Minimal readers for h5ad (h5py) and zarr v3 (zstandard) files."""

from __future__ import annotations

import itertools
import json
import pathlib

import h5py
import numpy as np
import zstandard
from scipy import sparse


def strip_version(gene_id: str) -> str:
    """Removes the version suffix of an Ensembl ID ("ENSG0001.5" -> "ENSG0001")."""
    return gene_id.split(".")[0] if "." in gene_id else gene_id


def read_zarr3_array(array_dir: pathlib.Path) -> np.ndarray:
    """Reads one zarr v3 array directory (raw bytes, optionally zstd-compressed).

    Args:
      array_dir: The array's directory (holding zarr.json and the chunks).

    Returns:
      The array.

    Raises:
      ValueError: If the data type is not handled.
    """
    metadata = json.loads((array_dir / "zarr.json").read_text())
    shape = tuple(metadata["shape"])
    chunk_shape = tuple(metadata["chunk_grid"]["configuration"]["chunk_shape"])
    separator = metadata["chunk_key_encoding"]["configuration"]["separator"]
    data_type = metadata["data_type"]
    codecs = [codec["name"] for codec in metadata["codecs"]]
    decompressor = zstandard.ZstdDecompressor() if "zstd" in codecs else None
    if isinstance(data_type, str):
        dtype = np.dtype(data_type)
    elif data_type["name"] == "fixed_length_utf32":
        dtype = np.dtype(("U", data_type["configuration"]["length_bytes"] // 4))
    else:
        raise ValueError(f"data type not handled: {data_type}")
    array = np.empty(shape, dtype=dtype)
    dimensions = range(len(shape))
    num_chunks = [(shape[i] + chunk_shape[i] - 1) // chunk_shape[i] for i in dimensions]
    for chunk_index in itertools.product(*[range(n) for n in num_chunks]):
        starts = [chunk_index[i] * chunk_shape[i] for i in dimensions]
        stops = [min(starts[i] + chunk_shape[i], shape[i]) for i in dimensions]
        name = separator.join(["c"] + [str(i) for i in chunk_index])
        raw = (array_dir / name).read_bytes()
        if decompressor is not None:
            raw = decompressor.decompress(raw)
        chunk = np.frombuffer(raw, dtype=dtype).reshape(chunk_shape)
        destination = tuple(slice(starts[i], stops[i]) for i in dimensions)
        array[destination] = chunk[
            tuple(slice(0, stops[i] - starts[i]) for i in dimensions)
        ]
    return array


def _decode(values: np.ndarray) -> np.ndarray:
    return np.array(
        [v.decode() if isinstance(v, (bytes, np.bytes_)) else v for v in values]
    )


def read_h5ad_counts(h5ad_path: pathlib.Path):
    """Reads counts, gene names and spot coordinates from an h5ad file.

    Args:
      h5ad_path: Path of the h5ad file.

    Returns:
      A tuple (counts, symbols, ensembl_ids, coordinates): the counts as a CSR matrix,
      the gene symbols, the Ensembl IDs (symbols again for Xenium, which has no IDs) and
      obsm["spatial"].
    """
    with h5py.File(h5ad_path, "r") as h5ad:
        if "X/data" in h5ad:
            counts = sparse.csr_matrix(
                (h5ad["X/data"][:], h5ad["X/indices"][:], h5ad["X/indptr"][:]),
                shape=tuple(h5ad["X"].attrs["shape"]),
            )
        else:
            counts = sparse.csr_matrix(h5ad["X"][:])
        genes = h5ad["var"]
        index_name = genes.attrs.get("_index", "index")
        if isinstance(index_name, bytes):
            index_name = index_name.decode()
        symbols = _decode(genes[index_name][:])
        ensembl_ids = (
            _decode(genes["gene_ids"][:]) if "gene_ids" in genes else symbols.copy()
        )
        coordinates = h5ad["obsm/spatial"][:]
    return counts, symbols, ensembl_ids, coordinates
