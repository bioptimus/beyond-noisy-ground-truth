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

"""Standalone re-analysis: regenerate per_gene_results_{sid}_pearson_log1p.csv
using the scale-consistent §5.2 log1p plug-in (no scanpy, no bioptimus_sdk
dependency — reads h5ad via h5py and prediction zarr directly).

Usage:
    python rerun_pearson_log1p.py --min-count 0.5
    python rerun_pearson_log1p.py --min-count 0.5 --samples TENX158
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import os
import pandas as pd
import yaml
import zstandard as zstd
from itertools import product
from scipy.sparse import csr_matrix
from statsmodels.stats.multitest import multipletests

PROJECT = Path(
    os.environ.get("NG_ROOT", Path(__file__).resolve().parents[1])
)  # repository root (data/, outputs/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis  # the patched analysis.py with hat_corr_Yg_log1p


# This sidecar has no outbound network to mygene.info — force the cached
# lookup only. If a symbol isn't in the JSON cache, it's skipped (the gene
# simply won't get a prediction match). JP's earlier runs already populated
# the cache for every panel we touched; this is only a safety net.
def _cached_symbol_to_ensembl(symbols, cache_dir=None):
    cache_path = (cache_dir / "mygene_symbol_to_ensembl.json") if cache_dir else None
    cache = {}
    if cache_path and cache_path.exists():
        cache = json.loads(cache_path.read_text())
    missing = [s for s in symbols if s not in cache]
    if missing:
        print(
            f"    (symbol cache miss for {len(missing)} / {len(symbols)} symbols — "
            f"skipping those; sidecar is offline to mygene.info)"
        )
    return {s: cache[s] for s in symbols if s in cache}


analysis.symbol_to_ensembl = _cached_symbol_to_ensembl

HEST_DIR = PROJECT / "data" / "hest"
MOPT_DIR = PROJECT / "outputs" / "m_optimus_spotcenter"
RESULTS = PROJECT / "outputs" / "results_spotcenter_v2"
RESULTS.mkdir(parents=True, exist_ok=True)

N_BOOT = int(os.environ.get("N_BOOT", 500))
T_START = time.time()
BUDGET_S = int(os.environ.get("BUDGET_S", 140))
MIN_DEPTH_FRAC = 0.0
TAG = ""
PRED_SOURCE = "moptimus"

# -------------------- zarr v3 reader (minimal, zstandard-only) -------------


def read_zarr3_array(array_dir: Path) -> np.ndarray:
    """Read a single zarr-v3 array directory (bytes + optional zstd codec)."""
    meta = json.load(open(array_dir / "zarr.json"))
    shape = tuple(meta["shape"])
    chunk_shape = tuple(meta["chunk_grid"]["configuration"]["chunk_shape"])
    sep = meta["chunk_key_encoding"]["configuration"]["separator"]
    dt = meta["data_type"]
    dec = (
        zstd.ZstdDecompressor()
        if any(c["name"] == "zstd" for c in meta["codecs"])
        else None
    )
    if isinstance(dt, str):
        np_dtype = np.dtype(dt)
    elif dt["name"] == "fixed_length_utf32":
        np_dtype = np.dtype(("U", dt["configuration"]["length_bytes"] // 4))
    else:
        raise ValueError(f"dtype not handled: {dt}")
    out = np.empty(shape, dtype=np_dtype)
    ndim = len(shape)
    n_chunks = [
        ((shape[i] + chunk_shape[i] - 1) // chunk_shape[i]) for i in range(ndim)
    ]
    for coords in product(*[range(c) for c in n_chunks]):
        starts = [coords[i] * chunk_shape[i] for i in range(ndim)]
        stops = [min(starts[i] + chunk_shape[i], shape[i]) for i in range(ndim)]
        chunk_path = array_dir / sep.join(["c"] + [str(c) for c in coords])
        with open(chunk_path, "rb") as f:
            raw = f.read()
        if dec is not None:
            raw = dec.decompress(raw)
        chunk = np.frombuffer(raw, dtype=np_dtype).reshape(chunk_shape)
        trim = tuple(slice(0, stops[i] - starts[i]) for i in range(ndim))
        dest = tuple(slice(starts[i], stops[i]) for i in range(ndim))
        out[dest] = chunk[trim]
    return out


# -------------------- h5ad helpers (minimal, h5py-only) --------------------


def read_h5ad_counts(h5ad_path: Path):
    """Return (X_sparse, var_symbols, var_ensembl, obsm_spatial)."""
    with h5py.File(h5ad_path, "r") as f:
        # X: CSR usually under X/data|X/indices|X/indptr
        if "X/data" in f:
            data = f["X/data"][:]
            indices = f["X/indices"][:]
            indptr = f["X/indptr"][:]
            shape = tuple(f["X"].attrs["shape"])
            X = csr_matrix((data, indices, indptr), shape=shape)
        else:
            X = csr_matrix(f["X"][:])
        var_grp = f["var"]
        # var index — gene symbols or Ensembl IDs
        if "_index" in var_grp.attrs:
            idx_col = var_grp.attrs["_index"]
            if isinstance(idx_col, bytes):
                idx_col = idx_col.decode()
        else:
            idx_col = "index"
        var_index_raw = var_grp[idx_col][:]
        var_index = np.array(
            [
                b.decode() if isinstance(b, (bytes, np.bytes_)) else b
                for b in var_index_raw
            ]
        )
        # Ensembl IDs
        if "gene_ids" in var_grp:
            var_ensembl_raw = var_grp["gene_ids"][:]
            var_ensembl = np.array(
                [
                    b.decode() if isinstance(b, (bytes, np.bytes_)) else b
                    for b in var_ensembl_raw
                ]
            )
        else:
            var_ensembl = var_index.copy()  # Xenium: symbols only
        # spatial coords
        spatial = f["obsm/spatial"][:]
    return X, var_index, var_ensembl, spatial


# -------------------- main analysis per slide ------------------------------


def analyse_slide(
    sample_id: str,
    tissue: str,
    technology: str,
    min_count: float,
    metric: str,
    rng: np.random.Generator,
):
    h5ad_path = HEST_DIR / "st" / f"{sample_id}.h5ad"
    pred_dir = MOPT_DIR / f"paper-spotcenter-{sample_id}"
    pred_zarr_path = pred_dir / f"{sample_id}.zarr"
    keep_mask_path = pred_dir / f"{sample_id}_keep_mask.npy"

    X, var_symbols, var_ensembl, _ = read_h5ad_counts(h5ad_path)
    print(f"  [{sample_id}] h5ad: {X.shape[0]:,} spots x {X.shape[1]:,} genes")

    keep_mask = np.load(keep_mask_path)
    print(f"  [{sample_id}] keep_mask: {keep_mask.sum():,} / {len(keep_mask):,} spots")
    X_kept = X[keep_mask, :]
    n_spots = X_kept.shape[0]

    # Prediction (zarr v3 — read with minimal reader)
    if PRED_SOURCE == "moptimus":
        P_all = read_zarr3_array(pred_zarr_path / "outputs")  # (n_spots, n_pred_genes)
        pred_genes_raw = read_zarr3_array(pred_zarr_path / "output_gene_names")
        pred_genes = np.array([analysis._strip_version(str(g)) for g in pred_genes_raw])
    else:
        # within-slide cross-validated ridge on M-Optimus embeddings (cv_ridge_predict.py)
        z = np.load(
            PROJECT
            / "outputs"
            / "cv_ridge"
            / f"{sample_id}_{PRED_SOURCE.split('_', 1)[1]}.npz",
            allow_pickle=True,
        )
        P_all = z["P_log"] if metric == "pearson_log1p" else z["P_prop"]
        pred_genes = np.array([str(g) for g in z["gene_ids"]])
        print(
            f"  [{sample_id}] prediction source: {PRED_SOURCE} ({P_all.shape[1]:,} genes)"
        )

    # Spot depth filter: drop empty / near-empty (off-tissue) spots, whose
    # proportions are pure noise and break the spotnorm plug-in.
    if MIN_DEPTH_FRAC > 0:
        N_all = np.asarray(X_kept.sum(axis=1)).ravel()
        thr = MIN_DEPTH_FRAC * np.median(N_all)
        dmask = N_all >= thr
        print(
            f"  [{sample_id}] depth filter: keep {dmask.sum():,} / {len(dmask):,} spots "
            f"(N >= {thr:.0f} = {MIN_DEPTH_FRAC:g} x median)"
        )
        X_kept = X_kept[dmask, :]
        P_all = P_all[dmask, :]
        n_spots = X_kept.shape[0]
    assert np.isfinite(P_all).all(), "non-finite predictions after spot filtering"
    assert (
        P_all.shape[0] == n_spots
    ), f"{sample_id}: prediction {P_all.shape[0]} spots != adata-kept {n_spots}"

    # Decide symbol -> Ensembl mapping for Xenium; Visium ensembl already set
    needs_mapping = technology.startswith("Xenium")
    if needs_mapping:
        sym_map = analysis.symbol_to_ensembl(
            var_symbols.tolist(), cache_dir=PROJECT / "outputs"
        )
        var_ensembl = np.array([sym_map.get(s, "") for s in var_symbols])

    # Intersect with prediction panel
    ensembl_stripped = np.array([analysis._strip_version(e) for e in var_ensembl])
    pred_index = {g: i for i, g in enumerate(pred_genes)}
    hits = np.array([g in pred_index for g in ensembl_stripped])
    print(
        f"  [{sample_id}] gene map: {hits.sum():,} / {len(hits):,} map to a prediction channel"
    )

    # Mean-count filter on observed counts
    mean_count = np.asarray(X_kept.mean(axis=0)).ravel()
    pass_count = mean_count >= min_count
    keep_g = hits & pass_count
    print(
        f"  [{sample_id}] gene filter: {keep_g.sum():,} genes with mean count >= {min_count}"
    )

    gene_idx = np.where(keep_g)[0]
    pred_idx = np.array([pred_index[ensembl_stripped[g]] for g in gene_idx])

    G = len(gene_idx)
    rho_PO = np.empty(G)
    rho_Yg = np.empty(G)
    D_hat = np.empty(G)
    D_lo = np.empty(G)
    D_hi = np.empty(G)
    p_val = np.empty(G)
    N_arr = np.asarray(X_kept.sum(axis=1)).ravel().astype(np.float64)
    t0 = time.time()
    part = RESULTS / f"partial_{sample_id}_{metric}_min{min_count:g}{TAG}.npz"
    done = 0
    if part.exists():
        z = np.load(part)
        if int(z["G"]) == G:
            done = int(z["done"])
            for arr, key in [
                (rho_PO, "rho_PO"),
                (rho_Yg, "rho_Yg"),
                (D_hat, "D_hat"),
                (D_lo, "D_lo"),
                (D_hi, "D_hi"),
                (p_val, "p_val"),
            ]:
                arr[:done] = z[key][:done]
            print(f"    [{sample_id}] resuming at gene {done}/{G}")

    def _save(n):
        np.savez(
            part,
            G=G,
            done=n,
            rho_PO=rho_PO,
            rho_Yg=rho_Yg,
            D_hat=D_hat,
            D_lo=D_lo,
            D_hi=D_hi,
            p_val=p_val,
        )

    for i, (g, pg) in enumerate(zip(gene_idx, pred_idx)):
        if i < done:
            continue
        if time.time() - T_START > BUDGET_S:
            _save(i)
            print(f"    [{sample_id}] budget reached at gene {i}/{G}; rerun to resume")
            sys.exit(3)
        O_c = np.asarray(X_kept[:, g].toarray()).ravel().astype(np.float64)
        P_g = P_all[:, pg].astype(np.float64)
        if metric == "pearson_log1p":
            rp, ry, D = analysis.per_gene_estimates_pearson_log1p(O_c, P_g)
            D_star = analysis.bootstrap_D_pearson_log1p(
                O_c, P_g, n_boot=N_BOOT, rng=rng
            )
        elif metric == "pearson_tilde":
            rp, ry, D = analysis.per_gene_estimates_pearson_tilde(O_c, P_g, N_arr)
            D_star = analysis.bootstrap_D_pearson_tilde(
                O_c, P_g, N_arr, n_boot=N_BOOT, rng=rng
            )
        else:
            raise ValueError(f"unknown metric: {metric}")
        rho_PO[i] = rp
        rho_Yg[i] = ry
        D_hat[i] = D
        D_lo[i], D_hi[i] = np.quantile(D_star, [0.025, 0.975])
        p_val[i] = float(np.mean(D_star <= 0))
        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (G - i - 1) / rate
            print(
                f"    [{sample_id}] {i+1:5d}/{G:5d} genes ({rate:.0f}/s, ETA {eta:.0f}s)"
            )

    if part.exists():
        part.rename(part.with_name(part.name + ".used"))
    reject, q_bh, _, _ = multipletests(p_val, alpha=0.05, method="fdr_bh")

    # Gene IDs & symbols for output
    out_ensembl = ensembl_stripped[gene_idx]
    out_symbols = var_symbols[gene_idx]

    rho_PO_col = f"rho_PO_{metric}"
    rho_OT_col = {
        "pearson_log1p": "rho_OT_log1p_exact",
        "pearson_tilde": "rho_OT_spotnorm",
    }[metric]
    df = pd.DataFrame(
        {
            "gene_id": out_ensembl,
            "gene_symbol": out_symbols,
            rho_PO_col: rho_PO,
            rho_OT_col: rho_Yg,
            "D_hat": D_hat,
            "D_lo": D_lo,
            "D_hi": D_hi,
            "p_one_sided": p_val,
            "q_value": q_bh,
            "reject_fdr_5pct": reject,
        }
    )
    mc_suffix = "" if min_count == 0.5 else f"_min{min_count:g}"
    out_csv = RESULTS / f"per_gene_results_{sample_id}{mc_suffix}_{metric}{TAG}.csv"
    df.to_csv(out_csv, index=False)
    print(
        f"  [{sample_id}] wrote {out_csv.name}  ({len(df)} rows, {int(reject.sum())} reject)"
    )

    summary = {
        "sample_id": sample_id,
        "tissue": tissue,
        "technology": technology,
        "n_spots": int(n_spots),
        "n_genes_tested": int(len(df)),
        "n_reject_FDR5": int(reject.sum()),
        "pct_reject_FDR5": float(100 * reject.mean()),
        "median_rho_OT": float(df[rho_OT_col].median()),
        "median_rho_PO": float(df[rho_PO_col].median()),
        "median_D": float(df["D_hat"].median()),
        "D_p10": float(df["D_hat"].quantile(0.10)),
        "D_p90": float(df["D_hat"].quantile(0.90)),
        # Theorem 1 sanity: fraction of genes where y > x (should be ~0)
        "frac_y_gt_x": float((df[rho_PO_col] > df[rho_OT_col]).mean()),
    }
    summary_json = RESULTS / f"summary_{sample_id}{mc_suffix}_{metric}{TAG}.json"
    summary_json.write_text(json.dumps(summary, indent=2))
    return summary


# -------------------- main --------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PROJECT / "config" / "slides.yaml"))
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--min-count", type=float, default=0.5)
    ap.add_argument(
        "--metric", choices=["pearson_log1p", "pearson_tilde"], default="pearson_tilde"
    )
    ap.add_argument("--seed", type=int, default=20261105)
    ap.add_argument("--min-depth-frac", type=float, default=0.1)
    ap.add_argument(
        "--pred-source",
        choices=["moptimus", "cv_block", "cv_random"],
        default="moptimus",
    )
    args = ap.parse_args()
    global MIN_DEPTH_FRAC, TAG, PRED_SOURCE
    MIN_DEPTH_FRAC = args.min_depth_frac
    TAG = f"_depth{MIN_DEPTH_FRAC:g}" if MIN_DEPTH_FRAC > 0 else ""
    PRED_SOURCE = args.pred_source
    if PRED_SOURCE != "moptimus":
        TAG += f"_{PRED_SOURCE}"

    cfg = yaml.safe_load(open(args.config))
    samples = cfg["samples"]
    if args.samples:
        wanted = set(args.samples)
        samples = [s for s in samples if s["id"] in wanted]

    rng = np.random.default_rng(args.seed)
    summaries = []
    for s in samples:
        _mc = "" if args.min_count == 0.5 else f"_min{args.min_count:g}"
        _sj = RESULTS / f"summary_{s['id']}{_mc}_{args.metric}{TAG}.json"
        if _sj.exists():
            summaries.append(json.loads(_sj.read_text()))
            continue
        print(f"\n=== {s['id']} ({s['tissue']}, {s['technology']}) ===")
        try:
            summ = analyse_slide(
                s["id"], s["tissue"], s["technology"], args.min_count, args.metric, rng
            )
            summaries.append(summ)
        except Exception as e:
            print(f"  ERROR on {s['id']}: {e}")
            import traceback

            traceback.print_exc()

    if summaries:
        print("\n============ Summary ============")
        df = pd.DataFrame(summaries)
        print(df.to_string(index=False))
        mc_suffix = "" if args.min_count == 0.5 else f"_min{args.min_count:g}"
        df.to_csv(
            RESULTS / f"ALL_summary{mc_suffix}_{args.metric}{TAG}.csv", index=False
        )


if __name__ == "__main__":
    main()
