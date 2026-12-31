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

"""Spot-centered pipeline.

For each slide in slides.yaml:
  1. Load HEST h5ad -> spot centers in H&E full-res pixel coords.
  2. Build an EndpointModel via Backbone(backend="aws", endpoint_name=...).
  3. SlideInference(wsi_path, model=..., coordinates=spot_centers,
                     mask_provider=None, precomputed_mask=None)
     then .predict() -> one prediction per spot, no tiling, no mask, no match.
  4. Pair directly: each row of pred.outputs maps 1:1 to adata rows.
  5. Spotnorm + Spearman bootstrap exactly as before (analysis.py helpers).

Outputs land in a separate folder to preserve the grid-tile baseline:
  outputs/results_spotcenter_v2/per_gene_results_{sid}[_min{mc}].csv
  outputs/m_optimus_spotcenter/paper-{sid}/...

The script is idempotent: samples whose per_gene CSV already exists for this
min-count are skipped unless passed via --redo.

Prerequisite: the 3 Xenium 5K TIFFs (TENX157, TENX143, TENX158) must first be
re-saved with correct MPP metadata via `fix_xenium5k_mpp.py`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from tqdm.auto import tqdm

PROJECT_DIR = Path(
    os.environ.get("NG_ROOT", Path(__file__).resolve().parents[1])
)  # repository root (data/, outputs/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis

DATA_DIR = PROJECT_DIR / "data"
HEST_DIR = DATA_DIR / "hest"
FIXED_WSIS = DATA_DIR / "hest" / "wsis_fixed"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
# MOPT_TAG (e.g. "_v15") sends every output to separate folders, leaving earlier runs untouched
MOPT_TAG = os.environ.get("MOPT_TAG", "_v15")
RESULTS_DIR = OUTPUTS_DIR / f"results_spotcenter_v2{MOPT_TAG}"
MOPT_DIR = OUTPUTS_DIR / f"m_optimus_spotcenter{MOPT_TAG}"
for d in (RESULTS_DIR, MOPT_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 20260601
N_BOOT = 1000
DEFAULT_MIN_COUNT = 0.5


# ---------------------------------------------------------------------------
# SageMaker endpoint discovery
# ---------------------------------------------------------------------------


def find_endpoint(region: str) -> str:
    import boto3

    client = boto3.client("sagemaker", region_name=region)
    eps = client.list_endpoints(StatusEquals="InService")["Endpoints"]
    cands = [
        e["EndpointName"]
        for e in eps
        if e["EndpointName"].startswith("m-optimus-paper-")
    ]
    if len(cands) == 1:
        return cands[0]
    if not cands:
        raise RuntimeError(f"No InService 'm-optimus-paper-*' endpoint in {region}.")
    raise RuntimeError(f"Multiple candidates ({cands}); pass --endpoint explicitly.")


# ---------------------------------------------------------------------------
# WSI path resolution
# ---------------------------------------------------------------------------


def resolve_wsi_path(sample_id: str) -> Path:
    """Prefer a mpp-fixed TIFF if present, else fall back to HEST's wsis/."""
    fixed = FIXED_WSIS / f"{sample_id}.tiff"
    if fixed.exists():
        return fixed
    wsis = HEST_DIR / "wsis"
    cands = sorted(wsis.glob(f"{sample_id}.*"))
    if not cands:
        raise FileNotFoundError(f"No WSI for {sample_id} in {wsis}")
    return cands[0]


def spot_xy_for_wsi(sample_id: str, adata, wsi_path: Path) -> np.ndarray:
    """Spot centres in the pixel frame of the WSI actually used. A slide that
    was resampled by fix_upsample_mpp.py carries a coord_scale factor."""
    xy = np.asarray(adata.obsm["spatial"], dtype=float)
    meta = FIXED_WSIS / f"{sample_id}_coord_scale.json"
    if Path(wsi_path).parent == FIXED_WSIS and meta.exists():
        f = json.loads(meta.read_text())["coord_scale"]
        print(
            f"  [{sample_id}] spot coordinates scaled x{f:.4f} for the resampled slide"
        )
        xy = xy * f
    return xy


# ---------------------------------------------------------------------------
# Spot-centered prediction for one slide
# ---------------------------------------------------------------------------


def predict_spot_centered(
    sample_id: str,
    wsi_path: Path,
    model,
    spot_xy_fullres: np.ndarray,
    out_dir: Path,
    mode: str = "prediction",
) -> tuple[dict, np.ndarray]:
    """Run SlideInference at exact spot centers. Returns (pred_dict, keep_mask).

    spot_xy_fullres: (n_spots, 2) in full-res H&E pixels.
    keep_mask: (n_spots,) boolean mask of spots that fit inside the slide
        bounds at M-Optimus' operating mpp (used to filter adata downstream).
    """
    from bioptimus import utils as bio_utils
    from bioptimus.inference.inference import SlideInference
    from bioptimus.io.wsi.factory import WSI

    # The SDK wants coordinates at the tile-spec resolution as top-left corners.
    # Tile spec: 224 x 224 at 0.5 um/px.
    reader = WSI(str(wsi_path))
    try:
        native_mpp = float(reader.mpp)
    except TypeError:
        native_mpp = float(getattr(reader.mpp, "v", reader.mpp))
    mopt_mpp = 0.5
    scale = native_mpp / mopt_mpp
    TILE = 224
    HALF = TILE // 2
    w_mopt = int(reader.props.DIMENSIONS.width * scale)
    h_mopt = int(reader.props.DIMENSIONS.height * scale)
    print(
        f"  [{sample_id}] native_mpp={native_mpp:.4f}  mopt_mpp={mopt_mpp}  "
        f"scale={scale:.4f}  slide_mopt={w_mopt}x{h_mopt}"
    )

    centers_mopt = spot_xy_fullres * scale
    tl = centers_mopt - HALF
    keep = (
        (tl[:, 0] >= 0)
        & (tl[:, 1] >= 0)
        & (tl[:, 0] + TILE <= w_mopt)
        & (tl[:, 1] + TILE <= h_mopt)
    )
    n_dropped = int((~keep).sum())
    if n_dropped:
        print(f"  [{sample_id}] dropping {n_dropped} spot(s) with tiles out of bounds")
    tl_kept = tl[keep]
    coords = [(int(round(x)), int(round(y))) for x, y in tl_kept]
    out_dir.mkdir(parents=True, exist_ok=True)

    sinf = SlideInference(
        wsi_path=str(wsi_path),
        model=model,
        coordinates=coords,
        mask_provider=None,
        precomputed_mask=None,
        mask_threshold=0.0,
    )
    print(f"  [{sample_id}] running SlideInference on {len(coords):,} spot patches...")
    out_zarr = sinf.predict(
        output_path=out_dir,
        max_concurrency=256,
        mode=mode,
        show_progress=True,
    )
    print(f"  [{sample_id}] {mode} written to {out_zarr}")
    if mode != "prediction":
        return {}, keep
    return bio_utils.load_zarr_output(out_zarr), keep


# ---------------------------------------------------------------------------
# Per-slide analysis (no alignment step -- predictions are already per-spot)
# ---------------------------------------------------------------------------


def analyse_sample(
    sample_cfg: dict, pred: dict, adata, min_count: float, metric: str = "spearman_norm"
) -> tuple[pd.DataFrame, dict]:
    sample_id = sample_cfg["id"]
    tissue = sample_cfg["tissue"]
    technology = sample_cfg["technology"]

    # pred["outputs"] is (n_spots, n_pred_genes) -- one row per spot, in the
    # same order as the coordinates list we supplied.
    matched_pred = np.asarray(pred["outputs"])
    assert matched_pred.shape[0] == adata.n_obs, (
        f"prediction row count {matched_pred.shape[0]} "
        f"!= adata.n_obs {adata.n_obs} for {sample_id}"
    )
    tile_gene_names = list(pred["gene_names"])

    # Gene intersection (same as grid-tile pipeline).
    pred_arr = np.array([analysis._strip_version(g) for g in tile_gene_names])
    pred_map = {g: i for i, g in enumerate(pred_arr)}

    ensg_from_adata, symbols = analysis.extract_gene_ensembl_ids(adata)
    needs_lookup = [s for s, e in zip(symbols, ensg_from_adata) if e is None]
    sym_map = (
        analysis.symbol_to_ensembl(needs_lookup, cache_dir=OUTPUTS_DIR)
        if needs_lookup
        else {}
    )

    common_ensg, common_symbols, xen_idx, pred_idx_list = [], [], [], []
    for i, (sym, ensg) in enumerate(zip(symbols, ensg_from_adata)):
        if ensg is None:
            ensg = sym_map.get(sym)
            if ensg is None:
                continue
            ensg = analysis._strip_version(ensg)
        if ensg in pred_map:
            common_ensg.append(ensg)
            common_symbols.append(sym)
            xen_idx.append(i)
            pred_idx_list.append(pred_map[ensg])

    xen_idx = np.array(xen_idx, dtype=np.int64)
    pred_idx_arr = np.array(pred_idx_list, dtype=np.int64)
    common_symbols_arr = np.array(common_symbols)
    common_ensg_arr = np.array(common_ensg)
    print(f"  [{sample_id}] genes shared: {len(xen_idx):,}")

    _X = adata.X[:, xen_idx]
    if hasattr(_X, "toarray"):
        O_counts = np.asarray(_X.toarray(), dtype=np.float64)
    else:
        O_counts = np.asarray(_X, dtype=np.float64)
    P_log = matched_pred[:, pred_idx_arr]
    N_kept = np.asarray(adata.X.sum(axis=1)).ravel()
    O_tilde = O_counts / np.maximum(N_kept[:, None], 1)

    mean_counts = O_counts.mean(axis=0)
    var_counts = O_counts.var(axis=0)
    keep_gene = (mean_counts >= min_count) & (var_counts > 0)
    print(
        f"  [{sample_id}] genes >= {min_count} UMI/spot: "
        f"{int(keep_gene.sum()):,}/{len(keep_gene):,}"
    )

    keep_gene_idx = np.where(keep_gene)[0]
    G = len(keep_gene_idx)
    if G == 0:
        raise RuntimeError(f"No genes passed filter for {sample_id}")

    rng = np.random.default_rng(SEED + sum(ord(c) for c in sample_id))
    rho_PO = np.empty(G)
    rho_OT = np.empty(G)
    D_hat = np.empty(G)
    D_lo = np.empty(G)
    D_hi = np.empty(G)
    p_val = np.empty(G)
    for i, g in enumerate(
        tqdm(keep_gene_idx, desc=f"  [{sample_id}] bootstrap", leave=False)
    ):
        O_g = O_tilde[:, g]
        O_c = O_counts[:, g]
        P_g = P_log[:, g]
        if metric == "pearson_log1p":
            rp, ro, D = analysis.per_gene_estimates_pearson_log1p(O_c, P_g)
            D_star = analysis.bootstrap_D_pearson_log1p(
                O_c, P_g, n_boot=N_BOOT, rng=rng
            )
        else:
            rp, ro, D = analysis.per_gene_estimates(O_g, P_g, N_kept)
            D_star = analysis.bootstrap_D(O_g, P_g, N_kept, n_boot=N_BOOT, rng=rng)
        rho_PO[i] = rp
        rho_OT[i] = ro
        D_hat[i] = D
        D_lo[i], D_hi[i] = np.quantile(D_star, [0.025, 0.975])
        p_val[i] = float(np.mean(D_star <= 0))

    from statsmodels.stats.multitest import multipletests

    reject, q_bh, _, _ = multipletests(p_val, alpha=0.05, method="fdr_bh")

    rho_PO_col = (
        "rho_PO_pearson_log1p" if metric == "pearson_log1p" else "rho_PO_spearman"
    )
    rho_OT_col = "rho_OT_log1p" if metric == "pearson_log1p" else "rho_OT_spotnorm"
    results = pd.DataFrame(
        {
            "gene_id": common_ensg_arr[keep_gene_idx],
            "gene_symbol": common_symbols_arr[keep_gene_idx],
            rho_PO_col: rho_PO,
            rho_OT_col: rho_OT,
            "D_hat": D_hat,
            "D_lo": D_lo,
            "D_hi": D_hi,
            "p_one_sided": p_val,
            "q_value": q_bh,
            "reject_fdr_5pct": reject,
        }
    )

    summary_row = analysis.pack_summary_row(
        sample_id=sample_id,
        tissue=tissue,
        technology=technology,
        n_spots=adata.n_obs,
        results_df=results,
        reject_mask=reject,
    )
    return results, summary_row


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PROJECT_DIR / "config" / "slides.yaml"))
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--redo", nargs="*", default=[])
    ap.add_argument(
        "--embed-only",
        action="store_true",
        help="Compute/cache M-Optimus tile embeddings at spot centres only.",
    )
    ap.add_argument(
        "--predict-only",
        action="store_true",
        help="Run/cache M-Optimus inference only; skip the per-gene statistics.",
    )
    ap.add_argument("--endpoint", default=None)
    ap.add_argument(
        "--region", default=os.environ.get("AWS_DEFAULT_REGION", "us-east-1")
    )
    ap.add_argument("--min-count", type=float, default=DEFAULT_MIN_COUNT)
    ap.add_argument(
        "--metric",
        default="spearman_norm",
        choices=["spearman_norm", "pearson_log1p"],
        help="rho(P,O) metric (default: spearman_norm).",
    )
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    samples = cfg["samples"]
    if args.samples:
        samples = [s for s in samples if s["id"] in args.samples]

    # Lazy endpoint discovery: only needed if some slide has to run M-Optimus.
    _model_cache = {"model": None, "endpoint": None}

    def get_model():
        if _model_cache["model"] is None:
            endpoint = args.endpoint or find_endpoint(args.region)
            print(f"Using endpoint: {endpoint}  (region {args.region})")
            from bioptimus.models.backbones import Backbone

            _model_cache["model"] = Backbone(
                model="m-optimus",
                backend="aws",
                endpoint_name=endpoint,
                region_name=args.region,
                timeout=120.0,
            )
            _model_cache["endpoint"] = endpoint
            print(f"Model built: {type(_model_cache['model']).__name__}")
        return _model_cache["model"]

    import scanpy as sc

    summary_rows = []
    for s in samples:
        sid = s["id"]
        if args.embed_only:
            emb_dir = (
                OUTPUTS_DIR
                / f"m_optimus_spotcenter_emb{MOPT_TAG}"
                / f"paper-spotcenter-{sid}"
            )
            if list(emb_dir.glob(f"**/{sid}.zarr")) and sid not in args.redo:
                print(f"[{sid}] embedding cached -- skipping")
                continue
            print(f"\n=== {sid} ({s['tissue']}, {s['technology']}): embeddings ===")
            adata = sc.read_h5ad(HEST_DIR / "st" / f"{sid}.h5ad")
            _, keep_mask = predict_spot_centered(
                sid,
                resolve_wsi_path(sid),
                get_model(),
                spot_xy_for_wsi(sid, adata, resolve_wsi_path(sid)),
                emb_dir,
                mode="embedding",
            )
            np.save(emb_dir / f"{sid}_keep_mask.npy", keep_mask)
            continue
        mc_suffix = (
            "" if args.min_count == DEFAULT_MIN_COUNT else f"_min{args.min_count:g}"
        )
        m_suffix = "" if args.metric == "spearman_norm" else f"_{args.metric}"
        suffix = mc_suffix + m_suffix
        out_csv = RESULTS_DIR / f"per_gene_results_{sid}{suffix}.csv"
        summary_json = RESULTS_DIR / f"summary_{sid}{suffix}.json"
        if out_csv.exists() and sid not in args.redo:
            print(f"[{sid}] cached ({out_csv.name}) -- skipping")
            if summary_json.exists():
                summary_rows.append(json.loads(summary_json.read_text()))
            continue

        print(f"\n=== {sid} ({s['tissue']}, {s['technology']}) ===")
        t0 = time.time()
        wsi_path = resolve_wsi_path(sid)
        from_fixed = wsi_path.parent.name == "wsis_fixed"
        print(
            f"  WSI: {wsi_path}  ({'FIXED' if from_fixed else 'HEST'}, "
            f"{wsi_path.stat().st_size/1e9:.2f} GB)"
        )

        adata = sc.read_h5ad(HEST_DIR / "st" / f"{sid}.h5ad")
        print(f"  AnnData: {adata.n_obs:,} spots x {adata.n_vars:,} genes")

        pred_dir = MOPT_DIR / f"paper-spotcenter-{sid}"
        pred_zarrs = list(pred_dir.glob(f"**/{sid}.zarr"))
        if pred_zarrs and sid not in args.redo:
            print(f"  Reusing cached prediction at {pred_zarrs[0]}")
            from bioptimus import utils as bio_utils

            pred = bio_utils.load_zarr_output(pred_zarrs[0])
        else:
            pred, keep_mask = predict_spot_centered(
                sid,
                wsi_path,
                get_model(),
                spot_xy_for_wsi(sid, adata, wsi_path),
                pred_dir,
            )
            # Save the keep mask alongside the prediction so cached reloads
            # downstream know which spots were dropped.
            np.save(pred_dir / f"{sid}_keep_mask.npy", keep_mask)

        # On a cached reload, re-read the keep mask if saved.
        km_path = pred_dir / f"{sid}_keep_mask.npy"
        if km_path.exists():
            keep_mask = np.load(km_path)
            if int(keep_mask.sum()) != adata.n_obs:
                adata = adata[keep_mask].copy()

        if args.predict_only:
            print(f"  [{sid}] prediction cached; skipping statistics (--predict-only)")
            continue

        print(
            f"  Prediction: {pred['outputs'].shape[0]:,} spots x "
            f"{pred['outputs'].shape[1]:,} genes"
        )
        assert pred["outputs"].shape[0] == adata.n_obs, (
            f"prediction count {pred['outputs'].shape[0]} != "
            f"adata rows {adata.n_obs} after filtering"
        )

        results, row = analyse_sample(
            s, pred, adata, min_count=args.min_count, metric=args.metric
        )
        results.to_csv(out_csv, index=False)
        summary_json.write_text(json.dumps(row, indent=2))
        summary_rows.append(row)
        dt = time.time() - t0
        print(
            f"  [{sid}] done in {dt/60:.1f} min; "
            f"n_reject_FDR5 = {row['n_reject_FDR5']}/{row['n_genes_tested']}"
        )

    if summary_rows:
        df = pd.DataFrame(summary_rows)
        summary_out = OUTPUTS_DIR / (
            f"summary_spotcenter{suffix}.csv"
            if "suffix" in dir()
            else "summary_spotcenter.csv"
        )
        df.to_csv(summary_out, index=False)
        print(f"\nCombined summary written to {summary_out}")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
