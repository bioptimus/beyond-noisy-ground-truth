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

"""Shared helpers for the real-data experiment: estimators, bootstrap,
spot-to-tile alignment, and symbol-to-Ensembl lookup.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Core estimators
# ---------------------------------------------------------------------------


def hat_corr_OT_spotnorm(O_tilde_g: np.ndarray, N: np.ndarray) -> float:
    """Spotnorm plug-in estimator for Corr(tilde O, tilde T).

    Paper Section 4.2. Returns 0.0 when the signal variance is non-positive
    (which is the correct default when a gene's observed variance is entirely
    explained by sampling noise).
    """
    n = len(O_tilde_g)
    if n < 2:
        return 0.0
    var_hat = O_tilde_g.var(ddof=1)
    if var_hat <= 0:
        return 0.0
    valid = N >= 2
    if valid.sum() < 2:
        return 0.0
    bin_var = np.mean(O_tilde_g[valid] * (1 - O_tilde_g[valid]) / (N[valid] - 1))
    signal = var_hat - bin_var
    if signal <= 0:
        return 0.0
    return float(np.sqrt(signal / var_hat))


def _poisson_var_log1p(T: float, kmax: Optional[int] = None) -> float:
    """Exact Var(log(1 + O)) for O ~ Poisson(T), computed by numerical sum.

    Replaces the delta-method approximation T/(1+T)^2 that under-estimates
    Var(Y|T) at low T (where Y = log(1+O) is strongly non-linear and the
    Poisson distribution of O is skewed).
    """
    if T <= 0:
        return 0.0
    if kmax is None:
        kmax = int(T + 10.0 * np.sqrt(max(T, 1.0)) + 20)
    k = np.arange(kmax + 1)
    # Poisson pmf; use scipy for numerical safety in extreme regimes
    from scipy.stats import poisson

    p = poisson.pmf(k, T)
    y = np.log1p(k)
    m = float((p * y).sum())
    v = float((p * (y - m) ** 2).sum())
    return v


_V_TABLE = None


def _v_table_lookup(T: np.ndarray) -> np.ndarray:
    """Interpolated exact Var(log(1+O) | T), O ~ Poisson(T), from a cached
    log-spaced table (exact sums for 1e-6 <= T <= 1e4; asymptotes outside)."""
    global _V_TABLE
    if _V_TABLE is None:
        logT = np.linspace(np.log(1e-6), np.log(1e4), 800)
        v = np.array([_poisson_var_log1p(float(t)) for t in np.exp(logT)])
        _V_TABLE = (logT, v)
    logT, v = _V_TABLE
    T = np.asarray(T, dtype=float)
    out = np.interp(np.log(np.clip(T, 1e-6, 1e4)), logT, v)
    out = np.where(T < 1e-6, T * np.log(2.0) ** 2, out)
    out = np.where(T > 1e4, 1.0 / np.maximum(T, 1.0), out)
    return out


def hat_corr_Yg_log1p_delta(O_count_g: np.ndarray) -> float:
    """Delta-method plug-in (paper Eq. ~134): Var(Y|T) ~ T/(1+T)^2, with T<-O.

    Kept for reference; the exact-Poisson variant below is preferred and used
    as hat_corr_Yg_log1p for the actual pipeline.
    """
    n = len(O_count_g)
    if n < 2:
        return 0.0
    Y = np.log1p(O_count_g)
    var_Y = Y.var(ddof=1)
    if var_Y <= 0:
        return 0.0
    v_hat = O_count_g / (1.0 + O_count_g) ** 2
    signal = var_Y - v_hat.mean()
    if signal <= 0:
        return 0.0
    return float(np.sqrt(signal / var_Y))


def hat_corr_Yg_log1p(O_count_g: np.ndarray, n_quantiles: int = 64) -> float:
    """Scale-consistent plug-in for Corr(Y, g(T)) with Y = log(1 + O), using
    the exact Poisson Var(Y|T) and a method-of-moments Gamma(alpha, beta)
    prior for T fitted to the marginal mean/variance of O.

    This replaces the paper's delta-method estimator (Eq. ~134) when it
    breaks down at low counts (O mostly 0/1, where v_hat(O) under-estimates
    Var(Y|T) and inflates rho_hat toward 1). On data with high per-spot
    depth the two estimators coincide.
    """
    n = len(O_count_g)
    if n < 2:
        return 0.0
    Y = np.log1p(O_count_g)
    var_Y = Y.var(ddof=1)
    if var_Y <= 0:
        return 0.0
    mu = float(O_count_g.mean())
    s2 = float(O_count_g.var(ddof=1))
    if mu <= 0:
        return 0.0
    if s2 <= mu:
        # Under-dispersed (or exactly Poisson): T is approximately constant
        # at mu; take v(mu) as the noise estimate.
        E_v = float(_v_table_lookup(np.array([mu]))[0])
    else:
        # NB method-of-moments fit: O ~ NB(mu, r) with r = mu^2/(s2 - mu);
        # the latent rate T has T ~ Gamma(shape=r, scale=mu/r).
        r = mu * mu / (s2 - mu)
        scale = mu / r
        from scipy.special import gammaincinv

        qs = (np.arange(n_quantiles) + 0.5) / n_quantiles  # midpoint quantiles
        T_grid = scale * gammaincinv(r, qs)
        E_v = float(
            _v_table_lookup(T_grid).mean()
        )  # equal-prob quantiles -> expectation
    signal = var_Y - E_v
    if signal <= 0:
        return 0.0
    return float(np.sqrt(signal / var_Y))


def per_gene_estimates(
    O_tilde_g: np.ndarray,
    P_g: np.ndarray,
    N: np.ndarray,
) -> Tuple[float, float, float]:
    """Return (rho_PO_spearman, rho_OT_spotnorm, D_hat)."""
    if O_tilde_g.std() > 0 and P_g.std() > 0:
        rho_PO, _ = stats.spearmanr(O_tilde_g, P_g)
        if np.isnan(rho_PO):
            rho_PO = 0.0
    else:
        rho_PO = 0.0
    rho_OT = hat_corr_OT_spotnorm(O_tilde_g, N)
    D = rho_PO - rho_OT**2
    return float(rho_PO), rho_OT, D


def bootstrap_D(
    O_tilde_g: np.ndarray,
    P_g: np.ndarray,
    N: np.ndarray,
    n_boot: int = 1000,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    n = len(O_tilde_g)
    D_star = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        _, _, D_star[b] = per_gene_estimates(O_tilde_g[idx], P_g[idx], N[idx])
    return D_star


def per_gene_estimates_pearson_tilde(
    O_count_g: np.ndarray,
    P_g: np.ndarray,
    N: np.ndarray,
) -> Tuple[float, float, float]:
    """Scale-consistent proportion-scale estimators (paper Section 5.3).

    y-axis: Pearson(tilde_O, P) with tilde_O = O_count / N  (per-spot proportion)
    x-axis: spotnorm plug-in for Corr(tilde_O, tilde_T)     (Eq. 149)
    Both live on the same proportion scale; Theorem 1 applies.
    """
    tilde_O = O_count_g / np.maximum(N, 1)
    if P_g.std() > 0 and tilde_O.std() > 0:
        rho_PO = float(np.corrcoef(tilde_O, P_g)[0, 1])
        if np.isnan(rho_PO):
            rho_PO = 0.0
    else:
        rho_PO = 0.0
    rho_OT = hat_corr_OT_spotnorm(tilde_O, N)
    D = rho_PO - rho_OT**2
    return float(rho_PO), rho_OT, D


def bootstrap_D_pearson_tilde(
    O_count_g: np.ndarray,
    P_g: np.ndarray,
    N: np.ndarray,
    n_boot: int = 1000,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    n = len(O_count_g)
    D_star = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        _, _, D_star[b] = per_gene_estimates_pearson_tilde(
            O_count_g[idx], P_g[idx], N[idx]
        )
    return D_star


def per_gene_estimates_pearson_log1p(
    O_count_g: np.ndarray,
    P_g: np.ndarray,
) -> Tuple[float, float, float]:
    """Scale-consistent log-count estimators (paper Section 5.2).

    y-axis: Pearson(log(1 + O_count), P_log)     [matches M-Optimus target]
    x-axis: logarithmic-model plug-in for Corr(Y, g(T)) with Y = log(1 + O_count).
    D_hat = rho_PO - rho_Yg^2.

    Both axes live on the same log-count scale, so Theorem 1 applies and
    bounds the scatter below the y = x diagonal up to estimator noise.
    """
    if P_g.std() > 0 and O_count_g.std() > 0:
        log_O = np.log1p(O_count_g)
        rho_PO = float(np.corrcoef(log_O, P_g)[0, 1])
        if np.isnan(rho_PO):
            rho_PO = 0.0
    else:
        rho_PO = 0.0
    rho_Yg = hat_corr_Yg_log1p(O_count_g)
    D = rho_PO - rho_Yg**2
    return float(rho_PO), rho_Yg, D


def bootstrap_D_pearson_log1p(
    O_count_g: np.ndarray,
    P_g: np.ndarray,
    n_boot: int = 1000,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    n = len(O_count_g)
    D_star = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        _, _, D_star[b] = per_gene_estimates_pearson_log1p(
            O_count_g[idx],
            P_g[idx],
        )
    return D_star


# ---------------------------------------------------------------------------
# Spot to tile alignment
# ---------------------------------------------------------------------------


def align_spots_to_tiles(
    spot_xy_fullres: np.ndarray,
    pred_meta: dict,
    tile_xy: np.ndarray,
    tile_half_mult_sqrt2: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Nearest-tile matching after rescaling spot coords into M-Optimus frame.

    Parameters
    ----------
    spot_xy_fullres : (n_spots, 2) spot centers in full-res H&E pixels.
    pred_meta : the `metadata` dict from the Bioptimus prediction output.
    tile_xy : (n_tiles, 2) tile centers in M-Optimus coord frame.

    Returns
    -------
    keep : (n_spots,) boolean mask of spots within threshold.
    idx : (n_spots,) nearest-tile index for every spot (meaningful where keep).
    mopt_scale : the rescaling factor (= native_mpp / M-Optimus_mpp).
    dist_thresh : distance threshold used, in M-Optimus pixels.
    """
    from sklearn.neighbors import NearestNeighbors

    full_dims = pred_meta["slide_dimensions"]
    mopt_dims = pred_meta["slide_dimensions_at_mpp"]
    mopt_scale = mopt_dims[0] / full_dims[0]
    spot_xy_mopt = spot_xy_fullres * mopt_scale

    tile_half = pred_meta["tile_size"][0] / 2
    dist_thresh = tile_half * (np.sqrt(2) if tile_half_mult_sqrt2 else 1.0)

    nn = NearestNeighbors(n_neighbors=1).fit(tile_xy)
    d, idx = nn.kneighbors(spot_xy_mopt)
    d, idx = d.ravel(), idx.ravel()
    keep = d < dist_thresh
    return keep, idx, mopt_scale, dist_thresh


# ---------------------------------------------------------------------------
# Gene identifier mapping (symbols <-> Ensembl)
# ---------------------------------------------------------------------------

_MYGENE_CACHE_FILENAME = "mygene_symbol_to_ensembl.json"


def _strip_version(g: str) -> str:
    return g.split(".")[0] if "." in g else g


def symbol_to_ensembl(
    symbols: List[str],
    cache_dir: Optional[Path] = None,
) -> Dict[str, str]:
    """Map gene symbols -> Ensembl IDs via mygene.info, with on-disk caching.

    Caches the mapping as JSON at `<cache_dir>/mygene_symbol_to_ensembl.json`
    so repeated runs across slides share lookups.
    """
    cache_path = (cache_dir / _MYGENE_CACHE_FILENAME) if cache_dir else None
    cache: Dict[str, str] = {}
    if cache_path and cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except Exception:
            cache = {}

    missing = [s for s in symbols if s not in cache]
    if missing:
        try:
            import mygene
        except ImportError:  # pragma: no cover
            import subprocess
            import sys

            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "mygene"]
            )
            import mygene

        mg = mygene.MyGeneInfo()
        res = mg.querymany(
            missing,
            scopes="symbol",
            fields="ensembl.gene",
            species="human",
            verbose=False,
            returnall=False,
        )
        for d in res:
            if d.get("notfound"):
                continue
            sym = d.get("query")
            e = d.get("ensembl")
            if isinstance(e, list) and e:
                e = e[0]
            if isinstance(e, dict):
                ensg = e.get("gene")
                if ensg and sym not in cache:
                    cache[sym] = ensg

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, indent=2))

    return {s: cache[s] for s in symbols if s in cache}


# ---------------------------------------------------------------------------
# AnnData gene identifier extraction
# ---------------------------------------------------------------------------


def extract_gene_ensembl_ids(adata) -> Tuple[List[Optional[str]], List[str]]:
    """Return (ensembl_or_none per var, symbol per var), handling both Visium
    and Xenium conventions.

    Visium HEST h5ads typically carry Ensembl IDs under `var['gene_ids']` or
    similar; Xenium HEST h5ads carry only gene symbols in `var_names`.
    """
    symbols = [str(s) for s in adata.var_names]
    # Try common column names for Ensembl IDs
    for col in ("gene_ids", "ensembl_id", "gene_id"):
        if col in adata.var.columns:
            raw = adata.var[col].astype(str).tolist()
            if any(r.startswith("ENS") for r in raw):
                return [
                    _strip_version(r) if r.startswith("ENS") else None for r in raw
                ], symbols
    # Fall back: var_names themselves may be Ensembl (rare for HEST)
    if symbols and all(s.startswith("ENS") for s in symbols[:5]):
        return [_strip_version(s) for s in symbols], symbols
    # Otherwise we only have symbols; the caller should resolve via mygene.
    return [None] * len(symbols), symbols


# ---------------------------------------------------------------------------
# Pack a per-slide results row for the combined summary
# ---------------------------------------------------------------------------


def pack_summary_row(
    sample_id: str,
    tissue: str,
    technology: str,
    n_spots: int,
    results_df,
    reject_mask,
) -> dict:
    return {
        "sample_id": sample_id,
        "tissue": tissue,
        "technology": technology,
        "n_spots": int(n_spots),
        "n_genes_tested": int(len(results_df)),
        "n_reject_FDR5": int(reject_mask.sum()),
        "pct_reject_FDR5": float(100 * reject_mask.mean()),
        "median_rho_OT": float(
            results_df.filter(regex=r"^rho_OT_").iloc[:, 0].median()
        ),
        "median_rho_PO": float(
            results_df.filter(regex=r"^rho_PO_").iloc[:, 0].median()
        ),
        "median_D": float(results_df["D_hat"].median()),
        "D_p10": float(results_df["D_hat"].quantile(0.10)),
        "D_p90": float(results_df["D_hat"].quantile(0.90)),
    }
