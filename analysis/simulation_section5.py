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

"""
Section 5 and Figure 2 (unchanged from v1 of the paper; self-contained, does not use noisyground).

Simulation experiment for "Beyond the noisy ground truth: when do in silico
predictions outperform spatial transcriptomics observations?"

For 100 simulated genes on a slide of n=1000 spots, we:
  (1) draw a triple (T, O, P) per spot with E[O|T]=T, O|T ~ Poisson(T), and
      P generated so that corr(P,T) is exactly a chosen value rho_PT;
  (2) run our estimation procedure (Poisson plug-in for corr(O,T), Pearson
      for corr(P,O), derived corr(P,T)) and the pairs bootstrap on the Fisher
      z-scale to obtain 95% CIs and a one-sided test of D := corr(P,O) - corr(O,T)^2 > 0;
  (3) plot the 100 empirical points with bootstrap CIs in the regime plot;
  (4) estimate empirical Type-I error and power of the test by separating
      genes into nulls (true D <= 0) and alternatives (true D > 0).

The 100 genes are designed to span the regime plot:
  - mu_T varies on a log grid (low to high capture)
  - CV_T = sigma_T / mu_T varies (controls corr(O,T))
  - rho_PT = corr(P,T) varies in [0,1] (controls vertical position)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import PatchCollection

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_SPOTS = 1000  # spots per slide
N_GENES = 100  # number of genes to simulate
N_BOOT = 2000  # bootstrap resamples (kept moderate so the script runs fast;
# the paper recommends 10^4 for production use)
ALPHA = 0.05  # significance level for the one-sided test
SEED = 20260503


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def simulate_T(n: int, mu: float, cv: float, rng: np.random.Generator) -> np.ndarray:
    """Draw n latent true expressions T from a Gamma with mean mu and CV cv.

    The Gamma keeps T strictly positive and has analytic mean/variance, so we
    can hit any target (mu_T, sigma_T^2) exactly in expectation. We then re-
    standardize via the empirical mean/sd to make corr(P,T) exactly equal to
    rho_PT in the realized sample (see simulate_gene below).
    """
    if cv <= 0:
        return np.full(n, mu)
    shape = 1.0 / (cv**2)  # k
    scale = mu / shape  # theta;  mean = k*theta = mu, var = k*theta^2 = mu^2 * cv^2
    return rng.gamma(shape=shape, scale=scale, size=n)


def simulate_gene(
    n: int,
    mu_T: float,
    cv_T: float,
    rho_PT: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate (T, O, P) for one gene at n spots.

    The model satisfies the assumptions of Section 2 of the paper:
      - O | T ~ Poisson(T), so E[O|T] = T  (and Var(O|T) = T).
      - P = rho_PT * T_std + sqrt(1 - rho_PT^2) * Z, with Z ~ N(0,1) independent
        of (T, O). Hence P is independent of O given T (since O depends only
        on T and P depends only on (T, Z) with Z independent of O).
      - The realized sample correlation of P with T is exactly rho_PT (because
        we standardize T using its sample mean and sd before mixing in Z).

    Note: clipping rho_PT to [0, 1] -- we don't simulate negatively correlated
    predictors, which would never happen in practice.
    """
    rho_PT = float(np.clip(rho_PT, 0.0, 1.0))

    T = simulate_T(n, mu_T, cv_T, rng)
    O = rng.poisson(lam=T)

    # Standardize T using its sample moments so that corr(P, T) = rho_PT exactly.
    T_centered = T - T.mean()
    T_std_norm = T_centered / (T_centered.std(ddof=0) + 1e-300)
    Z = rng.standard_normal(n)
    Z_centered = Z - Z.mean()
    # Make Z exactly orthogonal (in the sample) to T_std_norm so that the
    # realized sample correlation matches rho_PT to floating-point precision.
    Z_orth = Z_centered - (Z_centered @ T_std_norm) / n * T_std_norm
    Z_orth = Z_orth / (Z_orth.std(ddof=0) + 1e-300)
    P = rho_PT * T_std_norm + np.sqrt(1.0 - rho_PT**2) * Z_orth

    return T, O, P


# ---------------------------------------------------------------------------
# Estimators (matching equations in the paper)
# ---------------------------------------------------------------------------


def hat_corr_PO(O: np.ndarray, P: np.ndarray) -> float:
    """Equation (\ref{eq:rhoPO_hat}): standard sample Pearson correlation."""
    if O.std(ddof=0) == 0 or P.std(ddof=0) == 0:
        return 0.0
    return float(np.corrcoef(O, P)[0, 1])


def hat_corr_OT_poisson(O: np.ndarray) -> float:
    """Equation (\ref{eq:rhoOT_hat_poisson}): sqrt((s_O^2 - bar O) / s_O^2).

    Returns 0 when the Poisson plug-in degenerates (s_O^2 <= bar O), as
    discussed in Section 4.3.
    """
    bar_O = O.mean()
    s2_O = O.var(ddof=1) if len(O) > 1 else 0.0
    if s2_O <= bar_O or s2_O <= 0:
        return 0.0
    return float(np.sqrt((s2_O - bar_O) / s2_O))


def estimators_on_sample(O: np.ndarray, P: np.ndarray) -> dict[str, float]:
    """Compute all three correlation estimates and the test statistic D-hat."""
    rho_PO = hat_corr_PO(O, P)
    rho_OT = hat_corr_OT_poisson(O)
    if rho_OT > 0:
        rho_PT = float(np.clip(rho_PO / rho_OT, -1.0, 1.0))
    else:
        rho_PT = 0.0  # convention when the Poisson plug-in is degenerate
    D = rho_PO - rho_OT**2
    return {"rho_PO": rho_PO, "rho_OT": rho_OT, "rho_PT": rho_PT, "D": D}


# ---------------------------------------------------------------------------
# Pairs bootstrap on the Fisher z scale (Section 4.3)
# ---------------------------------------------------------------------------


def _arctanh_clipped(x: np.ndarray | float, eps: float = 1e-12) -> np.ndarray | float:
    """Numerically safe arctanh, clipping the argument away from +/- 1."""
    x = np.clip(x, -1.0 + eps, 1.0 - eps)
    return np.arctanh(x)


def pairs_bootstrap(
    O: np.ndarray,
    P: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Pairs bootstrap returning percentile CIs on the Fisher z-scale for the
    three correlations, and a percentile CI on the natural scale for D.

    For the test of "prediction better than experiment" we report a one-sided
    bootstrap p-value: the fraction of resamples on which the recentered
    statistic D*_b - D_obs is at least as extreme (negative) as -D_obs, i.e.,
    P(D* - D_obs <= -D_obs) = P(D* <= 0). We follow the standard "reject H_0
    when the lower bound of the percentile CI for D is strictly positive"
    rule, which is asymptotically equivalent.
    """
    n = len(O)
    obs = estimators_on_sample(O, P)

    boot = {k: np.empty(n_boot) for k in ("rho_PO", "rho_OT", "rho_PT", "D")}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        e = estimators_on_sample(O[idx], P[idx])
        for k in boot:
            boot[k][b] = e[k]

    out: dict[str, dict[str, float]] = {}
    for k in ("rho_PO", "rho_OT", "rho_PT"):
        z = _arctanh_clipped(boot[k])
        lo_z, hi_z = np.quantile(z, [alpha / 2, 1 - alpha / 2])
        out[k] = {
            "estimate": obs[k],
            "lo": float(np.tanh(lo_z)),
            "hi": float(np.tanh(hi_z)),
        }
    # D is unbounded; use natural-scale percentile CI.
    lo, hi = np.quantile(boot["D"], [alpha / 2, 1 - alpha / 2])
    # One-sided bootstrap p-value for H0: D <= 0 against H1: D > 0.
    p_value = float(np.mean(boot["D"] <= 0.0))
    out["D"] = {
        "estimate": obs["D"],
        "lo": float(lo),
        "hi": float(hi),
        "p_value_one_sided": p_value,
    }
    return out


# ---------------------------------------------------------------------------
# Gene grid: span the regime plot
# ---------------------------------------------------------------------------


def make_gene_grid(n_genes: int, rng: np.random.Generator) -> np.ndarray:
    """Return an array of shape (n_genes, 3) of (mu_T, cv_T, rho_PT) tuples
    chosen to spread the (corr(O,T), corr(P,O)) coordinates across the
    regime plot."""

    # Build a structured grid of (mu_T, cv_T, rho_PT) cells, then jitter.
    mu_grid = np.array([0.3, 1.0, 3.0, 10.0, 30.0])  # 5 levels of capture
    cv_grid = np.array([0.3, 0.7, 1.2, 2.0])  # 4 levels of overdispersion
    rho_grid = np.array([0.1, 0.4, 0.7, 0.9, 1.0])  # 5 levels of predictor quality
    # 5 * 4 * 5 = 100 cells -- exactly n_genes.
    assert (
        mu_grid.size * cv_grid.size * rho_grid.size == n_genes
    ), "Grid sizes must multiply to n_genes."

    cells = np.array([(m, c, r) for m in mu_grid for c in cv_grid for r in rho_grid])
    # Light multiplicative jitter on (mu, cv) and additive jitter on rho so that
    # points are not piled up exactly on grid lines.
    cells[:, 0] *= np.exp(rng.normal(0, 0.15, n_genes))
    cells[:, 1] *= np.exp(rng.normal(0, 0.10, n_genes))
    cells[:, 2] = np.clip(cells[:, 2] + rng.normal(0, 0.03, n_genes), 0.0, 1.0)
    return cells


def true_correlations(mu_T: float, cv_T: float, rho_PT: float) -> tuple[float, float]:
    """Population-level corr(O,T) and corr(P,O) under the Poisson + Gamma model.

    corr(O,T) = sqrt(sigma_T^2 / (sigma_T^2 + E[T])) = sqrt(mu * cv^2 / (mu * cv^2 + 1)).
    corr(P,O) = corr(P,T) * corr(O,T) by the key identity (eq. \ref{eq:key_identity}).
    """
    var_T = (mu_T * cv_T) ** 2
    rho_OT = float(np.sqrt(var_T / (var_T + mu_T)))
    rho_PO = float(rho_PT * rho_OT)
    return rho_OT, rho_PO


# ---------------------------------------------------------------------------
# Boundary-focused Monte Carlo for clean Type-I error / power estimates
# ---------------------------------------------------------------------------


def boundary_monte_carlo(
    rng: np.random.Generator,
    n_reps: int = 500,
    n_boot: int = 1000,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Estimate Type-I error and power of the test at and near the boundary
    D = 0.

    For both the null (D = 0) and the alternative (D = 0.05, a small positive
    effect), we fix one operating point on the regime plot (rho_OT = 0.7) and
    set rho_PT to the value that produces the desired D:

      D = corr(P,O) - corr(O,T)^2 = rho_PT * rho_OT - rho_OT^2,
      => rho_PT = (D + rho_OT^2) / rho_OT.

    With rho_OT = 0.7 and D in {0.0, 0.05}, this gives rho_PT in {0.7, 0.7714}.
    To realize rho_OT = 0.7, choose mu_T and cv_T satisfying
    mu_T * cv_T^2 / (mu_T * cv_T^2 + 1) = 0.49, e.g. mu_T = 5, cv_T satisfying
    5 * cv_T^2 = 0.49 / 0.51 -> cv_T = sqrt(0.49 / (0.51 * 5)).
    """
    rho_OT_target = 0.7
    mu_T = 5.0
    # cv_T such that mu_T * cv_T^2 / (mu_T * cv_T^2 + 1) = rho_OT_target^2
    a = rho_OT_target**2
    cv_T = float(np.sqrt(a / (mu_T * (1.0 - a))))

    settings = {
        "null (D=0)": (rho_OT_target, 0.0),
        "alt (D=0.05)": (rho_OT_target, 0.05),
        "alt (D=0.10)": (rho_OT_target, 0.10),
    }

    out: dict[str, float] = {}
    for label, (_, D_target) in settings.items():
        rho_PT = (D_target + rho_OT_target**2) / rho_OT_target
        rho_PT = float(np.clip(rho_PT, 0.0, 1.0))
        rejections = 0
        for _ in range(n_reps):
            _, O, P = simulate_gene(N_SPOTS, mu_T, cv_T, rho_PT, rng)
            boot = pairs_bootstrap(O, P, n_boot=n_boot, rng=rng, alpha=alpha)
            if boot["D"]["lo"] > 0.0:
                rejections += 1
        rate = rejections / n_reps
        out[label] = rate
        # Wilson-ish 95% interval for the proportion as a sanity gauge.
        se = float(np.sqrt(rate * (1 - rate) / n_reps))
        print(
            f"  {label:14s}: reject rate = {rate:.3f}  (+/- {1.96*se:.3f}, "
            f"n_reps={n_reps}, rho_PT={rho_PT:.4f})"
        )
    return out


# ---------------------------------------------------------------------------
# Spotnorm estimator validation (Section 4.2, spotnorm paragraph)
# ---------------------------------------------------------------------------


def hat_corr_OT_spotnorm(O_tilde: np.ndarray, N: np.ndarray) -> float:
    """Plug-in estimator sqrt(1 - mean(O_tilde * (1 - O_tilde) / (N - 1)) / Var(O_tilde))
    from the spotnorm paragraph of Section 4.2.

    Returns 0 when the estimator would be undefined (degenerate variance) or when
    the binomial sampling variance exceeds the observed variance (which happens
    when tilde_T is essentially deterministic across spots).
    """
    n = len(O_tilde)
    if n < 2:
        return 0.0
    var_hat = O_tilde.var(ddof=1)
    if var_hat <= 0:
        return 0.0
    # Only spots with N >= 2 contribute; drop N=1 spots (division by 0).
    valid = N >= 2
    if valid.sum() < 2:
        return 0.0
    bin_var_hat = np.mean(O_tilde[valid] * (1.0 - O_tilde[valid]) / (N[valid] - 1))
    signal_var = var_hat - bin_var_hat
    if signal_var <= 0:
        return 0.0
    return float(np.sqrt(signal_var / var_hat))


def simulate_spotnorm_scene(
    n_spots: int,
    G: int,
    mean_N_target: float,
    rng: np.random.Generator,
    shape_gene: float = 2.0,
    shape_spot: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a full (spots x genes) scene where each spot has G gene rates
    T_{ig} drawn independently, then O_{ig} | T_{ig} ~ Poisson(T_{ig}).

    The per-spot total scale is drawn from a Gamma(shape_spot, ...) with mean set
    so that E[N_i] matches mean_N_target. Per-gene means are drawn Gamma(shape_gene, 1)
    across genes (fixed across spots), so different genes have systematically
    different expression levels. On top, a multiplicative Gamma(3, 1/3) shock is
    applied per (spot, gene) cell so that tilde_T_{ig} varies non-trivially across
    spots even for fixed gene.

    Returns:
        T:         (n_spots, G) latent rates
        O:         (n_spots, G) observed counts
        T_tilde:   (n_spots, G) latent proportions T[i,g] / S[i]
        O_tilde:   (n_spots, G) observed proportions O[i,g] / N[i]  (0 where N=0)
        N:         (n_spots,)  per-spot observed totals sum_g O[i,g]
    """
    gene_scale = rng.gamma(shape=shape_gene, scale=1.0, size=G)
    spot_scale = rng.gamma(shape=shape_spot, scale=1.0, size=n_spots)
    K = mean_N_target / (spot_scale.mean() * gene_scale.sum())
    T = K * spot_scale[:, None] * gene_scale[None, :]
    T = T * rng.gamma(shape=3.0, scale=1.0 / 3.0, size=(n_spots, G))
    O = rng.poisson(T)

    S = T.sum(axis=1)
    N = O.sum(axis=1)
    T_tilde = T / S[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        O_tilde = np.where(N[:, None] > 0, O / np.maximum(N[:, None], 1), 0.0)

    return T, O, T_tilde, O_tilde, N


def spotnorm_monte_carlo(
    rng: np.random.Generator,
    n_reps: int = 100,
    n_spots: int = 5000,
    G: int = 50,
    mean_N_values: tuple[float, ...] = (100.0, 300.0, 1000.0, 3000.0, 10000.0),
    gene_indices: tuple[int, ...] = (0, 1, 5, 10),
) -> dict[float, dict[str, float]]:
    """Validate the spotnorm plug-in estimator against ground truth.

    For each per-spot depth `mean_N`, we simulate `n_reps` independent scenes and
    record, per replicate and per gene in `gene_indices`, both the empirical
    truth (sample Pearson correlation between the full T_tilde and O_tilde columns)
    and the plug-in estimator (a function of O_tilde and N only). We aggregate
    across genes and replicates.

    We also compute the naive Poisson plug-in from Section 4.2 on the *normalized*
    data (which is model-misspecified: dividing by N destroys the Poisson variance-
    mean relationship) to show how much it degrades. To make this comparable, we
    plug tilde_O in place of O and compare against the same empirical truth.

    Returns dict mapping mean_N to a dict with keys 'mean_truth',
    'mean_est_spotnorm', 'bias_spotnorm', 'sd_bias_spotnorm',
    'mean_est_poisson_naive', 'bias_poisson_naive'.
    """
    out: dict[float, dict[str, float]] = {}
    for mean_N in mean_N_values:
        truths: list[float] = []
        est_spot: list[float] = []
        est_poisson_naive: list[float] = []
        for _ in range(n_reps):
            _, _, T_tilde, O_tilde, N = simulate_spotnorm_scene(
                n_spots=n_spots,
                G=G,
                mean_N_target=mean_N,
                rng=rng,
            )
            for g in gene_indices:
                t = T_tilde[:, g]
                o = O_tilde[:, g]
                # Empirical truth on this scene (finite-sample Pearson).
                if t.std(ddof=0) == 0 or o.std(ddof=0) == 0:
                    continue
                truth_val = float(np.corrcoef(t, o)[0, 1])
                est_val = hat_corr_OT_spotnorm(o, N)
                # Naive Poisson plug-in applied to normalized data.
                # hat_corr_OT_poisson expects "counts" but we feed proportions;
                # this deliberately mimics the failure mode of forgetting to un-normalize.
                est_pois = hat_corr_OT_poisson(o)
                truths.append(truth_val)
                est_spot.append(est_val)
                est_poisson_naive.append(est_pois)

        truths_arr = np.array(truths)
        est_spot_arr = np.array(est_spot)
        est_pois_arr = np.array(est_poisson_naive)
        bias_spot = est_spot_arr - truths_arr
        bias_pois = est_pois_arr - truths_arr

        out[mean_N] = {
            "mean_truth": float(truths_arr.mean()),
            "mean_est_spotnorm": float(est_spot_arr.mean()),
            "bias_spotnorm": float(bias_spot.mean()),
            "sd_bias_spotnorm": float(bias_spot.std(ddof=1)),
            "mean_est_poisson_naive": float(est_pois_arr.mean()),
            "bias_poisson_naive": float(bias_pois.mean()),
            "n_obs": len(truths),
        }
        print(
            f"  mean N = {mean_N:8.1f}  n_obs = {len(truths):4d}   "
            f"truth = {truths_arr.mean():.4f}   "
            f"spotnorm est = {est_spot_arr.mean():.4f}  (bias {bias_spot.mean():+.4f})   "
            f"naive Poisson = {est_pois_arr.mean():.4f}  (bias {bias_pois.mean():+.4f})"
        )
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    grid = make_gene_grid(N_GENES, rng)

    # Storage
    truth = np.empty((N_GENES, 3))  # (rho_OT_true, rho_PO_true, rho_PT_true)
    est = {k: np.empty(N_GENES) for k in ("rho_PO", "rho_OT", "rho_PT", "D")}
    ci_lo = {k: np.empty(N_GENES) for k in ("rho_PO", "rho_OT", "D")}
    ci_hi = {k: np.empty(N_GENES) for k in ("rho_PO", "rho_OT", "D")}
    p_one_sided = np.empty(N_GENES)

    for g in range(N_GENES):
        mu_T, cv_T, rho_PT = grid[g]
        T, O, P = simulate_gene(N_SPOTS, mu_T, cv_T, rho_PT, rng)

        rho_OT_true, rho_PO_true = true_correlations(mu_T, cv_T, rho_PT)
        truth[g] = [rho_OT_true, rho_PO_true, rho_PT]

        boot = pairs_bootstrap(O, P, n_boot=N_BOOT, rng=rng, alpha=ALPHA)
        for k in ("rho_PO", "rho_OT", "rho_PT", "D"):
            est[k][g] = boot[k]["estimate"]
        for k in ("rho_PO", "rho_OT", "D"):
            ci_lo[k][g] = boot[k]["lo"]
            ci_hi[k][g] = boot[k]["hi"]
        p_one_sided[g] = boot["D"]["p_value_one_sided"]

        if (g + 1) % 20 == 0:
            print(f"  ... {g + 1}/{N_GENES} genes done")

    # ----------------------------------------------------------------------
    # Power and Type-I error of the test "prediction better than experiment"
    # ----------------------------------------------------------------------
    # A gene is null if D_true <= 0, i.e., the prediction does NOT beat the
    # experiment in the population. Equivalently, rho_PT <= rho_OT.
    # The test rejects when the lower bound of the bootstrap CI for D > 0
    # (or equivalently when the bootstrap one-sided p-value < ALPHA).
    rho_OT_true = truth[:, 0]
    rho_PT_true = truth[:, 2]
    is_null = rho_PT_true <= rho_OT_true  # H_0 true
    is_alt = ~is_null

    rejected = ci_lo["D"] > 0.0
    n_null = int(is_null.sum())
    n_alt = int(is_alt.sum())
    type_I_grid = float(rejected[is_null].mean()) if n_null > 0 else float("nan")
    power_grid = float(rejected[is_alt].mean()) if n_alt > 0 else float("nan")

    print(f"\nResults on the 100-gene grid (spanning the regime plot):")
    print(f"  Number of null genes (true D <= 0)       : {n_null}")
    print(f"  Number of alternative genes (true D > 0) : {n_alt}")
    print(f"  Empirical Type-I error at alpha={ALPHA}    : {type_I_grid:.3f}")
    print(f"  Empirical power     at alpha={ALPHA}       : {power_grid:.3f}")
    print("  (Type-I error here mixes nulls far from the boundary -- where")
    print("   rejection is intrinsically rare -- with nulls near the boundary.")
    print("   See the boundary-focused experiment below for a cleaner estimate.)")

    # ----------------------------------------------------------------------
    # Sanity check: did the estimators recover the truth on average?
    # ----------------------------------------------------------------------
    bias_OT = float((est["rho_OT"] - truth[:, 0]).mean())
    bias_PO = float((est["rho_PO"] - truth[:, 1]).mean())
    cov_OT = float(
        ((ci_lo["rho_OT"] <= truth[:, 0]) & (truth[:, 0] <= ci_hi["rho_OT"])).mean()
    )
    cov_PO = float(
        ((ci_lo["rho_PO"] <= truth[:, 1]) & (truth[:, 1] <= ci_hi["rho_PO"])).mean()
    )
    print("\nSanity checks (averaged over the 100 genes):")
    print(f"  mean bias  in corr(O,T) estimate : {bias_OT:+.4f}")
    print(f"  mean bias  in corr(P,O) estimate : {bias_PO:+.4f}")
    print(f"  CI coverage of true corr(O,T)    : {cov_OT:.2%}  (target {1-ALPHA:.0%})")
    print(f"  CI coverage of true corr(P,O)    : {cov_PO:.2%}  (target {1-ALPHA:.0%})")

    # ----------------------------------------------------------------------
    # Boundary-focused Monte Carlo for clean Type-I error and power
    # ----------------------------------------------------------------------
    print("\nBoundary-focused Monte Carlo (rho_OT = 0.7, varying D_target):")
    boundary = boundary_monte_carlo(
        rng,
        n_reps=500,
        n_boot=1000,  # smaller bootstrap to keep total runtime reasonable
        alpha=ALPHA,
    )
    type_I = boundary["null (D=0)"]
    power_at_05 = boundary["alt (D=0.05)"]
    power_at_10 = boundary["alt (D=0.10)"]

    # ----------------------------------------------------------------------
    # Spotnorm estimator validation (Section 4.2, spotnorm paragraph)
    # ----------------------------------------------------------------------
    print("\nSpotnorm estimator validation (varying per-spot depth E[N]):")
    spotnorm_results = spotnorm_monte_carlo(
        rng,
        n_reps=20,
        n_spots=2000,
        G=50,
        mean_N_values=(100.0, 300.0, 1000.0, 3000.0, 10000.0),
        gene_indices=(0, 1, 5, 10),
    )

    # ----------------------------------------------------------------------
    # Plot
    # ----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 7.5))

    # Reference curves: diagonal y=x and parabola y=x^2.
    xs = np.linspace(0.0, 1.0, 200)
    ax.plot(
        xs, xs, color="#1f77b4", linewidth=1.5, label=r"$y = x$ (perfect prediction)"
    )
    ax.plot(
        xs,
        xs**2,
        color="#d62728",
        linewidth=1.5,
        label=r"$y = x^2$ (prediction = experiment)",
    )
    ax.fill_between(xs, xs**2, xs, color="#d62728", alpha=0.06)

    # Bootstrap CIs as small rectangles, colored by whether the test rejects.
    rects, colors = [], []
    for g in range(N_GENES):
        x_lo, x_hi = ci_lo["rho_OT"][g], ci_hi["rho_OT"][g]
        y_lo, y_hi = ci_lo["rho_PO"][g], ci_hi["rho_PO"][g]
        rects.append(Rectangle((x_lo, y_lo), x_hi - x_lo, y_hi - y_lo))
        colors.append("#2ca02c" if rejected[g] else "#7f7f7f")
    pc = PatchCollection(
        rects, facecolor=colors, edgecolor=colors, alpha=0.25, linewidths=0.6
    )
    ax.add_collection(pc)

    # Point estimates on top.
    ax.scatter(
        est["rho_OT"][rejected],
        est["rho_PO"][rejected],
        s=14,
        color="#2ca02c",
        edgecolor="black",
        linewidth=0.3,
        label=f"reject $H_0$: prediction $>$ experiment ($n={int(rejected.sum())}$)",
        zorder=3,
    )
    ax.scatter(
        est["rho_OT"][~rejected],
        est["rho_PO"][~rejected],
        s=14,
        color="#7f7f7f",
        edgecolor="black",
        linewidth=0.3,
        label=f"do not reject ($n={int((~rejected).sum())}$)",
        zorder=3,
    )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"$\widehat{\mathrm{Corr}}(O,T)$  (Poisson plug-in)")
    ax.set_ylabel(r"$\widehat{\mathrm{Corr}}(P,O)$  (sample Pearson)")
    ax.set_title(
        f"Simulation: {N_GENES} genes, {N_SPOTS} spots/gene, "
        f"{N_BOOT} bootstrap resamples per gene"
    )

    # Annotation box with the boundary Monte Carlo numbers.
    ax.text(
        0.99,
        0.02,
        f"Boundary Monte Carlo at $\\mathrm{{Corr}}(O,T)=0.7$:\n"
        f"  Type-I error at $D=0$:  {type_I:.3f}\n"
        f"  Power at $D=0.05$:       {power_at_05:.3f}\n"
        f"  Power at $D=0.10$:       {power_at_10:.3f}\n"
        f"  (target $\\alpha={ALPHA}$)",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        bbox=dict(
            boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.95
        ),
    )

    ax.legend(loc="upper left", fontsize=9, framealpha=0.95)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    fig.tight_layout()
    figdir = (
        Path(__file__).resolve().parents[1] / "outputs" / "recomputed" / "figures"
    )  # Figure 2 of the paper
    out_pdf = str(figdir / "simulation_results.pdf")
    out_png = str(figdir / "simulation_results.png")
    Path(out_pdf).parent.mkdir(parents=True, exist_ok=True)
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    fig.savefig(out_png, dpi=150)
    print(f"\nFigure saved to {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
