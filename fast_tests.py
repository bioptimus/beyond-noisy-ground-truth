"""Vectorised version of the per-gene tests (all genes at once per bootstrap draw).

For each slide and each predictor (zeroshot = M-Optimus output; finetuned =
HEST-protocol ridge on M-Optimus embeddings, outputs/cv_ridge/{sid}_hest.npz):
  proportion scale: Pearson(O/N, P)        vs spotnorm plug-in
  log-count scale : Pearson(log(1+O), P)   vs exact-Poisson log1p plug-in
D = rho_PO - rho_OT^2, pairs bootstrap over spots, one-sided p = P*(D* <= 0),
BH at 5% per slide. Same estimators as analysis.py; spot depth filter 0.1 x median;
genes = M-Optimus panel genes with mean count >= 0.5 on the slide.

Usage: python fast_tests.py MEND140 MEND141 ...   (N_BOOT env var, default 1000)
Writes outputs/results_hest_prad/per_gene_results_{sid}_{metric}_{predictor}.csv + summary json.
"""
import os, sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import gammaincinv
from statsmodels.stats.multitest import multipletests

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))
import rerun_pearson_log1p as rr, analysis

MOPT = PROJECT / "outputs" / "m_optimus_spotcenter"; CV = PROJECT / "outputs" / "cv_ridge"
OUT = None
N_BOOT = int(os.environ.get("N_BOOT", 1000)); DEPTH = 0.1; MIN_COUNT = float(os.environ.get("MIN_COUNT", 0.5))
SUFFIX = "" if MIN_COUNT == 0.5 else f"_min{MIN_COUNT:g}"
ONLY_FT = bool(os.environ.get("ONLY_FINETUNED"))
TAG = "_all" if os.environ.get("GENESET") == "all" else ""
PRED = os.environ.get("PRED", "hest")  # hest (cross-patient) or block (within-slide)
OUT = PROJECT / "outputs" / (f"results_hest_prad{SUFFIX}{TAG}" if PRED == "hest" else f"results_within{SUFFIX}{TAG}"); OUT.mkdir(parents=True, exist_ok=True)
QS = (np.arange(64) + 0.5) / 64
T_START = time.time(); BUDGET = float(os.environ.get("BUDGET_S", 1e9))

def corr_cols(A, B):
    A = A - A.mean(0); B = B - B.mean(0)
    sa, sb = (A * A).sum(0), (B * B).sum(0)
    ok = (sa > 0) & (sb > 0)
    r = np.zeros(A.shape[1]); r[ok] = (A[:, ok] * B[:, ok]).sum(0) / np.sqrt(sa[ok] * sb[ok])
    return np.nan_to_num(r)

def spotnorm(t, N):
    var = t.var(0, ddof=1); valid = N >= 2
    binv = (t[valid] * (1 - t[valid]) / (N[valid, None] - 1)).mean(0)
    sig = var - binv; ok = (var > 0) & (sig > 0) & (valid.sum() >= 2)
    r = np.zeros(t.shape[1]); r[ok] = np.sqrt(sig[ok] / var[ok]); return r

def rho_Yg(O):
    Y = np.log1p(O); vY = Y.var(0, ddof=1); mu = O.mean(0); s2 = O.var(0, ddof=1)
    Ev = analysis._v_table_lookup(mu)
    od = (s2 > mu) & (mu > 0)
    if od.any():
        r = mu[od]**2 / (s2[od] - mu[od])
        T = (mu[od] / r)[:, None] * gammaincinv(r[:, None], QS[None, :])
        Ev[od] = analysis._v_table_lookup(T).mean(1)
    sig = vY - Ev; ok = (vY > 0) & (mu > 0) & (sig > 0)
    out = np.zeros(O.shape[1]); out[ok] = np.sqrt(sig[ok] / vY[ok]); return out

def stats(O, N, P):
    """P: dict metric -> prediction matrix. Returns {metric: (rho_PO, rho_OT, D)}."""
    t = O / N[:, None]; res = {}
    xo = {"pearson_tilde": spotnorm(t, N), "pearson_log1p": rho_Yg(O)}
    for m, Pm in P.items():
        y = corr_cols(t if m == "pearson_tilde" else np.log1p(O), Pm)
        res[m] = (y, xo[m], y - xo[m]**2)
    return res

def run(sid):
    t0 = time.time()
    X, syms, ens, _ = rr.read_h5ad_counts(PROJECT / "data/hest/st" / f"{sid}.h5ad")
    keep = np.load(MOPT / f"paper-spotcenter-{sid}" / f"{sid}_keep_mask.npy"); X = X[keep].tocsc()
    N = np.asarray(X.sum(1)).ravel(); dm = N >= DEPTH * np.median(N)
    Z = MOPT / f"paper-spotcenter-{sid}" / f"{sid}.zarr"
    Pz = rr.read_zarr3_array(Z / "outputs"); pn = [analysis._strip_version(str(g)) for g in rr.read_zarr3_array(Z / "output_gene_names")]
    ens_s = np.array([analysis._strip_version(e) for e in ens]); pzi = {g: i for i, g in enumerate(pn)}
    mc = np.asarray(X[dm].mean(0)).ravel()
    gi = np.where((True if TAG else np.isin(ens_s, pn)) & (mc >= MIN_COUNT))[0]
    O = np.asarray(X[dm][:, gi].todense(), dtype=np.float64); Nd = N[dm].astype(np.float64)
    zs = None if ONLY_FT else Pz[dm][:, [pzi[e] for e in ens_s[gi]]].astype(np.float64)
    preds = {} if ONLY_FT else {"zeroshot": {"pearson_tilde": zs, "pearson_log1p": zs}}
    f = CV / (f"{sid}_hest{SUFFIX}{TAG}.npz" if PRED == "hest" else f"{sid}_block{TAG}.npz")
    if f.exists():
        z = np.load(f, allow_pickle=True); fi = {g: i for i, g in enumerate(map(str, z["gene_ids"]))}
        cols = [fi[e] for e in ens_s[gi]]
        preds["finetuned"] = {"pearson_log1p": z["P_log"][dm][:, cols].astype(np.float64),
                              "pearson_tilde": z["P_prop"][dm][:, cols].astype(np.float64)}
    point = {p: stats(O, Nd, P) for p, P in preds.items()}
    n = len(O); keys = [(p, m) for p in preds for m in preds[p]]
    BLOCK = int(os.environ.get("BLOCK", 100)); nblk = (N_BOOT + BLOCK - 1) // BLOCK
    part = OUT / f"partial_{sid}.npz"
    done = {}
    if part.exists():
        z = np.load(part)
        done = {int(k.split("_")[1]): {kk: z[f"{k}|{kk[0]}|{kk[1]}"] for kk in keys} for k in
                {f.split("|")[0] for f in z.files}}
    for bi in range(nblk):
        if bi in done:
            continue
        if time.time() - T_START > BUDGET:
            np.savez(part, **{f"blk_{b}|{k[0]}|{k[1]}": v for b, d in done.items() for k, v in d.items()})
            print(f"[{sid}] budget reached after {len(done)}/{nblk} blocks; rerun to resume", flush=True)
            sys.exit(3)
        rng = np.random.default_rng([20261111, bi]); nb = min(BLOCK, N_BOOT - bi * BLOCK)
        blk = {k: np.empty((nb, len(gi))) for k in keys}
        for b in range(nb):
            idx = rng.integers(0, n, n); Ob, Nb = O[idx], Nd[idx]
            t = Ob / Nb[:, None]; xo = {"pearson_tilde": spotnorm(t, Nb), "pearson_log1p": rho_Yg(Ob)}
            Yl = np.log1p(Ob)
            for (pp, m) in keys:
                y = corr_cols(t if m == "pearson_tilde" else Yl, preds[pp][m][idx])
                blk[(pp, m)][b] = y - xo[m]**2
        done[bi] = blk
    Dstar = {k: np.concatenate([done[b][k] for b in range(nblk)]) for k in keys}
    if part.exists():
        part.rename(part.with_name(part.name + ".used"))
    summ = []
    for (p, m), Ds in Dstar.items():
        y, x, D = point[p][m]
        pv = (Ds <= 0).mean(0); rej, q, _, _ = multipletests(pv, alpha=0.05, method="fdr_bh")
        xc = "rho_OT_spotnorm" if m == "pearson_tilde" else "rho_OT_log1p_exact"
        df = pd.DataFrame({"gene_id": ens_s[gi], "gene_symbol": syms[gi], "mean_count": mc[gi], f"rho_PO_{m}": y, xc: x,
                           "D_hat": D, "D_lo": np.quantile(Ds, .025, 0), "D_hi": np.quantile(Ds, .975, 0),
                           "p_one_sided": pv, "q_value": q, "reject_fdr_5pct": rej})
        df.to_csv(OUT / f"per_gene_results_{sid}_{m}_{p}.csv", index=False)
        clean = rej & (y <= x)
        s = dict(sample_id=sid, predictor=p, metric=m, n_spots=int(n), n_genes=int(len(gi)), n_reject=int(rej.sum()),
                 n_reject_below_diag=int(clean.sum()), pct_reject_below_diag=float(100 * clean.mean()),
                 median_rho_OT=float(np.median(x)), median_rho_PO=float(np.median(y)), median_D=float(np.median(D)),
                 frac_y_gt_x=float((y > x).mean()))
        (OUT / f"summary_{sid}_{m}_{p}.json").write_text(json.dumps(s)); summ.append(s)
    print(f"[{sid}] {n:,} spots, {len(gi):,} genes, {N_BOOT} boots, {time.time()-t0:.0f}s: " +
          "; ".join(f"{s['predictor']}/{s['metric'].split('_')[1]} {s['n_reject_below_diag']}" for s in summ), flush=True)

if __name__ == "__main__":
    for sid in sys.argv[1:]:
        if os.environ.get("SKIP_DONE") and (OUT / f"summary_{sid}_pearson_log1p_finetuned.json").exists():
            continue
        run(sid)
