"""Count-splitting validation of the prediction-vs-observation test (HEST PRAD, cross-patient).

Each observed count is split binomially: O1 ~ Bin(O, 1/2), O2 = O - O1. Under the Poisson
model O1 and O2 are independent noisy measurements of the same truth. The test is run on
O1 alone (as if the slide had been sequenced at half depth), with the cross-patient
fine-tuned prediction P. O2 is then used as an independent check that needs no plug-in:
for a transform h (proportion or log1p),
    corr(P, h(O2)) > corr(h(O1), h(O2))   <=>   corr(P, T) > corr(h(O1), T)
when P and h(O1) are each conditionally independent of h(O2) given T. A gene the test
rejects on O1 should pass this held-out check. Spot-level technical noise shared by both
halves raises corr(h(O1), h(O2)) and so makes the held-out check conservative.

Spots and genes are those of the main analysis (depth filter, mean count >= 0.5 on the
full data). Usage: python csplit_tests.py SID ...   (N_BOOT, BUDGET_S env vars)
"""
import os, sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
from statsmodels.stats.multitest import multipletests
P_ = Path(__file__).resolve().parent
sys.path.insert(0, str(P_))
import rerun_pearson_log1p as rr, analysis
from fast_tests import corr_cols, spotnorm, rho_Yg

TAG = "_all" if os.environ.get("GENESET") == "all" else ""
MOPT = P_ / "outputs/m_optimus_spotcenter"; CV = P_ / "outputs/cv_ridge"; REF = P_ / f"outputs/results_hest_prad{TAG}"
OUT = P_ / f"outputs/results_csplit{TAG}"; OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 1000)); BUDGET = float(os.environ.get("BUDGET_S", 1e9)); T0 = time.time()
METRICS = {"pearson_tilde": "P_prop", "pearson_log1p": "P_log"}

def run(sid):
    X, syms, ens, _ = rr.read_h5ad_counts(P_ / "data/hest/st" / f"{sid}.h5ad")
    keep = np.load(MOPT / f"paper-spotcenter-{sid}" / f"{sid}_keep_mask.npy"); X = X[keep].tocsr()
    N = np.asarray(X.sum(1)).ravel(); dm = N >= 0.1 * np.median(N)
    X = X[dm].tocsr()
    rng = np.random.default_rng([20261210, int(sid[4:])])
    X1 = X.copy(); X1.data = rng.binomial(X.data.astype(np.int64), 0.5).astype(np.float64)
    X2 = X.copy(); X2.data = X.data - X1.data
    N1 = np.asarray(X1.sum(1)).ravel(); N2 = np.asarray(X2.sum(1)).ravel()
    ok = (N1 > 0) & (N2 > 0)
    ens_s = np.array([analysis._strip_version(e) for e in ens]); col = {g: i for i, g in enumerate(ens_s)}
    ref = pd.read_csv(REF / f"per_gene_results_{sid}_pearson_log1p_finetuned.csv")
    gi = [col[g] for g in ref.gene_id]
    X1c, X2c = X1.tocsc(), X2.tocsc()
    O1 = np.asarray(X1c[:, gi].todense())[ok]; O2 = np.asarray(X2c[:, gi].todense())[ok]; N1, N2 = N1[ok], N2[ok]
    z = np.load(CV / f"{sid}_hest{TAG}.npz", allow_pickle=True); fi = {g: i for i, g in enumerate(map(str, z["gene_ids"]))}
    cols = [fi[g] for g in ref.gene_id]
    P = {m: z[k][dm][:, cols][ok].astype(np.float64) for m, k in METRICS.items()}
    h = {"pearson_tilde": (O1 / N1[:, None], O2 / N2[:, None]), "pearson_log1p": (np.log1p(O1), np.log1p(O2))}
    xo = lambda Oa, Na: {"pearson_tilde": spotnorm(Oa / Na[:, None], Na), "pearson_log1p": rho_Yg(Oa)}
    x1 = xo(O1, N1)
    point = {m: (corr_cols(h[m][0], P[m]), x1[m]) for m in METRICS}
    n = len(O1)
    part = OUT / f"partial_{sid}.npz"; done = {}
    if part.exists():
        zz = np.load(part); done = {int(k.split("|")[0][4:]): None for k in zz.files}
        done = {b: {m: zz[f"blk_{b}|{m}"] for m in METRICS} for b in done}
    BLOCK = int(os.environ.get("BLOCK", 100)); nblk = (N_BOOT + BLOCK - 1) // BLOCK
    for bi in range(nblk):
        if bi in done: continue
        if time.time() - T0 > BUDGET:
            np.savez(part, **{f"blk_{b}|{m}": v for b, d in done.items() for m, v in d.items()})
            print(f"[{sid}] budget reached after {len(done)}/{nblk} blocks; rerun to resume", flush=True); sys.exit(3)
        r = np.random.default_rng([20261211, bi]); nb = min(BLOCK, N_BOOT - bi * BLOCK)
        blk = {m: np.empty((nb, len(gi))) for m in METRICS}
        for b in range(nb):
            idx = r.integers(0, n, n); Ob, Nb = O1[idx], N1[idx]; xb = xo(Ob, Nb)
            hb = {"pearson_tilde": Ob / Nb[:, None], "pearson_log1p": np.log1p(Ob)}
            for m in METRICS:
                blk[m][b] = corr_cols(hb[m], P[m][idx]) - xb[m] ** 2
        done[bi] = blk
    if part.exists(): part.rename(part.with_name(part.name + ".used"))
    summ = []
    for m in METRICS:
        y, x = point[m]; D = y - x ** 2
        Ds = np.concatenate([done[b][m] for b in range(nblk)])
        pv = (Ds <= 0).mean(0); rej, q, _, _ = multipletests(pv, alpha=0.05, method="fdr_bh")
        clean = rej & (y <= x)
        a = corr_cols(h[m][0], h[m][1]); bb = corr_cols(P[m], h[m][1])     # held-out check
        win = bb > a
        df = pd.DataFrame(dict(gene_id=ref.gene_id, gene_symbol=ref.gene_symbol, rho_PO_half=y, rho_OT_half=x, D_hat=D,
                               p_one_sided=pv, q_value=q, reject_fdr_5pct=rej, reject_below_diag=clean,
                               heldout_corr_O1_O2=a, heldout_corr_P_O2=bb, heldout_win=win))
        df.to_csv(OUT / f"per_gene_{sid}_{m}.csv", index=False)
        s = dict(sample_id=sid, metric=m, n_spots=int(n), n_genes=int(len(gi)), n_reject_half=int(clean.sum()),
                 heldout_win_among_rejected=float(win[clean].mean()) if clean.any() else np.nan,
                 heldout_win_among_not_rejected=float(win[~rej].mean()),
                 heldout_margin_rejected=float((bb - a)[clean].mean()) if clean.any() else np.nan)
        (OUT / f"summary_{sid}_{m}.json").write_text(json.dumps(s)); summ.append(s)
    print(f"[{sid}] {n} spots, {len(gi)} genes: " + "; ".join(
        f"{s['metric'].split('_')[1]}: {s['n_reject_half']} rejected at half depth, held-out win {s['heldout_win_among_rejected']:.2f} (vs {s['heldout_win_among_not_rejected']:.2f} for non-rejected)"
        for s in summ), flush=True)

if __name__ == "__main__":
    for sid in sys.argv[1:]:
        if (OUT / f"summary_{sid}_pearson_log1p.json").exists(): continue
        run(sid)
