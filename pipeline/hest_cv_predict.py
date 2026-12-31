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

"""HEST-Benchmark PRAD protocol with M-Optimus embeddings (fine-tuned predictor).

For each official patient split (data/hest_bench/PRAD/train_k.csv / test_k.csv):
  * training spots = all depth-filtered spots of the training patient's slides
  * features = spot-centred M-Optimus embeddings (1536-d) -> PCA(256) fit on training spots
  * ridge regression, one penalty per gene chosen by leave-one-slide-out CV
    within the training patient (grid 1e-1..1e5), then refit on all training spots
  * two targets: log(1 + O)  [log-count test]   and  O / N  [proportion test]
  * genes: M-Optimus output panel genes with mean count >= 0.5 on at least one test slide
Writes outputs/cv_ridge/{sid}_hest.npz for every test slide (same layout as cv_ridge_predict.py).
"""

import os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA

PROJECT = Path(
    os.environ.get("NG_ROOT", Path(__file__).resolve().parents[1])
)  # repository root (data/, outputs/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_pearson_log1p as rr, analysis

BENCH = PROJECT / "data" / "hest_bench" / "PRAD"
EMB = (
    PROJECT
    / "outputs"
    / f"m_optimus_spotcenter_emb{os.environ.get('MOPT_TAG', '_v15')}"
)
MOPT = PROJECT / "outputs" / f"m_optimus_spotcenter{os.environ.get('MOPT_TAG', '_v15')}"
OUT = PROJECT / "outputs" / "cv_ridge"
OUT.mkdir(parents=True, exist_ok=True)
ALPHAS = np.logspace(-1, 8, 19)
DEPTH = 0.1
MIN_COUNT = float(os.environ.get("MIN_COUNT", 0.5))
SUFFIX = "" if MIN_COUNT == 0.5 else f"_min{MIN_COUNT:g}"
TAG = "" if os.environ.get("GENESET") == "panel" else "_all"  # v2: all genes
MT = os.environ.get("MOPT_TAG", "_v15")

panel = None


def load(sid):
    global panel
    X, syms, ens, _ = rr.read_h5ad_counts(PROJECT / "data/hest/st" / f"{sid}.h5ad")
    keep = np.load(EMB / f"paper-spotcenter-{sid}" / f"{sid}_keep_mask.npy")
    X = X[keep].tocsc()
    N = np.asarray(X.sum(1)).ravel()
    dm = N >= DEPTH * np.median(N)
    E = rr.read_zarr3_array(
        EMB / f"paper-spotcenter-{sid}" / f"{sid}.zarr" / "outputs"
    ).astype(np.float32)
    if panel is None:
        panel = {
            analysis._strip_version(str(g))
            for g in rr.read_zarr3_array(
                MOPT / f"paper-spotcenter-{sid}" / f"{sid}.zarr" / "output_gene_names"
            )
        }
    ens_s = np.array([analysis._strip_version(e) for e in ens])
    return dict(X=X, N=N, dm=dm, E=E, ens=ens_s, keep=keep)


def stats(Z, Y):
    """Sufficient statistics of one slide for ridge with intercept."""
    return dict(
        n=len(Z), sz=Z.sum(0), sy=Y.sum(0), ZZ=Z.T @ Z, ZY=Z.T @ Y, yy=(Y * Y).sum(0)
    )


def add(sts):
    return {k: sum(st[k] for st in sts) for k in sts[0]}


def ridge_fit(T):
    """Centred ridge from training stats: returns eigen-decomposition pieces."""
    zb, yb = T["sz"] / T["n"], T["sy"] / T["n"]
    G = T["ZZ"] - T["n"] * np.outer(zb, zb)
    C = T["ZY"] - T["n"] * np.outer(zb, yb)
    lam, V = np.linalg.eigh(G)
    return zb, yb, lam, V, V.T @ C


def heldout_sse(fit, H_):
    """Per-gene SSE on a held-out slide, for every alpha, from stats only."""
    zb, yb, lam, V, M = fit
    n = H_["n"]
    ZZc = (
        H_["ZZ"]
        - np.outer(zb, H_["sz"])
        - np.outer(H_["sz"], zb)
        + n * np.outer(zb, zb)
    )
    ZYc = (
        H_["ZY"]
        - np.outer(zb, H_["sy"])
        - np.outer(H_["sz"], yb)
        + n * np.outer(zb, yb)
    )
    YYc = H_["yy"] - 2 * yb * H_["sy"] + n * yb**2
    A = V.T @ ZYc
    Hm = V.T @ ZZc @ V
    out = np.empty((len(ALPHAS), M.shape[1]))
    for j, al in enumerate(ALPHAS):
        DM = M / (lam + al)[:, None]
        out[j] = YYc - 2 * (A * DM).sum(0) + (DM * (Hm @ DM)).sum(0)
    return out


folds = sorted(int(p.stem.split("_")[1]) for p in BENCH.glob("train_*.csv"))
if len(sys.argv) > 1:
    folds = [int(a) for a in sys.argv[1:]]
for k in folds:
    tr = pd.read_csv(BENCH / f"train_{k}.csv").sample_id.tolist()
    te = pd.read_csv(BENCH / f"test_{k}.csv").sample_id.tolist()
    t0 = time.time()
    D = {s: load(s) for s in tr + te}
    ens = D[tr[0]]["ens"]
    assert all(
        np.array_equal(D[s]["ens"], ens) for s in D
    ), "gene order differs between slides"
    inpanel = np.ones(len(ens), bool) if TAG else np.isin(ens, list(panel))
    test_ok = np.zeros(len(ens), bool)
    for s in te:
        d = D[s]
        test_ok |= np.asarray(d["X"][d["dm"]].mean(0)).ravel() >= MIN_COUNT
    gi = np.where(inpanel & test_ok)[0]

    def targets(d):
        O = np.asarray(d["X"][d["dm"]][:, gi].todense(), dtype=np.float64)
        return {"log": np.log1p(O), "prop": O / d["N"][d["dm"]][:, None]}

    pca = PCA(n_components=256, random_state=0).fit(
        np.concatenate([D[s]["E"][D[s]["dm"]] for s in tr])
    )
    ntr = sum(int(D[s]["dm"].sum()) for s in tr)
    print(
        f"fold {k}: train {len(tr)} slides / {ntr:,} spots, test {len(te)} slides; genes {len(gi):,}; "
        f"PCA var explained {pca.explained_variance_ratio_.sum():.2f}",
        flush=True,
    )
    ST = {"log": [], "prop": []}
    for s in tr:
        Z = pca.transform(D[s]["E"][D[s]["dm"]]).astype(np.float64)
        Y = targets(D[s])
        for name in ST:
            ST[name].append(stats(Z, Y[name]))
    W = {}
    for name in ("log", "prop"):
        tot = add(ST[name])
        sse = 0
        for h in range(len(tr)):  # leave-one-slide-out alpha selection
            Th = {kk: tot[kk] - ST[name][h][kk] for kk in tot}
            sse = sse + heldout_sse(ridge_fit(Th), ST[name][h])
        best = ALPHAS[sse.argmin(0)]
        zb, yb, lam, V, M = ridge_fit(tot)
        W[name] = (zb, yb, V @ (M / (lam[:, None] + best[None, :])))
        print(
            f"  {name}: alpha median {np.median(best):.0f}, at grid edge {np.mean((best==ALPHAS[0])|(best==ALPHAS[-1])):.0%}",
            flush=True,
        )
    for s_ in te:
        d = D[s_]
        Zte = pca.transform(d["E"][d["dm"]]).astype(np.float64)
        Ylog = targets(d)["log"]
        out = {}
        for name in ("log", "prop"):
            zb, yb, coef = W[name]
            P = (Zte - zb) @ coef + yb
            full = np.full((len(d["dm"]), len(gi)), np.nan, np.float32)
            full[d["dm"]] = P
            out[f"P_{name}"] = full
        np.savez_compressed(
            OUT / f"{s_}_hest{SUFFIX}{TAG}{MT}.npz",
            P_log=out["P_log"],
            P_prop=out["P_prop"],
            gene_ids=ens[gi],
            depth_mask=d["dm"],
            fold=k,
        )
        mc = np.asarray(d["X"][d["dm"]].mean(0)).ravel()[gi]
        sel = mc >= MIN_COUNT
        Pl = out["P_log"][d["dm"]][:, sel].astype(np.float64)
        Yl = Ylog[:, sel].copy()
        Pl -= Pl.mean(0)
        Yl -= Yl.mean(0)
        r = (Pl * Yl).sum(0) / np.sqrt((Pl**2).sum(0) * (Yl**2).sum(0) + 1e-30)
        print(
            f"  test {s_}: {sel.sum():,} genes, Pearson(P_log, log1p O) median {np.median(r):.3f}, p90 {np.quantile(r,.9):.3f}",
            flush=True,
        )
    print(f"  fold {k} done in {time.time()-t0:.0f}s", flush=True)
