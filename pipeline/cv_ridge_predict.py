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

"""Within-slide cross-validated predictor from M-Optimus tile embeddings.

For each slide: spot-centred M-Optimus embeddings (1536-d) -> PCA(256, fit on
the training fold) -> ridge regression (alpha per gene by efficient LOO on the
training fold), following the HEST-Benchmark recipe, but with folds made of
spots *within* the slide. Every spot gets an out-of-fold prediction.

Schemes:
  block  : slide cut into a 4x4 grid of contiguous blocks (quantile edges, so
           blocks hold similar spot counts), blocks shuffled into 5 folds;
           training spots within 1.5 spot pitches of any test spot are dropped
           (tiles of neighbouring spots overlap).
  random : 5 random folds of spots.

Two targets are fitted, matching the two test scales:
  P_log  : predicts log(1 + O)        (used with the log-count test)
  P_prop : predicts O / N             (used with the proportion-scale test)
Genes: those tested in the M-Optimus run (mapped to the M-Optimus output panel,
mean count >= 0.5 after the spot depth filter).

Usage: python cv_ridge_predict.py ZEN36 MEND139 BRCA10X
Writes outputs/cv_ridge/{sid}_{scheme}.npz
"""

import sys, time
import os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV

PROJECT = Path(
    os.environ.get("NG_ROOT", Path(__file__).resolve().parents[1])
)  # repository root (data/, outputs/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_pearson_log1p as rr, analysis

import os

MT = os.environ.get("MOPT_TAG", "_v15")
OUT = PROJECT / "outputs" / "cv_ridge"
OUT.mkdir(parents=True, exist_ok=True)
EMB = PROJECT / "outputs" / f"m_optimus_spotcenter_emb{MT}"
MOPT = PROJECT / "outputs" / f"m_optimus_spotcenter{MT}"
ALPHAS = np.logspace(-1, 5, 13)
K, GRID, SEED, MIN_COUNT, DEPTH = 5, 4, 20261111, 0.5, 0.1
import os

TAG = "" if os.environ.get("GENESET") == "panel" else "_all"  # v2: all genes
MT = os.environ.get("MOPT_TAG", "_v15")
SCHEMES = os.environ.get("SCHEMES", "block,random").split(",")


def folds_block(xy, rng):
    qx = np.quantile(xy[:, 0], np.linspace(0, 1, GRID + 1)[1:-1])
    qy = np.quantile(xy[:, 1], np.linspace(0, 1, GRID + 1)[1:-1])
    block = np.searchsorted(qx, xy[:, 0]) * GRID + np.searchsorted(qy, xy[:, 1])
    order = rng.permutation(GRID * GRID)
    fold_of_block = np.empty(GRID * GRID, int)
    fold_of_block[order] = np.arange(GRID * GRID) % K
    return fold_of_block[block]


def folds_random(n, rng):
    f = np.arange(n) % K
    rng.shuffle(f)
    return f


def run(sid):
    X, syms, ens, xy = rr.read_h5ad_counts(PROJECT / "data/hest/st" / f"{sid}.h5ad")
    keep = np.load(EMB / f"paper-spotcenter-{sid}" / f"{sid}_keep_mask.npy")
    X = X[keep].tocsc()
    xy = xy[keep]
    E = rr.read_zarr3_array(
        EMB / f"paper-spotcenter-{sid}" / f"{sid}.zarr" / "outputs"
    ).astype(np.float64)
    assert E.shape[0] == X.shape[0]
    N = np.asarray(X.sum(1)).ravel()
    dm = N >= DEPTH * np.median(N)
    pn = {
        analysis._strip_version(str(g))
        for g in rr.read_zarr3_array(
            MOPT / f"paper-spotcenter-{sid}" / f"{sid}.zarr" / "output_gene_names"
        )
    }
    ens_s = np.array([analysis._strip_version(e) for e in ens])
    mc = np.asarray(X[dm].mean(0)).ravel()
    gi = np.where((True if TAG else np.isin(ens_s, list(pn))) & (mc >= MIN_COUNT))[0]
    O = np.asarray(X[dm][:, gi].todense(), dtype=np.float64)
    Ylog = np.log1p(O)
    Yprop = O / N[dm][:, None]
    Ed, xyd = E[dm], xy[dm]
    pitch = np.median(cKDTree(xyd).query(xyd, k=2)[0][:, 1])
    print(
        f"[{sid}] spots {dm.sum():,} (of {len(dm):,} kept), genes {len(gi):,}, pitch {pitch:.0f} px"
    )
    for scheme in SCHEMES:
        rng = np.random.default_rng(SEED)
        f = folds_block(xyd, rng) if scheme == "block" else folds_random(len(xyd), rng)
        Plog = np.full_like(Ylog, np.nan)
        Pprop = np.full_like(Yprop, np.nan)
        ntrain = []
        alphas = []
        t0 = time.time()
        for k in range(K):
            te = f == k
            tr = ~te
            if scheme == "block":
                d, _ = cKDTree(xyd[te]).query(xyd[tr], k=1)
                tr_idx = np.where(tr)[0][d > 1.5 * pitch]
            else:
                tr_idx = np.where(tr)[0]
            ntrain.append(len(tr_idx))
            pca = PCA(n_components=256, random_state=0).fit(Ed[tr_idx])
            Ztr, Zte = pca.transform(Ed[tr_idx]), pca.transform(Ed[te])
            for Y, P in ((Ylog, Plog), (Yprop, Pprop)):
                m = RidgeCV(alphas=ALPHAS, alpha_per_target=True).fit(Ztr, Y[tr_idx])
                P[te] = m.predict(Zte)
                alphas.append(np.atleast_1d(m.alpha_))
        assert np.isfinite(Plog).all() and np.isfinite(Pprop).all()
        # write predictions over all kept spots (NaN where the depth filter drops the spot)
        full_log = np.full((len(dm), len(gi)), np.nan, np.float32)
        full_log[dm] = Plog
        full_prop = np.full((len(dm), len(gi)), np.nan, np.float32)
        full_prop[dm] = Pprop
        np.savez_compressed(
            OUT / f"{sid}_{scheme}{TAG}{MT}.npz",
            P_log=full_log,
            P_prop=full_prop,
            gene_ids=ens_s[gi],
            gene_symbols=syms[gi],
            fold=f,
            depth_mask=dm,
        )
        r = np.array(
            [np.corrcoef(Plog[:, j], Ylog[:, j])[0, 1] for j in range(len(gi))]
        )
        a = np.concatenate(alphas)
        print(
            f"  {scheme:6s}: train spots/fold {min(ntrain):,}-{max(ntrain):,}; "
            f"Pearson(P_log, log1p O) median {np.nanmedian(r):.3f}, p90 {np.nanquantile(r, .9):.3f}; "
            f"alpha median {np.median(a):.0f} (at grid edge: {np.mean((a == ALPHAS[0]) | (a == ALPHAS[-1])):.0%}); {time.time()-t0:.0f}s"
        )


if __name__ == "__main__":
    for sid in sys.argv[1:] or ["ZEN36", "MEND139", "BRCA10X"]:
        run(sid)
