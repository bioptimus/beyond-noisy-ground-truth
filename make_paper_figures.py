"""Figures for the first version of the paper (results section), no zero-shot M-Optimus numbers.
  fig_prad_crosspatient.png  HEST PRAD, ridge on M-Optimus embeddings trained on the other patient
  fig_count_splitting.png    count-splitting validation of the test
  fig_within_slide.png       within-slide spatial-block cross-validation, 3 Visium slides
  fig_rhoOT_by_tech.png      observation quality by technology (no predictor involved)
  fig_spatial_MEND151.png    EPCAM and FOXA1 on MEND151: observed vs cross-patient prediction
Run from the project folder: python make_paper_figures.py
"""
import sys, glob, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parent
OUT = P / "outputs" / "paper_figures"; OUT.mkdir(parents=True, exist_ok=True)
R_PRAD = P / "outputs" / "results_hest_prad_all"; R_V2 = P / "outputs" / "results_spotcenter_v2"; R_CS = P / "outputs" / "results_csplit_all"; R_WI = P / "outputs" / "results_within_all"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight",
                     "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42})
GREY, FOCAL, EXCL, BLUE, ORANGE = "#c4c4c4", "#0f7b6c", "#555555", "#2a6fbb", "#e08a1e"
TECH_COL = {"Xenium": "#2a6fbb", "Xenium 5K": "#7a5bb5", "Visium": "#0f7b6c"}
SC = {"log": ("pearson_log1p", "rho_PO_pearson_log1p", "rho_OT_log1p_exact", "Log-count scale",
              r"$\widehat{\mathrm{Corr}}(Y,g(T))$, $Y=\log(1+O)$", r"$\widehat{\mathrm{Corr}}(P,Y)$"),
      "prop": ("pearson_tilde", "rho_PO_pearson_tilde", "rho_OT_spotnorm", "Proportion scale",
               r"$\widehat{\mathrm{Corr}}(\tilde O,\tilde T)$", r"$\widehat{\mathrm{Corr}}(P,\tilde O)$")}
meta = pd.read_csv(P / "data/hest_bench/PRAD/prad_samples.csv").set_index("sample_id")
PRAD = sorted(meta.index, key=lambda s: (meta.loc[s, "patient"], s))
xs = np.linspace(0, 1, 300)
def letter(ax, s, dx=-0.13, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")
def regime(ax, d, sc, title, s_bg=3, s_rej=5, legend=True):
    _, yc, xc, _, xl, yl = SC[sc]
    rej = d[d.reject_fdr_5pct]; ok = rej[rej[yc] <= rej[xc]]; bad = rej[rej[yc] > rej[xc]]; nr = d[~d.reject_fdr_5pct]
    ax.plot(xs, xs, color="#888888", lw=0.9); ax.plot(xs, xs**2, color="black", lw=1.0, ls="--")
    ax.scatter(nr[xc], nr[yc], s=s_bg, color=GREY, alpha=0.5, lw=0, rasterized=True)
    ax.scatter(ok[xc], ok[yc], s=s_rej, color=FOCAL, alpha=0.8, lw=0, rasterized=True)
    if len(bad):
        ax.scatter(bad[xc], bad[yc], s=s_rej + 6, facecolor="none", edgecolor=EXCL, lw=0.6, marker="D", rasterized=True)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.3, 1.02); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
    if legend:
        h = [Line2D([], [], ls="", marker="o", ms=4, color=FOCAL, label=f"prediction better ({len(ok):,}, {100*len(ok)/len(d):.1f}%)"),
             Line2D([], [], ls="", marker="o", ms=4, color=GREY, label=f"not rejected ({len(nr):,})")]
        long_ = False
        h += [Line2D([], [], color="#888888", lw=0.9, label=r"$y=x$ (perfect prediction)" if long_ else r"$y=x$"),
              Line2D([], [], color="black", lw=1.0, ls="--", label=r"$y=x^2$ (prediction = observation)" if long_ else r"$y=x^2$")]
        if len(bad): h.append(Line2D([], [], ls="", marker="D", ms=4, mfc="none", mec=EXCL, label=f"above $y=x$, excluded ({len(bad)})"))
        ax.legend(handles=h, loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.2)
    return len(ok), len(d)

# ---------- Fig 1: cross-patient PRAD ----------
fig = plt.figure(figsize=(7.2, 6.4)); gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.85], hspace=0.55, wspace=0.3)
for j, sc in enumerate(["log", "prop"]):
    ax = fig.add_subplot(gs[0, j])
    d = pd.concat([pd.read_csv(R_PRAD / f"per_gene_results_{s}_{SC[sc][0]}_finetuned.csv") for s in PRAD])
    k, n = regime(ax, d, sc, f"{SC[sc][3]}: 23 slides, {n_:,} (slide, gene) pairs".replace("n_:,", "") if False else f"{SC[sc][3]}: {len(d):,} (slide, gene) pairs")
    letter(ax, "ab"[j]); print(f"fig1 {sc}: {k}/{n}")
ax = fig.add_subplot(gs[1, :]); x = np.arange(len(PRAD)); w = 0.38
S = {sc: pd.concat([pd.DataFrame([json.load(open(R_PRAD / f"summary_{s}_{SC[sc][0]}_finetuned.json"))]) for s in PRAD]).set_index("sample_id").loc[PRAD] for sc in SC}
for k_, (sc, col) in enumerate([("log", BLUE), ("prop", ORANGE)]):
    ax.bar(x + (k_ - 0.5) * w, S[sc].pct_reject_below_diag, w, color=col, label=SC[sc][3])
split = (meta.loc[PRAD, "patient"] == meta.loc[PRAD[0], "patient"]).sum() - 0.5
ax.axvline(split, color="black", lw=0.6, ls=":")
ax.text(split / 2, 57, f"patient 1 (trained on patient 2)", ha="center", fontsize=7)
ax.text((split + len(PRAD) - 1) / 2, 57, "patient 2 (trained on patient 1)", ha="center", fontsize=7)
ax.set_ylim(0, 62); ax.set_xlim(-0.7, len(PRAD) - 0.3)
ax.set_xticks(x); ax.set_xticklabels(PRAD, rotation=60, ha="right"); ax.set_ylabel("Genes where prediction\nis better (%)")
ax.set_title("Per slide"); ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.86), fontsize=7)
letter(ax, "c", dx=-0.065)
fig.savefig(OUT / "fig_prad_crosspatient.png"); plt.close(fig)

# ---------- Fig 2: count splitting ----------
rows = []
for f in glob.glob(str(R_CS / "per_gene_*_pearson_*.csv")):
    d = pd.read_csv(f); d["sid"] = Path(f).name.split("per_gene_")[1].split("_pearson")[0]; d["sc"] = "log" if "log1p" in f else "prop"; rows.append(d)
C = pd.concat(rows)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.5))
ax = axes[0]; pos = 0; ticks = []; labs = []
rng = np.random.default_rng(0)
for sc, col in [("log", BLUE), ("prop", ORANGE)]:
    g = C[C.sc == sc]
    for grp, mask, alpha in [("flagged", g.reject_below_diag, 1.0), ("not\nflagged", ~g.reject_fdr_5pct, 0.45)]:
        sub = g[mask]; rate = sub.heldout_win.mean()
        ax.bar(pos, 100 * rate, 0.7, color=col, alpha=alpha)
        per = sub.groupby("sid").heldout_win.agg(["mean", "size"]); per = per[per["size"] >= 5]
        ax.scatter(pos + rng.uniform(-0.2, 0.2, len(per)), 100 * per["mean"], s=5, color="black", lw=0, zorder=3)
        ax.text(pos, 104, f"{100*rate:.0f}%", ha="center", fontsize=7)
        ticks.append(pos); labs.append(grp); pos += 1.15
    pos += 0.6
ax.set_xticks(ticks); ax.set_xticklabels(labs, fontsize=7); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("Prediction better on\nheld-out half (%)")
ax.text(0.575, -0.3, "log-count", transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color=BLUE)
ax.text(3.33, -0.3, "proportion", transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color=ORANGE)
ax.set_title("Flagged genes hold up on held-out counts", pad=8)
letter(ax, "a", dx=-0.28)
ax = axes[1]
full = {sc: sum(json.load(open(f))["n_reject_below_diag"] for f in glob.glob(str(R_PRAD / f"summary_*_{SC[sc][0]}_finetuned.json"))) for sc in SC}
half = {sc: int(C[C.sc == sc].reject_below_diag.sum()) for sc in SC}
ntot = int(C[C.sc == "log"].shape[0])
for k_, (sc, col) in enumerate([("log", BLUE), ("prop", ORANGE)]):
    for j, (lab, v, a) in enumerate([("full depth", full[sc], 0.45), ("half depth", half[sc], 1.0)]):
        xx = k_ * 2.6 + j; ax.bar(xx, 100 * v / ntot, 0.8, color=col, alpha=a)
        ax.text(xx, 100 * v / ntot + 0.5, f"{v:,}", ha="center", fontsize=7)
ax.set_xticks([0, 1, 2.6, 3.6]); ax.set_xticklabels(["full\ndepth", "half\ndepth"] * 2, fontsize=7)
ax.text(0.5, -0.3, "log-count", transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color=BLUE)
ax.text(3.1, -0.3, "proportion", transform=ax.get_xaxis_transform(), ha="center", fontsize=7, color=ORANGE)
ax.set_ylabel("Genes where prediction\nis better (%)"); ax.set_ylim(0, 26)
ax.set_title("Halving the depth adds wins", pad=8)
letter(ax, "b", dx=-0.28)
fig.savefig(OUT / "fig_count_splitting.png"); plt.close(fig)
for sc in SC:
    g = C[C.sc == sc]; print(f"fig2 {sc}: half-depth flags {half[sc]} (of {len(g)}) vs full {full[sc]}; held-out win flagged {g[g.reject_below_diag].heldout_win.mean():.4f}, not rejected {g[~g.reject_fdr_5pct].heldout_win.mean():.4f}; slides with >=1 half flag {(g.groupby('sid').reject_below_diag.sum()>0).sum()}")

# ---------- Fig 3: within-slide block CV ----------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), sharey=True, gridspec_kw=dict(wspace=0.12))
for j, (sid, lab) in enumerate([("BRCA10X", "Breast (10x Visium)"), ("ZEN36", "Rectum (ZEN36)"), ("MEND139", "Prostate (MEND139)")]):
    d = pd.read_csv(R_WI / f"per_gene_results_{sid}_pearson_log1p_finetuned.csv")
    k, n = regime(axes[j], d, "log", lab, s_bg=4, s_rej=6, legend=False)
    axes[j].text(0.03, 0.95, f"{k:,} of {n:,} genes\n({100*k/n:.0f}%) better", transform=axes[j].transAxes, va="top", fontsize=7, color=FOCAL)
    if j: axes[j].set_ylabel("")
    letter(axes[j], "abc"[j], dx=-0.2 if j == 0 else -0.08)
    print(f"fig3 {sid}: {k}/{n}")
axes[2].legend(handles=[Line2D([], [], color="#888888", lw=0.9, label=r"$y=x$"),
                        Line2D([], [], color="black", lw=1.0, ls="--", label=r"$y=x^2$")], loc="lower right", fontsize=7)
fig.savefig(OUT / "fig_within_slide.png"); plt.close(fig)

# ---------- Fig 5: spatial illustration ----------
sys.path.insert(0, str(P)); import rerun_pearson_log1p as rr, analysis, tifffile
from scipy.spatial import cKDTree
sid, genes = "MEND151", ["EPCAM", "FOXA1"]
X, syms, ens, xy = rr.read_h5ad_counts(P / "data/hest/st" / f"{sid}.h5ad")
keep = np.load(P / "outputs/m_optimus_spotcenter" / f"paper-spotcenter-{sid}" / f"{sid}_keep_mask.npy")
X = X[keep].tocsc(); xy = xy[keep]
N = np.asarray(X.sum(1)).ravel(); dm = N >= 0.1 * np.median(N)
z = np.load(P / "outputs/cv_ridge" / f"{sid}_hest_all.npz", allow_pickle=True); zi = {g: i for i, g in enumerate(map(str, z["gene_ids"]))}
t = tifffile.TiffFile(next((P / "data/hest/wsis").glob(f"{sid}.*"))); page = t.pages[3]; img = page.asarray()
f = t.pages[0].shape[1] / page.shape[1]; pts = xy[dm] / f
tree = cKDTree(xy[dm]); d1 = np.median(tree.query(xy[dm], k=2)[0][:, 1]); nb = tree.query_ball_point(xy[dm], r=1.2 * d1)
res = {s: pd.read_csv(R_PRAD / f"per_gene_results_{sid}_pearson_log1p_finetuned.csv").set_index("gene_symbol") for s in [0]}[0]
x0, x1 = pts[:, 0].min() - 30, pts[:, 0].max() + 30; y0, y1 = pts[:, 1].min() - 30, pts[:, 1].max() + 30
fig, axes = plt.subplots(len(genes), 4, figsize=(7.2, 3.9), gridspec_kw=dict(wspace=0.04, hspace=0.22))
for r_, g in enumerate(genes):
    gi = int(np.where(syms == g)[0][0]); e = analysis._strip_version(ens[gi])
    O = np.asarray(X[:, gi].todense()).ravel()[dm].astype(float); Y = np.log1p(O); Ys = np.array([Y[i].mean() for i in nb])
    Pg = z["P_log"][dm][:, zi[e]].astype(float)
    row = res.loc[g]
    panels = [(None, "H&E"), (Y, "Observed"), (Ys, "Observed, smoothed\nover adjacent spots"), (Pg, "Predicted from H&E\n(other patient)")]
    for c, (v, ttl) in enumerate(panels):
        ax = axes[r_, c]; ax.imshow(img, alpha=1.0 if v is None else 0.35); ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.set_axis_off()
        if v is not None:
            lo, hi = np.quantile(v, [0.01, 0.99]); ax.scatter(pts[:, 0], pts[:, 1], c=v, s=1.6, cmap="viridis", vmin=lo, vmax=hi, lw=0)
        if r_ == 0: ax.set_title(ttl, fontsize=8)
    axes[r_, 0].text(-0.08, 0.5, g, transform=axes[r_, 0].transAxes, rotation=90, va="center", ha="right", fontsize=9, fontstyle="italic")
    axes[r_, 3].text(1.02, 0.5, f"Corr(P,Y) = {row.rho_PO_pearson_log1p:.2f}\nCorr(Y,g(T)) = {row.rho_OT_log1p_exact:.2f}",
                     transform=axes[r_, 3].transAxes, va="center", fontsize=7)
    print(f"fig5 {g}: rho_PO {row.rho_PO_pearson_log1p:.3f} rho_OT {row.rho_OT_log1p_exact:.3f} reject {row.reject_fdr_5pct} mean count {O.mean():.2f} zeros {np.mean(O==0):.2f}")
fig.savefig(OUT / "fig_spatial_MEND151.png"); plt.close(fig)
print("saved to", OUT)
