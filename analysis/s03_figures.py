"""Step 3: figures (response to q, heatmaps of rho with p, FDR effect, raw vs partial)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from config import *
from s01_match import load_bio

def save(fig, name):
    fig.tight_layout(); fig.savefig(FIGURES / name, dpi=200); plt.close(fig)

def fig_response(bio):
    V = ["sum moment r", "sum moment l / sum moment r", "mean power r", "Com x", "Com y", "Com z", "sum moment l", "mean power l"]
    fig, ax = plt.subplots(2, 4, figsize=(13, 6))
    for a, v in zip(ax.flat, V):
        for c, mk in zip("ABC", "os^"):
            s = bio[bio.config == c]; a.plot(s.massRatio, s[v], marker=mk, lw=.8, ms=4, label=f"config {c}")
        a.set_title(v, fontsize=9); a.set_xlabel("q_body"); a.grid(alpha=.3)
    ax[0, 0].legend(fontsize=7); fig.suptitle("Biomechanical variables vs imposed mass ratio q_body")
    save(fig, "F01_bio_vs_q.png")

def fig_heatmap(R, level, title, name):
    rc, pc, qc = f"{level}_rho", f"{level}_rho_p", f"{level}_rho_q"
    Rm, Pm, Qm = (R.pivot(index="star", columns="bio", values=c) for c in (rc, pc, qc))
    cols = Rm.abs().mean().fillna(-1).sort_values(ascending=False).index
    rows = pd.DataFrame({"r": Rm.abs().max(axis=1), "p": -Pm.min(axis=1)}).sort_values(["r", "p"], ascending=False).index
    Rm, Pm, Qm = Rm.loc[rows, cols], Pm.loc[rows, cols], Qm.loc[rows, cols]
    fig, ax = plt.subplots(figsize=(13, 15)); cmap = plt.get_cmap("RdBu_r").copy(); cmap.set_bad("#d9d9d9")
    im = ax.imshow(np.ma.masked_invalid(Rm.values), cmap=cmap, norm=TwoSlopeNorm(0, -1, 1), aspect="auto")
    for i in range(Rm.shape[0]):
        for j in range(Rm.shape[1]):
            r, p, q = Rm.iat[i, j], Pm.iat[i, j], Qm.iat[i, j]
            if np.isnan(r): ax.text(j, i, "null", ha="center", va="center", fontsize=7, color="#777"); continue
            sig = q < ALPHA; col = "white" if abs(r) > .65 else "black"
            ax.text(j, i - .17, f"{r:+.2f}{'*' if sig else ''}", ha="center", va="center", fontsize=9, color=col, fontweight="bold" if sig else "normal")
            ax.text(j, i + .22, "p<0.001" if p < 1e-3 else f"p={p:.3f}", ha="center", va="center", fontsize=7.5, color=col)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=35, ha="right"); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.set_title(f"{title}\n* = BH-FDR q < 0.05 ({int((Qm < ALPHA).sum().sum())} pairs); grey = design-null")
    fig.colorbar(im, ax=ax, fraction=.035, pad=.02).set_label("Spearman rho"); save(fig, name)

def fig_fdr(RT, RP):
    fam = ["group_rho", "group_r", "star_rho", "star_r", "row_rho", "row_r", "partial_rho", "partial_r"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for a, (R, t) in zip(ax, [(RT, "tolerance 0.020"), (RP, "primary 30")]):
        x = np.arange(len(fam))
        a.bar(x - .2, [(R[f + "_p"] < ALPHA).sum() for f in fam], .4, label="p < 0.05", color="#9ecae1")
        a.bar(x + .2, [(R[f + "_q"] < ALPHA).sum() for f in fam], .4, label="q < 0.05 (BH-FDR)", color="#08519c")
        a.set_xticks(x); a.set_xticklabels([f.replace("_", "\n") for f in fam], fontsize=8); a.set_title(t); a.grid(axis="y", alpha=.3)
    ax[0].legend(); ax[0].set_ylabel("significant pairs"); save(fig, "F06_fdr_effect.png")

def fig_partial(RT, RP):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for a, (R, t) in zip(ax, [(RT, "tolerance 0.020"), (RP, "primary 30")]):
        for c, col in zip("ABC", ["#d62728", "#ff7f0e", "#1f77b4"]):
            s = R[(R.coupling == c) & R.partial_rho.notna()]; a.scatter(s.row_rho, s.partial_rho, s=18, color=col, label=f"class {c}")
        a.axhline(0, color="grey", lw=.6); a.set_xlim(-1.05, 1.05); a.set_ylim(-1.05, 1.05)
        a.set_xlabel("raw Spearman rho (row level)"); a.set_ylabel("partial Spearman rho | q"); a.set_title(t); a.legend(fontsize=8); a.grid(alpha=.3)
    save(fig, "F08_raw_vs_partial.png")

if __name__ == "__main__":
    RT = pd.read_csv(RESULTS / "tests_tol0020.csv"); RP = pd.read_csv(RESULTS / "tests_primary30.csv")
    fig_response(load_bio())
    fig_heatmap(RT, "group", "Spearman rho with p - tolerance 0.020, group level (n = 10)", "F02_heatmap_tol_group.png")
    fig_heatmap(RT, "star", "Spearman rho with p - tolerance 0.020, star level (n = 146)", "F03_heatmap_tol_star.png")
    fig_heatmap(RP, "group", "Spearman rho with p - primary 30 systems, group level (n = 10)", "F04_heatmap_primary_group.png")
    fig_heatmap(RP, "star", "Spearman rho with p - primary 30 systems, system level (n = 30)", "F05_heatmap_primary_star.png")
    fig_fdr(RT, RP); fig_partial(RT, RP)
    print("figures saved to", FIGURES)
