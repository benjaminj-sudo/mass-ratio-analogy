"""Step 7: the two figures of the Materials and Methods section.
fig_matching.png            q of the 295 catalogue systems, +/- TOL windows with counts, primary-30 systems marked
fig_feature_redundancy.png  lower-triangular Spearman matrix of the biomechanical variables over the 30 simulations"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *
from s01_match import load_star, load_bio

def fig_matching():
    star = load_star(); P = pd.read_csv(PROCESSED / "primary30_stars.csv")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.hist(star.q.dropna(), bins=np.arange(0, 1.42, .01), color="#9fb3cf", edgecolor="white", lw=.3, label=f"catalogue systems (n = {star.q.notna().sum()})")
    top = ax.get_ylim()[1]
    for lev in LEVELS:
        n = int(((star.q - lev).abs().round(6) <= TOL).sum())
        ax.axvspan(lev - TOL, lev + TOL, color="#ff8a1f", alpha=.25, lw=0)
        ax.text(lev, top * 1.02, str(n), ha="center", va="bottom", fontsize=9)
    ax.scatter(P.q, np.full(len(P), -top * .06), marker="^", s=40, color="#c62828", clip_on=False, label="primary dataset (30 systems)")
    ax.axvspan(0, 0, color="#ff8a1f", alpha=.25, label=f"|q − q_target| ≤ {TOL}")
    ax.set_xlim(0, 1.42); ax.set_ylim(-top * .1, top * 1.12); ax.set_xlabel("catalogue mass ratio q"); ax.set_ylabel("number of systems")
    ax.legend(loc="upper right", fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(FIGURES / "fig_matching.png", dpi=200); plt.close(fig)

def fig_redundancy():
    b = load_bio(); V = BIO_VARS
    R = b[V].corr(method="spearman").values; n = len(V)
    fig, ax = plt.subplots(figsize=(7.5, 6.5)); M = np.where(np.tril(np.ones((n, n)), -1) == 1, R, np.nan)
    im = ax.imshow(M, cmap="RdBu", vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i):
            ax.text(j, i, f"{R[i, j]:+.2f}", ha="center", va="center", fontsize=8, color="white" if abs(R[i, j]) > .6 else "black")
    ax.set_xticks(range(n)); ax.set_xticklabels(V, rotation=40, ha="right", fontsize=8); ax.set_yticks(range(n)); ax.set_yticklabels(V, fontsize=8)
    fig.colorbar(im, ax=ax, label="Spearman ρ (30 simulations)"); fig.tight_layout(); fig.savefig(FIGURES / "fig_feature_redundancy.png", dpi=200); plt.close(fig)

if __name__ == "__main__":
    fig_matching(); fig_redundancy(); print("methods figures saved to", FIGURES)
