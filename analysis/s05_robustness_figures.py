"""Step 5: figures for star variables across q groups, robustness analyses and IK error."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *
from s03_figures import save

def fig_star_groups():
    M = pd.read_csv(PROCESSED / "matched_tol0020.csv"); T = pd.read_csv(RESULTS / "tests_tol0020.csv")
    G = M.groupby("massRatio")[STAR_VARS].mean()
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.5))
    for a, v in zip(ax.flat, ["R_L1/a", "m2/Msun", "f2=R2/R_L2", "logT2", "e", "P(day)"]):
        r = T[(T.bio == "massRatio") & (T.star == v)].iloc[0]
        a.plot(G.index, G[v], "o-", color="#08519c"); a.grid(alpha=.3); a.set_xlabel("q group")
        a.set_title(f"{v}: rho = {r.group_rho:+.2f}, q_FDR = {r.group_rho_q:.3g}", fontsize=9)
    fig.suptitle("Group means of star variables across the 10 q groups (tolerance 0.020)"); save(fig, "F09_star_vs_q_groups.png")

def fig_tolerance():
    S = pd.read_csv(RESULTS / "robust_tolerance_sweep.csv"); tol = S.scenario.str[4:].astype(float)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for c, lab, mk in [("group_sig_spearman", "group, Spearman", "o-"), ("star_sig_spearman", "star, Spearman", "s-"),
                       ("group_sig_pearson", "group, Pearson", "o--"), ("star_sig_pearson", "star, Pearson", "s--")]:
        ax[0].plot(tol, S[c], mk, label=lab)
    ax[0].axvline(TOL, color="r", ls=":"); ax[0].set_xlabel("tolerance"); ax[0].set_ylabel("FDR-significant pairs"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].plot(tol, S.unique_stars, "o-", color="g"); ax[1].set_ylabel("unique stars", color="g"); a2 = ax[1].twinx()
    a2.plot(tol, S.ks_p_q, "^-", color="purple"); a2.axhline(.05, color="purple", ls=":"); a2.set_ylabel("KS p of q vs exact match", color="purple")
    ax[1].axvline(TOL, color="r", ls=":"); ax[1].set_xlabel("tolerance"); ax[1].grid(alpha=.3)
    fig.suptitle("Tolerance sweep 0.00-0.10"); save(fig, "F10_tolerance_sweep.png")

def fig_null():
    N = pd.read_csv(RESULTS / "robust_random_null_300.csv"); S = pd.read_csv(RESULTS / "robust_tolerance_sweep.csv")
    obs = int(S.loc[S.scenario == "tol 0.02", "star_sig_pearson"].iloc[0])
    fig, ax = plt.subplots(figsize=(8, 4)); ax.hist(N.star_sig_pearson, bins=range(0, 85, 2), color="grey", label="random matching (300 reps)")
    ax.axvline(obs, color="r", lw=2, label=f"observed = {obs}"); ax.set_xlabel("star-level FDR-significant pairs (Pearson)"); ax.legend()
    ax.set_title("Random-matching null vs observed"); save(fig, "F11_random_null.png")

def fig_bootstrap():
    B = pd.read_csv(RESULTS / "robust_bootstrap_1000.csv")
    cl = B.star.map(lambda s: COUPLING.get(s, "C")); cl[B.bio.isin(DESIGN_NULL_BIO)] = "null"
    fig, ax = plt.subplots(figsize=(9, 4))
    for c, col in zip("ABC", ["#d62728", "#ff7f0e", "#1f77b4"]):
        ax.hist(B[cl == c].pct_boot_fdr_sig, bins=np.arange(0, 105, 5), alpha=.6, color=col, label=f"class {c}")
    ax.set_xlabel("% of 1,000 bootstrap resamples with FDR q < 0.05"); ax.set_ylabel("pairs"); ax.legend()
    ax.set_title("Bootstrap stability of star-level correlations"); save(fig, "F12_bootstrap.png")

def fig_loo_methods():
    L = pd.read_csv(RESULTS / "robust_leave_one_q_out.csv"); Mm = pd.read_csv(RESULTS / "robust_matching_methods.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.3)); x = np.arange(len(L))
    ax[0].bar(x - .2, L.group_sig_spearman, .4, label="Spearman"); ax[0].bar(x + .2, L.group_sig_pearson, .4, label="Pearson")
    ax[0].set_xticks(x); ax[0].set_xticklabels(L.dropped_q); ax[0].set_xlabel("q group removed"); ax[0].set_ylabel("group-level FDR-significant pairs (n = 9)"); ax[0].legend()
    ax[1].barh(Mm.scenario[::-1], Mm.group_sig_spearman[::-1], color="#74c476"); ax[1].set_xlabel("group-level FDR-significant pairs (Spearman)")
    fig.suptitle("Leave-one-q-group-out and alternative matching methods"); save(fig, "F13_loo_methods.png")

def fig_ik():
    I = pd.read_csv(RAW / "ik_error_per_marker_cm.csv").sort_values("mean_cm", ascending=False)
    fig, ax = plt.subplots(figsize=(13, 4)); ax.bar(I.marker, I.mean_cm, color="#9e9ac8", label="mean"); ax.plot(I.marker, I.max_cm, "k.", label="max")
    ax.axhline(2, color="g", ls="--", label="2 cm"); ax.axhline(4, color="r", ls="--", label="4 cm")
    ax.set_ylabel("marker error (cm)"); ax.tick_params(axis="x", rotation=90, labelsize=7); ax.legend(fontsize=8)
    ax.set_title("Inverse-kinematics marker error (Neck excluded from the final IK)"); save(fig, "F14_ik_error.png")

if __name__ == "__main__":
    fig_star_groups(); fig_tolerance(); fig_null(); fig_bootstrap(); fig_loo_methods(); fig_ik()
    print("robustness figures saved to", FIGURES)
