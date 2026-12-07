"""Step 4: robustness of the tolerance-0.020 result.
Counts of BH-FDR significant pairs are computed with Pearson r (as in the original validation report) and,
in addition, with Spearman rho (the main statistic).
  - tolerance sweep 0.00-0.10
  - bootstrap of stars (1,000 resamples, star level)
  - leave-one-q-level-out
  - alternative matching methods and a random-matching null (300 replicates)"""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from config import *
from s01_match import load_star, load_bio, match_tolerance
from s02_tests import bh_fdr
warnings.filterwarnings("ignore", message="All-NaN slice")

BIO = [v for v in BIO_VARS if v != "massRatio"]  # massRatio enters as the grouping variable
VARS = ["massRatio"] + BIO

def corr_matrix(df, method="pearson"):
    """r and two-sided p for every (VARS x STAR_VARS) pair, pairwise-complete."""
    R = np.full((len(VARS), len(STAR_VARS)), np.nan); P = R.copy()
    for i, b in enumerate(VARS):
        for j, s in enumerate(STAR_VARS):
            d = df[[b, s]].dropna(); x, y = d[b].values, d[s].values
            if len(x) > 3 and x.std() > 1e-9 * max(1e-300, abs(x).mean()) and y.std() > 1e-9 * max(1e-300, abs(y).mean()):
                if method == "spearman": x, y = stats.rankdata(x), stats.rankdata(y)
                r = np.corrcoef(x, y)[0, 1]; t = r * np.sqrt((len(x) - 2) / max(1e-300, 1 - r * r))
                R[i, j] = r; P[i, j] = 2 * stats.t.sf(abs(t), len(x) - 2)
    return R, P

def n_sig(df, method="pearson"):
    return int((bh_fdr(corr_matrix(df, method)[1].ravel()) < ALPHA).sum())

def star_level(D):
    return D.groupby(["massRatio", "star_id"], as_index=False)[list(dict.fromkeys(BIO + STAR_VARS))].mean()

def group_level(SL):
    return SL.groupby("massRatio").mean(numeric_only=True).reset_index()

def ks_q(D, D0):
    a = D.drop_duplicates(["massRatio", "star_id"]).q.dropna(); b = D0.drop_duplicates(["massRatio", "star_id"]).q.dropna()
    return stats.ks_2samp(b, a).pvalue

def summarize(name, D, D0):
    SL = star_level(D); G = group_level(SL)
    return dict(scenario=name, rows=len(D), unique_stars=D.star_id.nunique(), ks_p_q=ks_q(D, D0),
                star_sig_pearson=n_sig(SL), group_sig_pearson=n_sig(G),
                star_sig_spearman=n_sig(SL, "spearman"), group_sig_spearman=n_sig(G, "spearman"))

def pairs(assign, bio, star):
    return assign.merge(bio[["set", "config"] + BIO_VARS], on="set").merge(star[["star_id", "star_name"] + STAR_VARS], on="star_id")

if __name__ == "__main__":
    star, bio = load_star(), load_bio()
    D0 = match_tolerance(bio, star, 0.0); D = match_tolerance(bio, star, TOL)

    # 1. tolerance sweep
    TS = pd.DataFrame([summarize(f"tol {t:.2f}", match_tolerance(bio, star, t), D0) for t in np.round(np.arange(0, 0.101, 0.01), 2)])
    TS.to_csv(RESULTS / "robust_tolerance_sweep.csv", index=False)

    # 2. bootstrap of star-level units (Pearson, as in the validation report)
    rng = np.random.default_rng(20261121); SL = star_level(D)
    R0, P0 = corr_matrix(SL); Q0 = bh_fdr(P0.ravel()).reshape(P0.shape)
    X = SL[list(dict.fromkeys(BIO + STAR_VARS))].copy(); X["massRatio"] = SL["massRatio"]
    NB = 1000; Rs = np.zeros((NB,) + R0.shape); Sig = np.zeros_like(Rs, bool)
    for k in range(NB):
        r, p = corr_matrix(X.iloc[rng.integers(0, len(SL), len(SL))]); Rs[k] = r; Sig[k] = bh_fdr(p.ravel()).reshape(p.shape) < ALPHA
    lo, hi = np.nanpercentile(Rs, 2.5, axis=0), np.nanpercentile(Rs, 97.5, axis=0)
    BT = pd.DataFrame([dict(bio=b, star=s, r_star_level=R0[i, j], fdr_q=Q0[i, j], boot_ci_lo=lo[i, j], boot_ci_hi=hi[i, j],
                            ci_excludes_0=bool(np.isfinite(lo[i, j]) and (lo[i, j] > 0 or hi[i, j] < 0)),
                            pct_boot_fdr_sig=100 * Sig[:, i, j].mean())
                       for i, b in enumerate(VARS) for j, s in enumerate(STAR_VARS)])
    BT.to_csv(RESULTS / "robust_bootstrap_1000.csv", index=False)

    # 3. leave one q level out
    LO = []
    for lev in LEVELS:
        sub = SL[~np.isclose(SL.massRatio, lev)]
        LO.append(dict(dropped_q=lev, star_units=len(sub), star_sig_pearson=n_sig(sub), group_sig_pearson=n_sig(group_level(sub)),
                       star_sig_spearman=n_sig(sub, "spearman"), group_sig_spearman=n_sig(group_level(sub), "spearman")))
    pd.DataFrame(LO).to_csv(RESULTS / "robust_leave_one_q_out.csv", index=False)

    # 4. alternative matching methods
    s = star.copy(); B = bio
    rows = [summarize("proposed: tolerance 0.020", D, D0), summarize("exact (tolerance 0)", D0, D0)]
    s["qr"] = s.q.round(1).clip(0.1, 1.0); first = B.groupby("massRatio")["set"].first()
    A = pd.DataFrame({"star_id": s.star_id, "set": s.qr.map(lambda v: first[min(first.index, key=lambda x: abs(x - v))])})
    rows.append(summarize("thesis 3.7: q rounded to 1 decimal", pairs(A, B, s), D0))
    rep = []
    for lev, gB in B.groupby("massRatio"):
        near = s.iloc[(s.q - lev).abs().argsort()[:3]]
        rep += [dict(set=a, star_id=b) for a, b in zip(sorted(gB["set"], key=lambda x: int(x[3:])), near.star_id)]
    rows.append(summarize("3 nearest per level, one star per set", pairs(pd.DataFrame(rep), B, s), D0))
    qs = s[s.q.notna()].sort_values("q").reset_index(drop=True); grp = np.floor(np.arange(len(qs)) * 10 / len(qs)).astype(int)
    levs = sorted(B.massRatio.unique())
    ra = [dict(set=bs, star_id=sid) for gi, sid in zip(grp, qs.star_id) for bs in B[np.isclose(B.massRatio, levs[gi])]["set"]]
    rows.append(summarize("rank-based (10 equal q groups)", pairs(pd.DataFrame(ra), B, s), D0))
    k = int(round(D.drop_duplicates(["massRatio", "star_id"]).shape[0] / 10)); kn = []
    for lev, gB in B.groupby("massRatio"):
        near = s.iloc[(s.q - lev).abs().argsort()[:k]]
        kn += [dict(set=bs, star_id=sid) for bs in gB["set"] for sid in near.star_id]
    rows.append(summarize(f"k nearest (k = {k})", pairs(pd.DataFrame(kn), B, s), D0))
    pd.DataFrame(rows).to_csv(RESULTS / "robust_matching_methods.csv", index=False)

    # 5. random-matching null: same number of stars per level, stars drawn without regard to q
    rng = np.random.default_rng(7)
    cnt = D.drop_duplicates(["massRatio", "star_id"]).groupby("massRatio").size(); ids = s.star_id.values; RN = []
    for rep_i in range(300):
        ra = []
        for lev, n in cnt.items():
            pick = rng.choice(ids, n, replace=False)
            ra += [dict(set=bs, star_id=sid) for bs in B[np.isclose(B.massRatio, lev)]["set"] for sid in pick]
        RN.append(dict(rep=rep_i, star_sig_pearson=n_sig(star_level(pairs(pd.DataFrame(ra), B, s)))))
    RN = pd.DataFrame(RN); RN.to_csv(RESULTS / "robust_random_null_300.csv", index=False)
    obs = int(TS.loc[TS.scenario == "tol 0.02", "star_sig_pearson"].iloc[0])
    print(f"tolerance sweep done | bootstrap: {int(((BT.pct_boot_fdr_sig >= 95) & (BT.fdr_q < ALPHA)).sum())} pairs significant in >=95% of resamples"
          f" | random null: mean {RN.star_sig_pearson.mean():.2f} vs observed {obs}, empirical p = {(RN.star_sig_pearson >= obs).mean():.4f}")
