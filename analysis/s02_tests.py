"""Step 2: test every bio x star pair (216) at three levels + partial correlation controlling q, with BH-FDR.
Levels: group (mean per q level, n = 10, independent), star (mean per star), row (all matched rows, not independent)."""
import numpy as np
import pandas as pd
from scipy import stats
from config import *

def bh_fdr(p):
    """Benjamini-Hochberg (1995) adjusted p-values (q-values); NaN entries are skipped."""
    p = np.asarray(p, float); out = np.full(len(p), np.nan); m = ~np.isnan(p); pv = p[m]; n = len(pv)
    if n == 0: return out
    o = np.argsort(pv); r = pv[o] * n / np.arange(1, n + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]; q = np.empty(n); q[o] = np.minimum(r, 1); out[m] = q
    return out

def _constant(v):
    return np.std(v) <= 1e-9 * max(1e-300, np.abs(v).max())

def corr_both(x, y):
    if _constant(x) or _constant(y): return (np.nan,) * 4
    a = stats.pearsonr(x, y); b = stats.spearmanr(x, y)
    return a[0], a[1], b[0], b[1]

def partial_corr(x, y, z, rank=False):
    """Correlation of x and y after removing the linear effect of z (on ranks if rank=True)."""
    if rank: x, y, z = (stats.rankdata(v) for v in (x, y, z))
    Z = np.c_[np.ones(len(z)), z]
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]; ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    if rx.std() < 1e-9 * max(1, abs(x).max()) or ry.std() < 1e-9 * max(1, abs(y).max()): return np.nan, np.nan
    r = np.corrcoef(rx, ry)[0, 1]; n = len(x)
    t = r * np.sqrt((n - 3) / (1 - r * r)) if abs(r) < 1 else np.inf
    return r, 2 * stats.t.sf(abs(t), n - 3)

def coupling(b, s):
    if b in DESIGN_NULL_BIO: return "design-null"
    return COUPLING.get(s, "C")

def run_tests(L, group_col="massRatio", unit_col="star_id"):
    SL = L.groupby([group_col, unit_col], as_index=False)[BIO_VARS + STAR_VARS].mean()
    GL = L.groupby(group_col, as_index=False)[BIO_VARS + STAR_VARS].mean()
    rows = []
    for b in BIO_VARS:
        for s in STAR_VARS:
            cols = list(dict.fromkeys([b, s, group_col]))
            sub = L[cols].dropna(); x, y = sub[b].values, sub[s].values
            pr, pp, sr, sp = corr_both(x, y)
            if b == "massRatio": par = (np.nan,) * 4
            else: par = (*partial_corr(x, y, sub[group_col].values), *partial_corr(x, y, sub[group_col].values, True))
            s2 = SL[list(dict.fromkeys([b, s]))].dropna(); g2 = GL[list(dict.fromkeys([b, s]))].dropna()
            st = corr_both(s2[b].values, s2[s].values); gr = corr_both(g2[b].values, g2[s].values)
            rows.append(dict(bio=b, star=s, coupling=coupling(b, s), n_row=len(sub), n_star=len(s2), n_group=len(g2),
                             group_rho=gr[2], group_rho_p=gr[3], group_r=gr[0], group_r_p=gr[1],
                             star_rho=st[2], star_rho_p=st[3], star_r=st[0], star_r_p=st[1],
                             row_rho=sr, row_rho_p=sp, row_r=pr, row_r_p=pp,
                             partial_r=par[0], partial_r_p=par[1], partial_rho=par[2], partial_rho_p=par[3]))
    R = pd.DataFrame(rows)
    for c in [c for c in R.columns if c.endswith("_p")]:
        R[c[:-2] + "_q"] = bh_fdr(R[c])          # FDR within each test family (<= 216 tests)
    R["related"] = (R.group_rho_q < ALPHA) & (R.star_rho_q < ALPHA)   # main decision rule
    return R

def summary(R, name):
    fam = ["group_rho", "group_r", "star_rho", "star_r", "row_rho", "row_r", "partial_rho", "partial_r"]
    out = pd.DataFrame([dict(dataset=name, family=f, tested=int(R[f + "_p"].notna().sum()),
                             p_lt_005=int((R[f + "_p"] < ALPHA).sum()), q_lt_005=int((R[f + "_q"] < ALPHA).sum())) for f in fam])
    return out

if __name__ == "__main__":
    M = pd.read_csv(PROCESSED / "matched_tol0020.csv"); P = pd.read_csv(PROCESSED / "primary30_long_90rows.csv")
    RT = run_tests(M); RP = run_tests(P)
    RT.to_csv(RESULTS / "tests_tol0020.csv", index=False); RP.to_csv(RESULTS / "tests_primary30.csv", index=False)
    S = pd.concat([summary(RT, "tol0020"), summary(RP, "primary30")]); S.to_csv(RESULTS / "summary_counts.csv", index=False)
    for R, n in [(RT, "tolerance 0.020"), (RP, "primary 30")]:
        rel = R[R.related]
        print(f"{n}: related pairs = {len(rel)} (by coupling {rel.coupling.value_counts().to_dict()}), "
              f"partial Spearman significant = {(R.partial_rho_q < ALPHA).sum()}")
