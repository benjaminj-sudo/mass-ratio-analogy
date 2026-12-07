"""Step 1: match OpenSim sets to binary stars by mass ratio.
Outputs data/processed/matched_tol0020.csv (all stars within TOL) and primary30.csv (3 nearest stars per q level)."""
import numpy as np
import pandas as pd
from config import *

def load_star():
    s = pd.read_csv(STAR_FILE).rename(columns={"id-wilsondb": "star_id", "star": "star_name"})
    for c in s.columns:
        if c not in ("star_name", "mode meaning"):
            s[c] = pd.to_numeric(s[c], errors="coerce")
    s["log J_orb"] = np.log10(s["J_orb (kg m2/s)"])
    s["log |E_orb|"] = np.log10(-s["E_orb (J)"].where(s["E_orb (J)"] < 0))
    return s

def load_bio():
    b = pd.read_csv(BIO_FILE)
    b["massRatio"] = b["ratio"].round(2)
    b["config"] = np.tile(["A", "B", "C"], len(b) // 3)
    return b

def match_tolerance(bio, star, tol=TOL):
    rows = []
    for _, r in bio.iterrows():
        m = star[(star.q - r.massRatio).abs().round(6) <= tol]
        for _, st in m.iterrows():
            rows.append({**{k: r[k] for k in ["set", "config"] + BIO_VARS}, **{k: st[k] for k in ["star_id", "star_name"] + STAR_VARS}})
    return pd.DataFrame(rows)

def match_primary(bio, star, k=3):
    pool = star[~star.star_id.isin(ANOMALOUS)].copy()
    chosen, sel = set(), []
    for lev in LEVELS:
        c = pool[~pool.star_id.isin(chosen)].assign(abs_dq=lambda d: (d.q - lev).abs()).sort_values(["abs_dq", "star_id"]).head(k)
        for rank, (_, r) in enumerate(c.iterrows(), 1):
            sel.append({"q_target": lev, "rank": rank, "star_id": int(r.star_id), "star_name": r.star_name, "delta_q": r.q - lev})
            chosen.add(r.star_id)
    S = pd.DataFrame(sel).merge(star[["star_id"] + STAR_VARS], on="star_id")
    # each selected star is paired with the 3 configurations of its q level -> 90 rows
    L = S.merge(bio[["set", "config"] + BIO_VARS], left_on=S.q_target.round(2), right_on="massRatio").drop(columns="key_0", errors="ignore")
    return S, L

if __name__ == "__main__":
    star, bio = load_star(), load_bio()
    M = match_tolerance(bio, star); M.to_csv(PROCESSED / "matched_tol0020.csv", index=False)
    S, L = match_primary(bio, star)
    S.to_csv(PROCESSED / "primary30_stars.csv", index=False); L.to_csv(PROCESSED / "primary30_long_90rows.csv", index=False)
    print(f"tolerance {TOL}: {len(M)} rows, {M.star_id.nunique()} stars | primary: {len(S)} systems, {len(L)} rows")
