"""Shared settings for the mass-ratio analogy analysis (data version v4: COM = time mean)."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
for p in (PROCESSED, RESULTS, FIGURES):
    p.mkdir(parents=True, exist_ok=True)

BIO_FILE = RAW / "bio_30sets_v4_opensim.csv"      # 30 OpenSim sets (10 q levels x 3 hand-mass configurations)
STAR_FILE = RAW / "star_295_mass_corrected.csv"   # Terrell-Mukherjee-Wilson (1992) catalogue, masses from Kepler's 3rd law

LEVELS = np.round(np.arange(0.1, 1.01, 0.1), 1)  # target mass ratios q_body
TOL = 0.020                                       # matching tolerance |q_star - q_body| <= TOL
ALPHA = 0.05                                      # significance level (p and BH-FDR q)

# stars with anomalous catalogue entries, excluded from the primary 30-system selection only
ANOMALOUS = {162: "999", 43: "44i Boo", 204: "FT Lup"}

BIO_VARS = ["sum moment l", "sum moment r", "sum moment l / sum moment r",
            "mean power l", "mean power r", "Com x", "Com y", "Com z", "massRatio"]
STAR_VARS = ["q", "R_L1/a", "R_L2/a", "xL1/a", "m2/Msun", "m1/Msun", "f1=R1/R_L1", "f2=R2/R_L2",
             "log J_orb", "log |E_orb|", "P(day)", "i", "e", "a/Rsun", "logT1", "logT2",
             "r1-average", "r2-average", "R1/Rsun", "R2/Rsun", "logL1/Lsun", "logL2/Lsun", "r1/a", "r2/a"]

# how each star variable is linked to q (A: function of q only, B: q in the formula, C: not computed from q)
COUPLING = {**{v: "A" for v in ["q", "R_L1/a", "R_L2/a", "xL1/a"]},
            **{v: "B" for v in ["m2/Msun", "m1/Msun", "f1=R1/R_L1", "f2=R2/R_L2", "log J_orb", "log |E_orb|"]}}
DESIGN_NULL_BIO = ["sum moment l", "mean power l"]  # constant across q by design (left side unchanged)
