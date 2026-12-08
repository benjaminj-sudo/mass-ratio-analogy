"""Run the whole analysis from raw data and check the key numbers reported in the thesis.
Usage:  python run_all.py            (main analysis, equations, k-means + robustness, about 5 minutes)
        python run_all.py --quick    (main analysis only, under 1 minute)"""
import subprocess, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
quick = "--quick" in sys.argv
steps = ["s01_match.py", "s02_tests.py", "s03_figures.py", "s06_equations_kmeans.py", "s07_methods_figures.py"] + ([] if quick else ["s04_robustness.py", "s05_robustness_figures.py"])
print("\n=== opensim/extract_variables.py ===", flush=True)
ext = subprocess.run([sys.executable, "extract_variables.py"], cwd=ROOT / "opensim", check=True, capture_output=True, text=True)
print(ext.stdout.strip())
for step in steps:
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, step], cwd=ROOT / "analysis", check=True)

R = ROOT / "results"
T = pd.read_csv(R / "tests_tol0020.csv"); P = pd.read_csv(R / "tests_primary30.csv")
checks = {
    "OpenSim outputs reproduce data/raw/bio_30sets_v4_opensim.csv": "OPENSIM EXTRACTION MATCHES" in ext.stdout,
    "tolerance 0.020: related pairs = 56": int(T.related.sum()) == 56,
    "tolerance 0.020: partial Spearman significant = 0": int((T.partial_rho_q < 0.05).sum()) == 0,
    "primary 30: related pairs = 28": int(P.related.sum()) == 28,
    "primary 30: partial Spearman significant = 0": int((P.partial_rho_q < 0.05).sum()) == 0,
}
E = pd.read_csv(R / "equations_all_pairs.csv")
checks.update({
    "k-means: cluster 1 has 28 pairs, all coupling class A": int((E.cluster == 1).sum()) == 28 and set(E[E.cluster == 1].coupling) == {"A"},
    "k-means: cluster sizes 28 / 49 / 91": E.cluster.value_counts().sort_index().tolist() == [28, 49, 91],
})
if not quick:
    S = pd.read_csv(R / "robust_tolerance_sweep.csv"); B = pd.read_csv(R / "robust_bootstrap_1000.csv")
    N = pd.read_csv(R / "robust_random_null_300.csv")
    obs = int(S.loc[S.scenario == "tol 0.02", "star_sig_pearson"].iloc[0])
    checks.update({
        "robustness: star-level Pearson significant at tol 0.02 = 77": obs == 77,
        "robustness: bootstrap CI excludes 0 for 95 pairs": int(B.ci_excludes_0.sum()) == 95,
        "robustness: no random-matching replicate reaches the observed count": int((N.star_sig_pearson >= obs).sum()) == 0,
    })
print("\n=== checks ===")
for k, ok in checks.items(): print(("PASS " if ok else "FAIL ") + k)
print("\nALL CHECKS PASSED" if all(checks.values()) else "\nSOME CHECKS FAILED")
