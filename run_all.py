"""Run the whole analysis from raw data and check the key numbers reported in the thesis."""
import subprocess, sys
from pathlib import Path
import pandas as pd

A = Path(__file__).resolve().parent / "analysis"
for step in ["s01_match.py", "s02_tests.py", "s03_figures.py"]:
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, step], cwd=A, check=True)

R = Path(__file__).resolve().parent / "results"
T = pd.read_csv(R / "tests_tol0020.csv"); P = pd.read_csv(R / "tests_primary30.csv")
checks = {
    "tolerance 0.020: related pairs = 56": int(T.related.sum()) == 56,
    "tolerance 0.020: partial Spearman significant = 0": int((T.partial_rho_q < 0.05).sum()) == 0,
    "primary 30: related pairs = 28": int(P.related.sum()) == 28,
    "primary 30: partial Spearman significant = 0": int((P.partial_rho_q < 0.05).sum()) == 0,
}
print("\n=== checks ===")
for k, ok in checks.items(): print(("PASS " if ok else "FAIL ") + k)
print("\nALL CHECKS PASSED" if all(checks.values()) else "\nSOME CHECKS FAILED")
