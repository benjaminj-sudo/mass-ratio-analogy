# Teaching binary-star physics through human rotation: a computationally evaluated mass-ratio analogy

**Interactive learning tool:** https://spin-binary.web.app (English/Thai, no installation or login)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/benjaminj-sudo/mass-ratio-analogy/blob/main/run_in_colab.ipynb)

Code, data and teaching resource for a computational framework that compares human biomechanics (OpenSim spinning
simulations with an imposed left/right mass ratio *q*<sub>body</sub>) with eclipsing binary stars
(mass ratio *q* = M2/M1), and tests whether the two domains are statistically related through *q*.

## Contents

```
data/raw/
  bio_30sets_v4_opensim.csv       30 OpenSim sets: 10 mass-ratio levels (0.1–1.0) x 3 hand-mass configurations
  star_295_mass_corrected.csv     295 eclipsing binaries (Terrell, Mukherjee & Wilson 1992),
                                  masses recomputed from Kepler's third law
analysis/
  config.py                       paths, variables, tolerance, alpha
  s01_match.py                    matching by mass ratio (tolerance 0.020; primary 30-system set)
  s02_tests.py                    Spearman/Pearson tests at group, star and row level,
                                  partial correlation controlling q, Benjamini–Hochberg FDR
  s03_figures.py                  main figures (F01-F08)
  s04_robustness.py               tolerance sweep, bootstrap (1,000), leave-one-q-out,
                                  alternative matching methods, random-matching null (300)
  s05_robustness_figures.py       robustness and IK figures (F09-F14)
  s06_equations_kmeans.py         regression equations for all 168 pairs (5-fold CV, one-SE rule),
                                  k-means clustering of the pairs (k = 3), Cluster 1 equations
                                  written as star variable = f(body variable) (F15-F16)
  s07_methods_figures.py          figures of the Methods section (fig_matching, fig_feature_redundancy)
data/raw/ik_error_*.csv           inverse-kinematics marker error (OpenCap -> OpenSim)
opensim/                          30 OpenSim models, setup files, IK motion, ID and Body Kinematics
                                  outputs, GUI script and variable extraction (see opensim/README.md)
run_all.py                        runs all steps and checks the key results
run_in_colab.ipynb                one-click run in Google Colab
results/                          created by run_all.py
docs/teaching_platform/index.html interactive bilingual (Thai/English) learning tool, also hosted at
                                  https://spin-binary.web.app: a spinning figure and a binary star pair driven
                                  by one mass-ratio slider, with the Cluster 1 equations, textbook formulas,
                                  a short quiz and references (single self-contained HTML file)
docs/teaching_platform/fig_learning_tool.png  screenshot of the tool (English, q = 0.3)
```

## How to reproduce

**Google Colab:** click the *Open in Colab* badge above, then *Runtime → Run all*.

**Local (Python ≥ 3.9):**
```bash
pip install -r requirements.txt
python run_all.py            # full analysis incl. robustness (about 5 min)
python run_all.py --quick    # main analysis only (under 1 min)
```
It first checks that the OpenSim outputs in `opensim/results/` reproduce the biomechanical data, and ends with `ALL CHECKS PASSED` when the results match those reported:

| Dataset | Related pairs (FDR q < 0.05 at group and star level) | Partial Spearman controlling q |
|---|---|---|
| Tolerance 0.020 (438 rows, 146 stars) | 56 (coupling A 28, B 14, C 14) | 0 |
| Primary 30 systems (90 rows) | 28 (all coupling A) | 0 |

Of the 56 related pairs (tolerance 0.020), 8 involve *q*<sub>body</sub> itself, so 48 can be tested with the partial
correlation; none remains significant with partial Spearman, while partial Pearson retains 18 (all coupling A),
consistent with non-linear dependence on *q*. Assigning q̂ = *q*<sub>body</sub> directly gives R² = 0.9986 over the 438 pairs.

Robustness (tolerance 0.020): 77 star-level Pearson pairs significant; the bootstrap 95% CI excludes 0 for 95 pairs;
none of 300 random-matching replicates reaches the observed count.

Equations and clustering (tolerance 0.020): k-means (k = 3) splits the 168 pairs into 28 / 49 / 91
(median pair-level grouped CV R²: 0.976 / −0.219 / −0.320; median |ρ|: 1.000 / 0.828 / 0.152).
Cluster 1 contains exactly the coupling-class A star variables (q, R_L1/a, R_L2/a, xL1/a) with every
mass-ratio-dependent body variable; these equations also predict individual systems
(grouped cross-validated R² 0.86–1.00), but their partial correlations controlling q are zero.

## Methods in brief

- **Biomechanical variables** (OpenSim 4.5, Rajagopal et al. 2016 model, inverse dynamics 3.9–5.5 s, 6 Hz low-pass):
  sum of absolute joint moments (left/right, 14 DOF), their ratio, mean mechanical power (left/right),
  whole-body centre of mass (Com x/y/z, time mean), imposed mass ratio.
- **Matching:** every star with |q<sub>star</sub> − q<sub>body</sub>| ≤ 0.020 (sensitivity set); the 3 stars
  nearest each target q, without repeats and excluding 3 anomalous catalogue entries (primary set).
- **Tests:** Spearman ρ (main) and Pearson r at the group level (mean per q level, n = 10, independent),
  star level and row level; partial correlation controlling q; BH-FDR within each test family, α = 0.05.
- **Coupling classes** of star variables: A = function of q only, B = q appears in the formula,
  C = not computed from q.
- **Equations:** linear, quadratic, reciprocal or hyperbolic functions chosen by 5-fold cross-validation
  on the 10 condition means (one-standard-error rule), checked on the 438 pairs by grouped 5-fold
  cross-validation; Roche quantities from a predicted q use the Eggleton (1983) formula and the exact L1 equation.

## Authors

- Benjamin Jintraruk ([ORCID 0009-0005-9463-0955](https://orcid.org/0009-0005-9463-0955)),
  Chiang Rai Rajabhat University and Princess Chulabhorn Science High School Chiang Rai, Thailand
- Suruswadee Nanglae ([ORCID 0009-0002-8168-2981](https://orcid.org/0009-0002-8168-2981)),
  Chiang Rai Rajabhat University, Thailand
- Farung Surina ([ORCID 0000-0002-9717-9806](https://orcid.org/0000-0002-9717-9806)), corresponding author
  (sc_farung@crru.ac.th), Chiang Rai Rajabhat University, Thailand

## Citation

If you use this code or data, please cite the associated article, Jintraruk B, Nanglae S and Surina F, *Teaching binary-star physics through
human rotation: a computationally evaluated mass-ratio analogy* (submitted to *Physics Education*), and this repository
(see `CITATION.cff`, or *Cite this repository* on the GitHub page).

## Licence

- **Code** (`analysis/`, `run_all.py`, `run_in_colab.ipynb`, `docs/teaching_platform/`): MIT licence, see `LICENSE`.
- **Data** (`data/`, and the models, motion and results in `opensim/`): CC BY 4.0, see `data/LICENSE`.
  The OpenSim models are derived from the Rajagopal et al. (2016) full-body model; please also cite it. The binary-star values are derived from
  Terrell, D., Mukherjee, J. D., & Wilson, R. E. (1992), *Binary Stars: A Pictorial Atlas*;
  please also cite the original catalogue.
