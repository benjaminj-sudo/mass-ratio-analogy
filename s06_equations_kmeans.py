"""Step 6: regression equations for every pair, k-means clustering of the pairs, and the
Cluster 1 (C1) equations written as astrophysical variable = f(biomechanical variable).

Inputs : data/processed/matched_tol0020.csv, results/tests_tol0020.csv (from steps 1-2)
Outputs: results/equations_all_pairs.csv        168 pairs, bio = f(star), condition level, CV metrics, cluster
         results/kmeans_selection.csv           inertia and silhouette for k = 2..6
         results/equations_C1_star_from_bio.csv 28 C1 equations, star = f(bio) or two-step via q-hat
         results/figures/F15_kmeans_matrix.png  cluster of every star x bio pair
         results/figures/F16_kmeans_scatter.png features used for clustering
Method : candidate functions linear, quadratic, reciprocal (x > 0) and, for C1, hyperbolic y = 1/(c0 + c1 x);
         selected by 5-fold CV on the 10 condition means with the one-standard-error rule;
         the selected form is refitted to the 438 pairs and checked by GroupKFold(5) by q condition."""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.optimize import brentq
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from config import *

warnings.filterwarnings("ignore")
SEED = 42
STAR_TEX = {"q": r"$q$", "R_L1/a": r"$R_{L1}/a$", "R_L2/a": r"$R_{L2}/a$", "xL1/a": r"$x_{L1}/a$",
            "m1/Msun": r"$M_1$", "m2/Msun": r"$M_2$", "f1=R1/R_L1": r"$f_1$", "f2=R2/R_L2": r"$f_2$",
            "log J_orb": r"$\log J_{\rm orb}$", "log |E_orb|": r"$\log|E_{\rm orb}|$", "P(day)": r"$P$", "i": r"$i$",
            "e": r"$e$", "a/Rsun": r"$a$", "logT1": r"$\log T_1$", "logT2": r"$\log T_2$",
            "r1-average": r"$r_{1,\rm avg}$", "r2-average": r"$r_{2,\rm avg}$", "r1/a": r"$r_1$", "r2/a": r"$r_2$",
            "R1/Rsun": r"$R_1$", "R2/Rsun": r"$R_2$", "logL1/Lsun": r"$\log L_1$", "logL2/Lsun": r"$\log L_2$"}
BIO_TEX = {"sum moment r": r"$\Sigma M_r$", "sum moment l / sum moment r": r"$Q_M$", "mean power r": r"$\bar{P}_r$",
           "Com x": r"$\mathrm{COM}_x$", "Com y": r"$\mathrm{COM}_y$", "Com z": r"$\mathrm{COM}_z$",
           "massRatio": r"$q_{\rm body}$", "sum moment l": r"$\Sigma M_l$", "mean power l": r"$\bar{P}_l$"}
NPAR = {"linear": 2, "reciprocal": 2, "hyperbolic": 2, "quadratic": 3}


def design(x, m):
    one = np.ones_like(x)
    return {"linear": np.c_[one, x], "quadratic": np.c_[one, x, x ** 2],
            "reciprocal": np.c_[one, 1 / x], "hyperbolic": np.c_[one, x]}[m]


def fit(x, y, m):
    return np.linalg.lstsq(design(x, m), 1 / y if m == "hyperbolic" else y, rcond=None)[0]


def predict(c, x, m):
    v = design(x, m) @ c
    return 1 / v if m == "hyperbolic" else v


def cv(x, y, m, splits):
    p = np.empty_like(y); fold = []
    for tr, te in splits:
        p[te] = predict(fit(x[tr], y[tr], m), x[te], m)
        fold.append(np.sqrt(np.mean((y[te] - p[te]) ** 2)))
    r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    return r2, np.sqrt(np.mean((y - p) ** 2)), np.mean(fold), np.std(fold, ddof=1) / np.sqrt(len(fold))


def select(x, y, models):
    sp = list(KFold(5, shuffle=True, random_state=SEED).split(x))
    R = {m: cv(x, y, m, sp) for m in models}
    best = min(R, key=lambda m: R[m][2]); thr = R[best][2] + R[best][3]
    sel = min([m for m in models if R[m][2] <= thr], key=lambda m: (NPAR[m], R[m][2]))
    return sel, R[sel]


def egg(x):
    return 0.49 * x ** (2 / 3) / (0.6 * x ** (2 / 3) + np.log(1 + x ** (1 / 3)))


def xl1(q):
    q = np.atleast_1d(q)
    return np.array([brentq(lambda x: 1 / x ** 2 - v / (1 - x) ** 2 - (1 + v) * (x - v / (1 + v)), 1e-6, 1 - 1e-6) for v in q])


ROCHE = {"R_L1/a": lambda q: egg(1 / q), "R_L2/a": egg, "xL1/a": xl1}


def main():
    M = pd.read_csv(PROCESSED / "matched_tol0020.csv"); M["qt"] = M.massRatio.round(1)
    T = pd.read_csv(RESULTS / "tests_tol0020.csv").set_index(["bio", "star"])
    bios = [b for b in BIO_VARS if b not in DESIGN_NULL_BIO]

    # 1) bio = f(star) for every pair
    rows = []
    for b in bios:
        for s in STAR_VARS:
            G = M.groupby("qt")[[s, b]].mean().dropna(); x, y = G[s].values, G[b].values
            D = M[[s, b, "qt"]].dropna(); xp, yp, gp = D[s].values, D[b].values, D.qt.values
            models = ["linear", "quadratic"] + (["reciprocal"] if (x > 0).all() and (xp > 0).all() else [])
            sel, r = select(x, y, models); c = fit(x, y, sel)
            pg = cv(xp, yp, sel, list(GroupKFold(5).split(xp, yp, gp)))
            t = T.loc[(b, s)]
            rows.append(dict(bio=b, star=s, coupling=t.coupling, group_rho=t.group_rho, group_rho_q=t.group_rho_q,
                             partial_rho=t.partial_rho, related=bool(t.related), model=sel,
                             c0=c[0], c1=c[1], c2=c[2] if len(c) > 2 else np.nan,
                             cv_r2=r[0], cv_rmse=r[1], pair_groupcv_r2=pg[0], pair_groupcv_rmse=pg[1]))
    A = pd.DataFrame(rows)

    # 2) k-means on |rho|, CV R2 (condition level) and pair grouped-CV R2 (negatives set to 0)
    F = pd.DataFrame({"abs_rho": A.group_rho.abs(), "cv_r2": A.cv_r2.clip(lower=0), "pair_r2": A.pair_groupcv_r2.clip(lower=0)})
    X = StandardScaler().fit_transform(F)
    sel_k = []
    for k in range(2, 7):
        km = KMeans(k, n_init=50, random_state=SEED).fit(X)
        sel_k.append(dict(k=k, inertia=km.inertia_, silhouette=silhouette_score(X, km.labels_)))
    pd.DataFrame(sel_k).to_csv(RESULTS / "kmeans_selection.csv", index=False)
    km = KMeans(3, n_init=50, random_state=SEED).fit(X)
    order = pd.Series(F.abs_rho.values).groupby(km.labels_).mean().sort_values(ascending=False).index
    A["cluster"] = pd.Series(km.labels_).map({lab: i + 1 for i, lab in enumerate(order)}).values
    A.to_csv(RESULTS / "equations_all_pairs.csv", index=False)

    # 3) C1 written as star = f(bio); two-step via q-hat when that predicts better at pair level
    C1 = A[A.cluster == 1]; out = []
    qfit = {}
    for b in bios:
        G = M.groupby("qt")[[b, "q"]].mean(); x, y = G[b].values, G.q.values
        sel, r = select(x, y, ["linear", "quadratic", "hyperbolic"] + (["reciprocal"] if (x > 0).all() else []))
        qfit[b] = (sel, fit(x, y, sel))
    for s in sorted(C1.star.unique(), key=["q", "R_L1/a", "R_L2/a", "xL1/a"].index):
        for b in bios:
            G = M.groupby("qt")[[b, s, "q"]].mean(); x, y, qq = G[b].values, G[s].values, G.q.values
            xp, yp, qp, gp = M[b].values, M[s].values, M.q.values, M.qt.values
            models = ["linear", "quadratic", "hyperbolic"] + (["reciprocal"] if (x > 0).all() and (xp > 0).all() else [])
            sel, r = select(x, y, models); c = fit(x, y, sel)
            pg = cv(xp, yp, sel, list(GroupKFold(5).split(xp, yp, gp)))
            rec = dict(star=s, bio=b, method="direct", model=sel, c0=c[0], c1=c[1], c2=c[2] if len(c) > 2 else np.nan,
                       cv_r2=r[0], cv_rmse=r[1], pair_groupcv_r2=pg[0], pair_groupcv_rmse=pg[1])
            if s != "q":
                m = qfit[b][0]; p = np.empty_like(y); pp = np.empty_like(yp)
                for tr, te in KFold(5, shuffle=True, random_state=SEED).split(x):
                    p[te] = ROCHE[s](np.clip(predict(fit(x[tr], qq[tr], m), x[te], m), .02, 2))
                for tr, te in GroupKFold(5).split(xp, yp, gp):
                    pp[te] = ROCHE[s](np.clip(predict(fit(xp[tr], qp[tr], m), xp[te], m), .02, 2))
                two = 1 - np.sum((yp - pp) ** 2) / np.sum((yp - yp.mean()) ** 2)
                if two > pg[0]:
                    cq = qfit[b][1]
                    rec = dict(star=s, bio=b, method="two-step via q-hat", model=m, c0=cq[0], c1=cq[1], c2=cq[2] if len(cq) > 2 else np.nan,
                               cv_r2=1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2), cv_rmse=np.sqrt(np.mean((y - p) ** 2)),
                               pair_groupcv_r2=two, pair_groupcv_rmse=np.sqrt(np.mean((yp - pp) ** 2)))
            out.append(rec)
    pd.DataFrame(out).to_csv(RESULTS / "equations_C1_star_from_bio.csv", index=False)

    # 4) figures
    rows_order = A[A.bio == bios[0]].assign(a=lambda d: d.group_rho.abs()).sort_values(["cluster", "a"], ascending=[True, False]).star.tolist()
    Tm = A.pivot(index="star", columns="bio", values="cluster").loc[rows_order, bios]
    Pm = A.pivot(index="star", columns="bio", values="group_rho").loc[rows_order, bios]
    Rm = A.pivot(index="star", columns="bio", values="related").loc[rows_order, bios]
    fig, ax = plt.subplots(figsize=(10, 12))
    Mx = np.c_[Tm.values, np.full((len(rows_order), 2), 4)]
    ax.imshow(Mx, cmap=ListedColormap(["#2e7d32", "#f9a825", "#c62828", "#d9d9d9"]), vmin=.5, vmax=4.5, aspect="auto")
    for i in range(Mx.shape[0]):
        for j in range(Mx.shape[1]):
            if j < len(bios):
                ax.text(j, i, f"C{int(Mx[i, j])}\nρ={Pm.values[i, j]:+.2f}" + ("*" if Rm.values[i, j] else ""), ha="center", va="center",
                        fontsize=7, color="black" if Mx[i, j] == 2 else "white")
            else:
                ax.text(j, i, "null", ha="center", va="center", fontsize=7, color="#666")
    cl = A.drop_duplicates("star").set_index("star").coupling
    ax.set_xticks(range(Mx.shape[1])); ax.set_xticklabels([BIO_TEX.get(b, b) for b in bios + DESIGN_NULL_BIO], fontsize=10)
    ax.set_yticks(range(len(rows_order))); ax.set_yticklabels([f"{STAR_TEX.get(s, s)} ({cl[s]})" for s in rows_order], fontsize=10)
    ax.legend(handles=[Patch(color="#2e7d32", label="C1 explained by mass ratio"), Patch(color="#f9a825", label="C2 condition-mean trend"),
                       Patch(color="#c62828", label="C3 weak / none"), Patch(color="#d9d9d9", label="design-null (no variation across $q$)")],
              loc="upper center", bbox_to_anchor=(.5, -.1), ncol=4, fontsize=8, frameon=False)
    ax.set_title("K-means clusters (k = 3), tolerance 0.020, condition level; * = FDR-significant", fontsize=10)
    fig.tight_layout(); fig.savefig(FIGURES / "F15_kmeans_matrix.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4)); col = {1: "#2e7d32", 2: "#f9a825", 3: "#c62828"}
    for k in (1, 2, 3):
        m = A.cluster == k
        ax[0].scatter(F.abs_rho[m], F.cv_r2[m], c=col[k], s=26, edgecolor="k", lw=.3, label=f"C{k} (n = {int(m.sum())})")
        ax[1].scatter(F.abs_rho[m], F.pair_r2[m], c=col[k], s=26, edgecolor="k", lw=.3)
    ax[0].set_ylabel("5-fold CV R² (condition level)"); ax[1].set_ylabel("Grouped 5-fold CV R² (438 pairs)")
    for a in ax: a.set_xlabel("|Spearman ρ| (condition level)")
    ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(FIGURES / "F16_kmeans_scatter.png", dpi=200); plt.close(fig)

    print(pd.DataFrame(sel_k).round(3).to_string(index=False))
    print("cluster sizes:", A.cluster.value_counts().sort_index().to_dict())
    print("C1 star variables:", sorted(C1.star.unique()))


if __name__ == "__main__":
    main()
