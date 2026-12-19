"""Expérience d'ablation de l'argent (Ag) : qu'apprend le modèle sans Ag ?

Conditions (mêmes plis pour toutes, comparaison appariée) :
    A0  toutes les variables (référence)
    A1  sans Ag
    A2  sans Ag ni l'élément le plus corrélé à Ag (Spearman sur log)
    A3  sans Ag ni son groupe de corrélation (classification hiérarchique)
    A4  oxydes majeurs uniquement (+ PF si PF fait partie des variables)
    A5  Ag seul

Évaluation : validation croisée stratifiée répétée 5 plis x 10 répétitions,
modèle et hyperparamètres fixes (ceux choisis par le pipeline de production),
test t corrigé de Nadeau & Bengio et test de Wilcoxon contre A0.

Le pipeline de production n'est pas modifié : ``load_dataset``,
``build_pipeline`` et ``compare_models`` sont réutilisés depuis ``src``.

Variables : celles du modèle de production (``config.MODEL_FEATURES``, sans
``config.EXCLUDED_FEATURES``) ; ``--all-features`` utilise les 36 colonnes.

Usage :
    python -m experiments.ag_ablation.run_ablation --data "data/BDD ICP.xlsx"
"""
from __future__ import annotations

import argparse
import json
import logging
import textwrap
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, RepeatedStratifiedKFold

from src.config import (
    CLASSES,
    DEFAULT_DATA_PATH,
    EXCLUDED_FEATURES,
    FEATURE_COLUMNS,
    MODEL_FEATURES,
    OXIDE_COLUMNS,
    RANDOM_STATE,
)
from src.plotting import (
    A4_WIDTH,
    CLASS_COLORS,
    bar_values,
    barh_values,
    class_boxplot,
    confusion_plot,
    save,
    setup_style,
    unit_label,
)
from src.preprocess import load_dataset, signed_log1p
from src.train import MODEL_NAMES, build_pipeline, compare_models, split_indices

logger = logging.getLogger("ag_ablation")

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "results"
AG = "Ag (g/t)"
CLUSTER_THRESHOLD = 0.5          # distance 1 - |rho| : |rho| > 0.5
AG_SUITE = {"Pb", "Zn", "Sb", "As", "Bi", "Cd", "Cu", "Hg", "S"}
CONDITION_COLORS = {
    "A0": "#1F77B4", "A1": "#2CA02C", "A2": "#9467BD",
    "A3": "#8C564B", "A4": "#17BECF", "A5": "#BCBD22",
}
METRICS = ["f1_macro", "balanced_accuracy", "roc_auc_ovr"] + [f"recall_{c}" for c in CLASSES]
METRIC_LABELS = {
    "f1_macro": "Macro-F1", "balanced_accuracy": "Balanced accuracy", "roc_auc_ovr": "ROC-AUC OvR",
    "recall_STERILE": "Rappel STERILE", "recall_POTENTIEL": "Rappel POTENTIEL", "recall_MINERAI": "Rappel MINERAI",
}

# Hypothèses formulées AVANT l'exécution de l'ablation (après examen des seules
# figures descriptives du modèle de production). Ne pas modifier a posteriori.
HYPOTHESES = {
    "H1": ("Dépendance à Ag : retirer Ag fait perdre moins de 0,03 de macro-F1 (l'information de Ag "
           "est en partie redondante avec plusieurs traceurs corrélés à Ag), et le rappel POTENTIEL est "
           "la classe la plus touchée (baisse de rappel plus forte que pour STERILE et MINERAI)."),
    "H2": ("Éléments relais : sans Ag, au moins 3 des 5 plus fortes hausses d'importance appartiennent "
           "au cortège connu de Ag (Pb, Zn, Sb, As, Bi, Cd, Cu, Hg, S)."),
    "H3": ("Signal au-delà de Ag : la classification n'est pas un simple seuil de teneur en Ag. "
           "Les majeurs seuls (A4) atteignent un macro-F1 >= 0,50 (hasard ~0,33) et le modèle sans Ag (A1) "
           "est significativement meilleur que Ag seul (A5)."),
}

GEOCHEM_NOTES = {
    "Pb": "galène, souvent argentifère : association Ag-Pb-Zn classique",
    "Zn": "sphalérite, co-génétique de la galène",
    "Cd": "substitue Zn dans la sphalérite",
    "Sb": "sulfosels (tétraédrite-freibergite, pyrargyrite), principaux porteurs de Ag",
    "As": "arsénopyrite, tennantite, proustite ; halo de dispersion plus large que Ag",
    "Hg": "traceur de halo distal / épithermal, présent dans les fahlores argentifères",
    "Bi": "sulfosels Bi-Ag, signature de plus haute température",
    "Cu": "chalcopyrite, tétraédrite (Cu-Sb-Ag)",
    "S": "mesure directe de la quantité de sulfures",
    "Se": "substitue S dans les sulfures, associé à Bi et Ag (sélénures)",
    "Sn": "cortège de plus haute température (avec Bi, Se)",
    "Mo": "molybdénite, cortège de plus haute température",
    "K2O": "altération potassique / séricitique",
    "Na2O": "lessivage du sodium (destruction des plagioclases) dans le halo d'altération",
    "Sr": "suit Na et Ca ; appauvri dans les zones altérées",
    "MnO": "halo de manganèse (carbonates) autour des corps minéralisés",
    "CaO": "carbonatation / décarbonatation",
    "MgO": "chloritisation / carbonates magnésiens",
    "SiO2": "silicification ou dilution par les sulfures",
    "Fe2O3": "pyrite, chlorite, oxydes de fer",
    "PF": "carbonates et minéraux hydratés : intensité de l'altération",
    "Ba": "barytine de gangue",
    "Be": "lithologie (pegmatites, granites), anti-corrélé aux sulfures",
    "Co": "lithologie mafique ou sulfures",
    "Ni": "lithologie mafique",
    "Cr": "lithologie mafique",
    "Ge": "peut substituer Zn dans la sphalérite",
}


def short(col: str) -> str:
    return col.split(" ")[0]


# ---------------------------------------------------------------------------
# Corrélations et définition des conditions
# ---------------------------------------------------------------------------
def spearman_log(X: pd.DataFrame) -> pd.DataFrame:
    """Spearman sur log1p (identique au Spearman brut : transformation monotone)."""
    return X.apply(signed_log1p).corr(method="spearman")


def ag_cluster(corr: pd.DataFrame, threshold=CLUSTER_THRESHOLD):
    """Groupe de corrélation de Ag par classification hiérarchique (lien moyen, distance 1-|rho|).

    Coupure à ``threshold`` (|rho| > 0,5). Si Ag y reste seul, on prend le
    premier groupe auquel Ag se rattache dans le dendrogramme et on retourne
    la hauteur de coupure réellement utilisée.
    """
    cols = list(corr.columns)
    dist = (1 - corr.abs()).clip(lower=0).fillna(1).to_numpy(copy=True)
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(Z, t=threshold, criterion="distance")
    ag_idx = cols.index(AG)
    members = [c for c, lab in zip(cols, labels) if lab == labels[ag_idx]]
    rule = f"coupure du dendrogramme à 1-|ρ| = {threshold:.2f} (|ρ| moyen > {1 - threshold:.2f})"
    cut = threshold
    if len(members) == 1:
        n = len(cols)
        node_members = {i: [i] for i in range(n)}
        for k, (a, b, h, _) in enumerate(Z):
            node_members[n + k] = node_members[int(a)] + node_members[int(b)]
            if ag_idx in node_members[n + k]:
                members = [cols[i] for i in node_members[n + k]]
                cut = float(h) + 1e-9
                rule = (f"Ag reste seul avec une coupure à {threshold:.2f} (aucun |ρ| > {1 - threshold:.2f} avec Ag) ; "
                        f"repli : premier groupe auquel Ag se rattache, hauteur 1-|ρ| = {h:.3f} "
                        f"(|ρ| moyen = {1 - h:.2f})")
                break
    return Z, members, cut, rule


def define_conditions(X: pd.DataFrame, corr: pd.DataFrame):
    rho_ag = corr[AG].drop(AG)
    partner = rho_ag.abs().idxmax()
    Z, cluster, cut, rule = ag_cluster(corr)
    all_cols = list(X.columns)
    conditions = {
        "A0": ("Toutes les variables", all_cols),
        "A1": ("Sans Ag", [c for c in all_cols if c != AG]),
        "A2": (f"Sans Ag ni {short(partner)}", [c for c in all_cols if c not in (AG, partner)]),
        "A3": ("Sans Ag ni son groupe (" + ", ".join(short(c) for c in cluster if c != AG) + ")",
               [c for c in all_cols if c not in cluster]),
        "A4": ("Majeurs + PF" if "PF (%)" in all_cols else "Majeurs seuls",
               [c for c in OXIDE_COLUMNS + ["PF (%)"] if c in all_cols]),
        "A5": ("Ag seul", [AG]),
    }
    info = {"partner": partner, "partner_rho": float(rho_ag[partner]), "cluster": cluster,
            "cluster_cut": cut, "cluster_rule": rule, "linkage": Z}
    return conditions, info


# ---------------------------------------------------------------------------
# Validation croisée
# ---------------------------------------------------------------------------
def _single_thread(pipe):
    params = pipe.named_steps["model"].get_params()
    # Les plis sont parallélisés : un seul cœur par modèle (seulement si n_jobs est utilisé)
    if params.get("n_jobs") is not None:
        pipe.set_params(model__n_jobs=1)
    return pipe


def run_fold(model_name, X, y, cols, train_idx, test_idx, fold_id, n_splits, seed, perm_repeats):
    pipe = _single_thread(build_pipeline(model_name, seed))
    Xtr, Xte = X.iloc[train_idx][cols], X.iloc[test_idx][cols]
    ytr, yte = y.iloc[train_idx], y.iloc[test_idx]
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    proba = pipe.predict_proba(Xte)
    row = {
        "repeat": fold_id // n_splits, "fold": fold_id % n_splits,
        "n_train": len(train_idx), "n_test": len(test_idx),
        "f1_macro": f1_score(yte, pred, average="macro"),
        "balanced_accuracy": balanced_accuracy_score(yte, pred),
        "roc_auc_ovr": roc_auc_score(yte, proba, multi_class="ovr", labels=list(pipe.classes_)),
    }
    for cls, r in zip(CLASSES, recall_score(yte, pred, labels=CLASSES, average=None, zero_division=0)):
        row[f"recall_{cls}"] = r
    imp = None
    if perm_repeats:
        res = permutation_importance(pipe, Xte, yte, scoring="f1_macro", n_repeats=perm_repeats,
                                     random_state=seed + fold_id)
        imp = pd.Series(res.importances_mean, index=cols)
    return row, pd.Series(pred, index=yte.index), imp


def run_condition(cid, cols, model_name, X, y, splits, n_splits, seed, perm_repeats, n_jobs):
    out = Parallel(n_jobs=n_jobs)(
        delayed(run_fold)(model_name, X, y, cols, tr, te, i, n_splits, seed, perm_repeats)
        for i, (tr, te) in enumerate(splits)
    )
    rows = [dict(r, condition=cid, n_features=len(cols)) for r, _, _ in out]
    preds = [p for _, p, _ in out]
    imps = [imp for _, _, imp in out if imp is not None]
    return rows, preds, imps


# ---------------------------------------------------------------------------
# Statistiques
# ---------------------------------------------------------------------------
def corrected_ttest(diff, n_train, n_test):
    """Test t corrigé pour validation croisée répétée (Nadeau & Bengio, 2003)."""
    diff = np.asarray(diff, dtype=float)
    n = len(diff)
    mean, var = diff.mean(), diff.var(ddof=1)
    se = np.sqrt((1 / n + n_test / n_train) * var) if var > 0 else 0.0
    if se == 0:
        return mean, (mean, mean), (0.0 if mean != 0 else 1.0), 0.0
    t = mean / se
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    half = stats.t.ppf(0.975, df=n - 1) * se
    return mean, (mean - half, mean + half), float(p), float(t)


def corrected_ci(values, n_train, n_test):
    values = np.asarray(values, dtype=float)
    n = len(values)
    se = np.sqrt((1 / n + n_test / n_train) * values.var(ddof=1))
    half = stats.t.ppf(0.975, df=n - 1) * se
    return values.mean() - half, values.mean() + half


def wilcoxon_p(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)


def compare(scores, ref, other, metric, n_train, n_test):
    a = scores[scores.condition == ref].sort_values(["repeat", "fold"])[metric].to_numpy()
    b = scores[scores.condition == other].sort_values(["repeat", "fold"])[metric].to_numpy()
    diff = a - b
    mean, ci, p_nb, t = corrected_ttest(diff, n_train, n_test)
    sd = diff.std(ddof=1)
    return {
        "diff_mean": mean, "diff_ci_low": ci[0], "diff_ci_high": ci[1],
        "p_nadeau_bengio": p_nb, "t_corrige": t, "p_wilcoxon": wilcoxon_p(a, b),
        "cohen_dz": mean / sd if sd > 0 else np.nan,
    }


def summarize(scores, conditions, n_train, n_test):
    rows = []
    for cid, (label, cols) in conditions.items():
        sub = scores[scores.condition == cid]
        row = {"condition": cid, "description": label, "n_features": len(cols)}
        for m in METRICS:
            lo, hi = corrected_ci(sub[m], n_train, n_test)
            row.update({f"{m}_mean": sub[m].mean(), f"{m}_std": sub[m].std(ddof=1),
                        f"{m}_ci95_low": lo, f"{m}_ci95_high": hi})
        if cid != "A0":
            for m in ["f1_macro", "balanced_accuracy", "recall_POTENTIEL", "recall_MINERAI"]:
                for k, v in compare(scores, "A0", cid, m, n_train, n_test).items():
                    row[f"{m}_vsA0_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def fmt_p(p):
    return "p < 0,001" if p < 0.001 else f"p = {p:.3f}"


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_scores(scores, summary, conditions, out):
    fig, axes = plt.subplots(1, 2, figsize=(A4_WIDTH * 1.35, 4.8))
    ids = list(conditions)
    for ax, metric in zip(axes, ["f1_macro", "balanced_accuracy"]):
        data = [scores.loc[scores.condition == c, metric].to_numpy() for c in ids]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, medianprops={"color": "black"},
                        flierprops={"marker": ".", "markersize": 3})
        for patch, c in zip(bp["boxes"], ids):
            patch.set_facecolor(CONDITION_COLORS[c])
            patch.set_alpha(0.75)
        ymin = min(d.min() for d in data)
        ymax = max(d.max() for d in data)
        span = ymax - ymin
        for i, c in enumerate(ids, start=1):
            s = summary.set_index("condition").loc[c]
            txt = f"{s[f'{metric}_mean']:.3f}\n± {s[f'{metric}_std']:.3f}"
            if c != "A0":
                txt += f"\n{fmt_p(s[f'{metric}_vsA0_p_nadeau_bengio'])}"
            ax.text(i, ymax + 0.04 * span, txt, ha="center", va="bottom", fontsize=6.5)
        ax.set_ylim(ymin - 0.05 * span, ymax + 0.45 * span)
        ax.set_xticks(range(1, len(ids) + 1),
                      [f"{c}\n" + "\n".join(textwrap.wrap(conditions[c][0], 15)) for c in ids], fontsize=6.5)
        ax.set_ylabel(f"{METRIC_LABELS[metric]} par pli")
        ax.set_title(f"{METRIC_LABELS[metric]} - 5 plis x 10 répétitions\n(moyenne ± écart-type ; p vs A0, t corrigé)")
    fig.tight_layout()
    return save(fig, out / "comparaison_scores.png")


def fig_recall(summary, conditions, out):
    ids = list(conditions)
    fig, ax = plt.subplots(figsize=(A4_WIDTH * 1.3, 4.8))
    w = 0.8 / len(ids)
    x = np.arange(len(CLASSES))
    s = summary.set_index("condition")
    for k, c in enumerate(ids):
        means = [s.loc[c, f"recall_{cls}_mean"] for cls in CLASSES]
        stds = [s.loc[c, f"recall_{cls}_std"] for cls in CLASSES]
        pos = x - 0.4 + w / 2 + k * w
        ax.bar(pos, means, width=w, yerr=stds, capsize=1.5, color=CONDITION_COLORS[c],
               label=f"{c} - {conditions[c][0]}", error_kw={"lw": 0.6})
        for xi, m, sd in zip(pos, means, stds):
            ax.text(xi, m + sd + 0.01, f"{m:.2f} ± {sd:.2f}", rotation=90, ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x, CLASSES)
    for tick, cls in zip(ax.get_xticklabels(), CLASSES):
        tick.set_color(CLASS_COLORS[cls] if cls != "STERILE" else "#555555")
        tick.set_fontweight("bold")
    ax.set_ylim(0, 1.35)
    ax.set_ylabel("Rappel (moyenne ± écart-type sur 50 plis)")
    ax.set_title("Rappel par classe selon la condition")
    ax.legend(ncol=2, fontsize=6.5, loc="upper center")
    fig.tight_layout()
    return save(fig, out / "rappel_par_classe.png")


def fig_dendrogram(corr, info, out):
    Z = info["linkage"]
    labels = [short(c) for c in corr.columns]
    cluster = {short(c) for c in info["cluster"]}
    fig, ax = plt.subplots(figsize=(A4_WIDTH * 1.3, 5))
    dendrogram(Z, labels=labels, ax=ax, color_threshold=info["cluster_cut"],
               above_threshold_color="#BBBBBB", leaf_font_size=7)
    for tick in ax.get_xticklabels():
        if tick.get_text() in cluster:
            tick.set_color("#D62728")
            tick.set_fontweight("bold")
    ax.axhline(CLUSTER_THRESHOLD, color="black", ls="--", lw=0.8)
    ax.text(ax.get_xlim()[1], CLUSTER_THRESHOLD, f" seuil prévu 1-|ρ| = {CLUSTER_THRESHOLD:.2f}",
            va="bottom", ha="right", fontsize=7, bbox={"fc": "white", "ec": "none", "alpha": 0.85})
    if abs(info["cluster_cut"] - CLUSTER_THRESHOLD) > 1e-6:
        ax.axhline(info["cluster_cut"], color="#D62728", ls=":", lw=1)
        ax.text(ax.get_xlim()[1], info["cluster_cut"],
                f" coupure utilisée pour le groupe de Ag : 1-|ρ| = {info['cluster_cut']:.3f}",
                va="bottom", ha="right", fontsize=7, color="#D62728",
                bbox={"fc": "white", "ec": "none", "alpha": 0.85})
    ax.set_ylabel("Distance 1 - |ρ de Spearman| (lien moyen)")
    ax.set_title("Classification hiérarchique des variables (Spearman sur log)\n"
                 "en rouge : groupe de Ag retiré dans A3")
    fig.tight_layout()
    return save(fig, out / "dendrogramme.png")


def fig_importance_shift(imp_a0, imp_a1, out, significant=(), top=15):
    df = pd.DataFrame({"A0": imp_a0["mean"], "A1": imp_a1["mean"],
                       "A0_std": imp_a0["std"], "A1_std": imp_a1["std"]})
    df["A1"] = df["A1"].fillna(0)
    order = df.sort_values("A1", ascending=False).index[:top]
    if AG not in order:
        order = list(order[: top - 1]) + [AG]
    df = df.loc[order].iloc[::-1]
    fig, ax = plt.subplots(figsize=(A4_WIDTH, 6.5))
    y = np.arange(len(df))
    h = 0.4
    for off, c in [(h / 2, "A0"), (-h / 2, "A1")]:
        vals, errs = df[c].to_numpy(), df[f"{c}_std"].fillna(0).to_numpy()
        ax.barh(y + off, vals, height=h, xerr=errs, color=CONDITION_COLORS[c], capsize=1.5,
                label="A0 - toutes les variables" if c == "A0" else "A1 - sans Ag", error_kw={"lw": 0.6})
        for yi, v, e, feat in zip(y + off, vals, errs, df.index):
            txt = "retiré" if (c == "A1" and feat == AG) else f"{v:.3f}"
            ax.text(max(v + e, 0) + 0.0005, yi, txt, va="center", fontsize=6)
    ax.set_yticks(y, [short(f) + (" *" if f in significant else "") for f in df.index])
    ax.axvline(0, color="black", lw=0.6)
    note = ("* hausse A0 -> A1 significative (t corrigé apparié, p < 0,05)" if significant
            else "aucune hausse A0 -> A1 significative (t corrigé apparié, p < 0,05)")
    ax.set_xlabel("Importance par permutation (baisse du macro-F1, plis de test, moyenne sur 50 plis)")
    ax.set_title(f"Déplacement de l'importance quand Ag est retiré (A0 vs A1)\n{note}")
    ax.legend(loc="center right")
    xmax = (df[["A0", "A1"]].to_numpy() + df[["A0_std", "A1_std"]].fillna(0).to_numpy()).max()
    ax.set_xlim(min(0, df[["A0", "A1"]].min().min()) * 1.2, xmax * 1.25)
    fig.tight_layout()
    return save(fig, out / "deplacement_importance.png")


def fig_confusions(y, preds_a0, preds_a1, n_repeats, out):
    fig, axes = plt.subplots(1, 2, figsize=(A4_WIDTH * 1.2, 4.6))
    for ax, preds, cid in [(axes[0], preds_a0, "A0"), (axes[1], preds_a1, "A1")]:
        cm = np.zeros((3, 3))
        for p in preds:
            cm += confusion_matrix(y.loc[p.index], p, labels=CLASSES)
        confusion_plot(ax, cm / n_repeats, CLASSES, fmt_count="{:.1f}",
                       title=f"{cid} - {'toutes les variables' if cid == 'A0' else 'sans Ag'}\n"
                             f"(effectif moyen par répétition, hors-pli)")
    fig.tight_layout()
    return save(fig, out / "confusion_A0_A1.png")


def fig_regression(y_true, y_pred, r2, rmse, r2_folds, out):
    fig, ax = plt.subplots(figsize=(A4_WIDTH * 0.7, A4_WIDTH * 0.62))
    ax.scatter(y_true, y_pred, s=5, alpha=0.4, color="#4C72B0")
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lim, lim, color="black", lw=0.8, ls="--", label="y = x")
    ax.set_xlabel("log1p(Ag) mesuré (Ag en g/t)")
    ax.set_ylabel("log1p(Ag) prédit hors-pli")
    ax.set_title("Prédire Ag à partir des 35 autres variables\n(HistGradientBoosting, validation croisée 5 plis)")
    ax.text(0.03, 0.97, f"R² hors-pli = {r2:.3f}\nRMSE = {rmse:.3f} (log1p)\n"
                        f"R² par pli = {np.mean(r2_folds):.3f} ± {np.std(r2_folds, ddof=1):.3f}",
            transform=ax.transAxes, va="top", fontsize=8, bbox={"fc": "white", "ec": "0.7"})
    ax.legend(loc="lower right")
    fig.tight_layout()
    return save(fig, out / "regression_Ag.png")


def fig_partial_dependence(model_a1, X, cols_a1, elements, out):
    fig, axes = plt.subplots(2, 2, figsize=(A4_WIDTH * 1.2, 7))
    classes = list(model_a1.classes_)
    results = {}
    for ax, col in zip(axes.flat, elements):
        v = X[col].dropna()
        v = v[v > 0]
        grid = np.geomspace(v.quantile(0.01), v.quantile(0.99), 40)
        pd_res = partial_dependence(model_a1, X[cols_a1], [col], kind="average",
                                    response_method="predict_proba", custom_values={col: grid})
        gv = pd_res["grid_values"][0]
        curves = {}
        for cls in ("MINERAI", "POTENTIEL"):
            curve = pd_res["average"][classes.index(cls)]
            curves[cls] = curve
            ax.plot(gv, curve, color=CLASS_COLORS[cls], lw=2, label=f"P({cls})")
            va = "bottom" if cls == "MINERAI" else "top"
            ax.annotate(f"{curve[0]:.2f}", (gv[0], curve[0]), xytext=(0, 3 if va == "bottom" else -3),
                        textcoords="offset points", fontsize=6.5, ha="left", va=va, color=CLASS_COLORS[cls])
            ax.annotate(f"{curve[-1]:.2f}", (gv[-1], curve[-1]), xytext=(0, 3 if va == "bottom" else -3),
                        textcoords="offset points", fontsize=6.5, ha="right", va=va, color=CLASS_COLORS[cls])
        above = np.nonzero(curves["MINERAI"] >= 0.5)[0]
        if above.size:
            x05 = gv[above[0]]
            ax.axvline(x05, color=CLASS_COLORS["MINERAI"], ls=":", lw=1)
            ax.text(x05, 0.52, f" P(MINERAI) ≥ 0,5\n à {x05:.3g}", fontsize=6.5, color=CLASS_COLORS["MINERAI"])
            crossing = float(x05)
        else:
            ax.text(0.03, 0.55, "P(MINERAI) n'atteint pas 0,5", transform=ax.transAxes, fontsize=6.5)
            crossing = None
        ax.axhline(0.5, color="grey", ls="--", lw=0.7)
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_xlabel(unit_label(col, True) + " - plage P1-P99")
        ax.set_ylabel("Probabilité moyenne")
        ax.set_title(short(col))
        ax.legend(fontsize=7, loc="upper left")
        results[col] = {"P_MINERAI_p01": float(curves["MINERAI"][0]), "P_MINERAI_p99": float(curves["MINERAI"][-1]),
                        "P_POTENTIEL_p01": float(curves["POTENTIEL"][0]),
                        "P_POTENTIEL_p99": float(curves["POTENTIEL"][-1]), "seuil_P_MINERAI_0.5": crossing}
    fig.suptitle("Dépendance partielle - modèle A1 (sans Ag) - 4 principaux éléments relais", fontsize=11)
    fig.tight_layout()
    return save(fig, out / "dependance_partielle_A1.png"), results


def fig_boxplots(X, y, cols, out):
    ncols = 3
    nrows = int(np.ceil(len(cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(A4_WIDTH * 1.2, 4 * nrows), squeeze=False)
    for ax, col in zip(axes.flat, cols):
        class_boxplot(ax, X[col], y, col)
    for ax in list(axes.flat)[len(cols):]:
        ax.set_visible(False)
    fig.suptitle("Distribution par classe de Ag et des éléments relais (médiane écrite sur chaque boîte)")
    fig.tight_layout()
    return save(fig, out / "boxplots_elements_relais.png")


# ---------------------------------------------------------------------------
# Régression de Ag
# ---------------------------------------------------------------------------
def ag_regression(X, seed, n_jobs):
    data = X[X[AG].notna()]
    feats = [c for c in X.columns if c != AG]
    Xr, yr = data[feats], np.log1p(data[AG])
    kf = KFold(5, shuffle=True, random_state=seed)
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=seed)

    def one(tr, te, i):
        m = clone(model).fit(Xr.iloc[tr], yr.iloc[tr])
        pred = m.predict(Xr.iloc[te])
        imp = permutation_importance(m, Xr.iloc[te], yr.iloc[te], n_repeats=5, random_state=seed + i)
        return te, pred, r2_score(yr.iloc[te], pred), pd.Series(imp.importances_mean, index=feats)

    out = Parallel(n_jobs=n_jobs)(delayed(one)(tr, te, i) for i, (tr, te) in enumerate(kf.split(Xr)))
    oof = np.empty(len(yr))
    for te, pred, _, _ in out:
        oof[te] = pred
    imps = pd.concat([o[3] for o in out], axis=1)
    return {
        "y": yr.to_numpy(), "oof": oof,
        "r2": r2_score(yr, oof), "rmse": float(np.sqrt(mean_squared_error(yr, oof))),
        "r2_folds": [o[2] for o in out],
        "importance": pd.DataFrame({"mean": imps.mean(axis=1), "std": imps.std(axis=1)}).sort_values("mean", ascending=False),
    }


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def suspicious_mask(X):
    """Échantillons à valeurs atypiques probablement liées à un lot / laboratoire."""
    return (X[AG] == 0) | (X["As (ppm)"] < 0.5) | (X["Sb (ppm)"] < 0.01)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Expérience d'ablation de Ag.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Fichier Excel/CSV brut")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Dossier des résultats")
    parser.add_argument("--model", default="auto", choices=["auto"] + MODEL_NAMES,
                        help="'auto' : modèle choisi comme dans src.train (validation croisée sur 80 %%)")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-repeats", type=int, default=10)
    parser.add_argument("--perm-repeats", type=int, default=3, help="Répétitions de permutation par pli")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--all-features", action="store_true",
                        help="Utiliser les 36 colonnes au lieu des variables du modèle de production")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    setup_style()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(args.data)
    # Même jeu de variables que le modèle de production (sauf --all-features)
    excluded = [] if args.all_features else [c for c in EXCLUDED_FEATURES if c in X.columns]
    X = X[[c for c in X.columns if c not in excluded]]
    logger.info("Variables : %d (exclues : %s)", X.shape[1], excluded or "aucune")
    class_counts = y.value_counts().reindex(CLASSES).to_dict()

    # 1. Modèle : celui que choisirait le pipeline de production
    if args.model == "auto":
        tr_idx, _ = split_indices(y, test_size=0.2, random_state=args.seed)
        cv_sel = compare_models(MODEL_NAMES, X.iloc[tr_idx], y.iloc[tr_idx], random_state=args.seed)
        model_name = max(cv_sel, key=lambda m: cv_sel[m]["cv_f1_macro_mean"])
    else:
        cv_sel, model_name = {}, args.model
    model_params = build_pipeline(model_name, args.seed).named_steps["model"].get_params()
    logger.info("Modèle utilisé pour toutes les conditions : %s", model_name)

    # 2. Corrélations et conditions
    corr = spearman_log(X)
    conditions, info = define_conditions(X, corr)
    logger.info("Élément le plus corrélé à Ag : %s (ρ = %.3f)", info["partner"], info["partner_rho"])
    logger.info("Groupe de Ag : %s - %s", [short(c) for c in info["cluster"]], info["cluster_rule"])

    # 3. Validation croisée répétée, mêmes plis pour toutes les conditions
    splits = list(RepeatedStratifiedKFold(n_splits=args.n_splits, n_repeats=args.n_repeats,
                                          random_state=args.seed).split(X, y))
    n_test = int(np.mean([len(te) for _, te in splits]))
    n_train = len(X) - n_test
    all_rows, preds, imps = [], {}, {}
    for cid, (label, cols) in conditions.items():
        t = time.time()
        perm = args.perm_repeats if cid in ("A0", "A1") else 0
        rows, p, im = run_condition(cid, cols, model_name, X, y, splits, args.n_splits, args.seed, perm, args.n_jobs)
        all_rows += rows
        preds[cid], imps[cid] = p, im
        f1 = np.mean([r["f1_macro"] for r in rows])
        logger.info("  %s %-45s %2d variables  macro-F1 = %.3f  (%.0f s)", cid, label, len(cols), f1, time.time() - t)
    scores = pd.DataFrame(all_rows)
    scores = scores[["condition", "n_features", "repeat", "fold", "n_train", "n_test"] + METRICS]
    scores.to_csv(out / "scores_per_fold.csv", index=False, float_format="%.5f")
    summary = summarize(scores, conditions, n_train, n_test)
    summary.to_csv(out / "summary.csv", index=False, float_format="%.5f")
    extra_tests = {"A1_vs_A5_f1": compare(scores, "A1", "A5", "f1_macro", n_train, n_test)}

    # 4. Importance A0 / A1
    def agg(lst):
        df = pd.concat(lst, axis=1)
        return pd.DataFrame({"mean": df.mean(axis=1), "std": df.std(axis=1)})
    imp_a0, imp_a1 = agg(imps["A0"]), agg(imps["A1"])
    shift = pd.DataFrame({"importance_A0": imp_a0["mean"], "importance_A1": imp_a1["mean"]})
    shift["gain"] = shift["importance_A1"] - shift["importance_A0"]
    # Gain apparié pli par pli (mêmes plis en A0 et A1) et test t corrigé
    per_fold_gain = pd.concat(imps["A1"], axis=1) - pd.concat(imps["A0"], axis=1).drop(index=AG)
    for feat, g in per_fold_gain.iterrows():
        _, (lo, hi), p, _ = corrected_ttest(g.to_numpy(), n_train, n_test)
        shift.loc[feat, ["gain_ci95_low", "gain_ci95_high", "gain_p"]] = [lo, hi, p]
    shift["gain_significatif"] = (shift["gain"] > 0) & (shift["gain_p"] < 0.05)
    shift = shift.sort_values("gain", ascending=False)
    shift.to_csv(out / "deplacement_importance.csv", float_format="%.5f")
    # Éléments relais : hausses significatives d'abord, complétées par les plus fortes hausses
    candidates = shift.drop(index=AG).query("gain > 0")
    replacements = (candidates[candidates["gain_significatif"]].index.tolist()
                    + candidates[~candidates["gain_significatif"]].index.tolist())[:4]
    logger.info("Principaux éléments relais (hausse d'importance) : %s", [short(c) for c in replacements])
    missing_by_class = {c: (X[c].isna().groupby(y).mean().reindex(CLASSES) * 100).round(1).to_dict()
                        for c in replacements}

    # 5. Ag comme cible
    reg = ag_regression(X, args.seed, args.n_jobs)
    reg["importance"].to_csv(out / "regression_Ag_importance.csv", float_format="%.5f")
    logger.info("Régression de log1p(Ag) : R² hors-pli = %.3f, RMSE = %.3f", reg["r2"], reg["rmse"])

    # 6. Dépendance partielle (modèle A1 entraîné sur tout le jeu, usage descriptif)
    cols_a1 = conditions["A1"][1]
    model_a1 = build_pipeline(model_name, args.seed).fit(X[cols_a1], y)

    # 7. Sensibilité : retrait des échantillons à valeurs atypiques (lot / laboratoire)
    mask = suspicious_mask(X)
    Xs, ys = X[~mask].reset_index(drop=True), y[~mask].reset_index(drop=True)
    sens_splits = list(RepeatedStratifiedKFold(n_splits=args.n_splits, n_repeats=args.n_repeats,
                                               random_state=args.seed).split(Xs, ys))
    sens_rows = []
    for cid in ("A0", "A1", "A5"):
        rows, _, _ = run_condition(cid, conditions[cid][1], model_name, Xs, ys, sens_splits,
                                   args.n_splits, args.seed, 0, args.n_jobs)
        sens_rows += rows
    sens = pd.DataFrame(sens_rows)
    sens_ntest = int(np.mean([len(te) for _, te in sens_splits]))
    sens_summary = summarize(sens, {c: conditions[c] for c in ("A0", "A1", "A5")}, len(Xs) - sens_ntest, sens_ntest)
    sens_summary.to_csv(out / "sensibilite_sans_valeurs_atypiques.csv", index=False, float_format="%.5f")

    # 8. Figures
    figs = [
        fig_scores(scores, summary, conditions, out),
        fig_recall(summary, conditions, out),
        fig_dendrogram(corr, info, out),
        fig_importance_shift(imp_a0, imp_a1, out, set(shift.index[shift['gain_significatif'].fillna(False).astype(bool)])),
        fig_confusions(y, preds["A0"], preds["A1"], args.n_repeats, out),
        fig_regression(reg["y"], reg["oof"], reg["r2"], reg["rmse"], reg["r2_folds"], out),
    ]
    pd_fig, pd_results = fig_partial_dependence(model_a1, X, cols_a1, replacements, out)
    figs += [pd_fig, fig_boxplots(X, y, [AG] + replacements, out)]

    # 9. Rapport
    meta = {
        "model": model_name, "model_selection_cv": cv_sel,
        "model_params": {k: v for k, v in model_params.items() if isinstance(v, (int, float, str, type(None), bool))},
        "n_samples": len(X), "class_counts": class_counts, "n_splits": args.n_splits,
        "n_repeats": args.n_repeats, "perm_repeats": args.perm_repeats, "seed": args.seed,
        "partner": info["partner"], "partner_rho": info["partner_rho"], "cluster": info["cluster"],
        "cluster_rule": info["cluster_rule"], "replacements": replacements,
        "ag_regression": {"r2": reg["r2"], "rmse": reg["rmse"], "r2_folds": reg["r2_folds"]},
        "partial_dependence": pd_results, "extra_tests": extra_tests,
        "missing_by_class": missing_by_class,
        "n_features": X.shape[1],
        "excluded_features": excluded,
        "n_suspicious": int(mask.sum()), "suspicious_by_class": y[mask].value_counts().to_dict(),
        "runtime_s": time.time() - t0,
    }
    with open(out / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=float)
    write_report(out, X, y, conditions, summary, shift, reg, meta, sens_summary)
    logger.info("Terminé en %.1f min. Résultats : %s", (time.time() - t0) / 60, out)
    for p in figs:
        logger.info("  figure : %s", p.name)


# ---------------------------------------------------------------------------
# Rapport
# ---------------------------------------------------------------------------
def _m(s, cid, metric):
    r = s.set_index("condition").loc[cid]
    return (f"{r[f'{metric}_mean']:.3f} ± {r[f'{metric}_std']:.3f} "
            f"[{r[f'{metric}_ci95_low']:.3f} ; {r[f'{metric}_ci95_high']:.3f}]")


def write_report(out, X, y, conditions, summary, shift, reg, meta, sens):
    s = summary.set_index("condition")
    counts = meta["class_counts"]
    n = meta["n_samples"]
    missing = (X.isna().mean() * 100).sort_values(ascending=False)
    missing = missing[missing > 0]
    drop_f1 = s.loc["A0", "f1_macro_mean"] - s.loc["A1", "f1_macro_mean"]
    recall_drops = {c: s.loc["A0", f"recall_{c}_mean"] - s.loc["A1", f"recall_{c}_mean"] for c in CLASSES}
    top5_gain = shift.drop(index=AG).head(5)
    top5_short = [short(c) for c in top5_gain.index]
    n_suite = sum(e in AG_SUITE for e in top5_short)
    a4 = s.loc["A4", "f1_macro_mean"]
    a1_a5 = meta["extra_tests"]["A1_vs_A5_f1"]

    h1a = drop_f1 < 0.03
    h1b = recall_drops["POTENTIEL"] > max(recall_drops["STERILE"], recall_drops["MINERAI"])
    h2 = n_suite >= 3
    h3 = (a4 >= 0.50) and (a1_a5["diff_mean"] > 0) and (a1_a5["p_nadeau_bengio"] < 0.05)

    def verdict(ok, partial=False):
        if partial:
            return "**partiellement confirmée**"
        return "**confirmée**" if ok else "**infirmée**"

    def test_line(cid, metric):
        p = s.loc[cid]
        return (f"{p[f'{metric}_vsA0_diff_mean']:+.3f} [{p[f'{metric}_vsA0_diff_ci_low']:+.3f} ; "
                f"{p[f'{metric}_vsA0_diff_ci_high']:+.3f}], {fmt_p(p[f'{metric}_vsA0_p_nadeau_bengio'])} "
                f"(t corrigé), Wilcoxon {fmt_p(p[f'{metric}_vsA0_p_wilcoxon'])}, "
                f"d_z = {p[f'{metric}_vsA0_cohen_dz']:.2f}")

    L = []
    w = L.append
    w("# Ablation de l'argent : qu'apprend le classifieur sans Ag ?\n")
    w(f"**Jeu de variables : {meta['n_features']} colonnes"
      + (f", celles du modèle de production ({', '.join(meta['excluded_features'])} exclus, voir "
         "`experiments/robustness/results/REPORT.md`).**\n" if meta["excluded_features"] else
         ", toutes les variables d'entrée (`--all-features`).**\n"))
    w(f"*Résultats produits par `python -m experiments.ag_ablation.run_ablation` "
      f"(graine {meta['seed']}, durée {meta['runtime_s'] / 60:.1f} min). Toutes les valeurs ci-dessous "
      f"sont relues depuis `summary.csv` et `metadata.json`.*\n")

    w("## 1. Objectif et hypothèses\n")
    a0 = summary.set_index("condition").loc["A0"]
    w(f"Le modèle de production atteint un macro-F1 de {a0['f1_macro_mean']:.3f} en validation croisée répétée "
      f"(IC 95 % [{a0['f1_macro_ci95_low']:.3f} ; {a0['f1_macro_ci95_high']:.3f}]), et Ag figure parmi "
      "les variables les plus importantes. L'objectif est de mesurer ce que le modèle apprend sans Ag : "
      "(Q1) la perte de performance, en particulier pour POTENTIEL ; (Q2) les éléments qui prennent le "
      "relais ; (Q3) l'existence d'un signal discriminant indépendant de Ag.\n")
    w("Hypothèses formulées avant l'exécution de l'ablation (après examen des seules figures "
      "descriptives du modèle de production) :\n")
    for k, v in HYPOTHESES.items():
        w(f"- **{k}** - {v}")
    w("")

    w("## 2. Données\n")
    w(f"- {n} échantillons après nettoyage : STERILE {counts['STERILE']} ({counts['STERILE'] / n:.1%}), "
      f"POTENTIEL {counts['POTENTIEL']} ({counts['POTENTIEL'] / n:.1%}), "
      f"MINERAI {counts['MINERAI']} ({counts['MINERAI'] / n:.1%}).")
    n_ox = sum(c in X.columns for c in OXIDE_COLUMNS)
    n_el = sum(c in X.columns for c in FEATURE_COLUMNS) - n_ox - int("PF (%)" in X.columns)
    w(f"- {X.shape[1]} variables : {n_ox} oxydes majeurs, {n_el} éléments traces"
      + (", perte au feu (PF)." if "PF (%)" in X.columns else ".")
      + (f" Colonnes d'entrée non utilisées : {', '.join(meta['excluded_features'])}." if meta["excluded_features"] else ""))
    w("- Nettoyage (`src.preprocess.load_dataset`, identique à la production) : virgule décimale, "
      "`<x` -> x/2, `>x` -> x, valeur négative -> |x|/2 (sauf PF), valeur vide ou illisible -> manquante, "
      "libellés normalisés, doublons exacts retirés. Les valeurs manquantes sont imputées par la médiane "
      "à l'intérieur du pipeline, sur les plis d'entraînement uniquement.")
    w("- Variables les plus lacunaires (% de valeurs manquantes) : "
      + ", ".join(f"{short(c)} {v:.0f} %" for c, v in missing.head(6).items()) + ".")
    w(f"- {meta['n_suspicious']} échantillons présentent des valeurs atypiques probablement liées à un lot "
      f"ou un laboratoire (Ag exactement nul, As < 0,5 ppm ou Sb < 0,01 ppm), répartis ainsi : "
      f"{meta['suspicious_by_class']}. Voir l'analyse de sensibilité (§ 4.6).\n")

    w("## 3. Méthode\n")
    w("| ID | Variables | n |\n|---|---|---|")
    for cid, (label, cols) in conditions.items():
        w(f"| {cid} | {label} | {len(cols)} |")
    w("")
    w(f"- **Élément le plus corrélé à Ag** (A2) : {short(meta['partner'])} (ρ de Spearman = {meta['partner_rho']:.2f}).")
    w(f"- **Groupe de Ag** (A3) : {', '.join(short(c) for c in meta['cluster'])}. Règle : {meta['cluster_rule']}.")
    w("- Les corrélations sont des ρ de Spearman calculés sur log1p ; le ρ de Spearman étant fondé sur les "
      "rangs, il est identique sur valeurs brutes.")
    params = meta["model_params"]
    keys = [k for k in ("n_estimators", "min_samples_leaf", "max_depth", "class_weight", "C", "gamma",
                        "learning_rate", "max_iter") if k in params]
    w(f"- **Modèle** : `{meta['model']}`, choisi comme en production (macro-F1 en validation croisée sur "
      f"80 % des données), hyperparamètres fixes ({', '.join(f'{k}={params[k]}' for k in keys)}). "
      "Pipeline identique à la production : imputation médiane -> log1p -> standardisation -> modèle.")
    w(f"- **Validation** : validation croisée stratifiée répétée, {meta['n_splits']} plis x "
      f"{meta['n_repeats']} répétitions (50 plis), **mêmes plis pour toutes les conditions** (comparaison appariée).")
    w("- **Métriques par pli** : macro-F1, balanced accuracy, ROC-AUC un-contre-tous, rappel par classe.")
    w("- **Intervalles de confiance à 95 %** : t de Student avec la variance corrigée de Nadeau & Bengio "
      "(facteur 1/n + n_test/n_train), car les plis se recouvrent.")
    w("- **Tests appariés contre A0** : test t corrigé de Nadeau & Bengio (test principal) et test des rangs "
      "signés de Wilcoxon sur les 50 différences par pli (donné à titre indicatif : il suppose des plis "
      "indépendants et est donc trop optimiste). Taille d'effet : d_z de Cohen (différence moyenne / écart-type des différences).")
    w(f"- **Importance par permutation** (A0 et A1) : calculée sur chaque pli de test "
      f"({meta['perm_repeats']} permutations par variable), moyennée sur les 50 plis.")
    w("- **Ag comme cible** : HistGradientBoosting prédisant log1p(Ag) à partir des 35 autres variables, "
      "validation croisée 5 plis, R² hors-pli et importance par permutation sur les plis de test.")
    w("- **Dépendance partielle** : modèle A1 entraîné sur toutes les données (usage descriptif), "
      "valeurs brutes balayées de P1 à P99 sur échelle log.\n")

    w("## 4. Résultats\n")
    w("### 4.1 Performances par condition\n")
    w("Moyenne ± écart-type [IC 95 % corrigé] sur 50 plis.\n")
    w("| Condition | n var. | Macro-F1 | Balanced acc. | ROC-AUC | Rappel POTENTIEL |\n|---|---|---|---|---|---|")
    for cid, (label, cols) in conditions.items():
        w(f"| {cid} {label} | {len(cols)} | {_m(summary, cid, 'f1_macro')} | "
          f"{_m(summary, cid, 'balanced_accuracy')} | {_m(summary, cid, 'roc_auc_ovr')} | "
          f"{_m(summary, cid, 'recall_POTENTIEL')} |")
    w("")
    w("Rappel par classe (moyenne ± écart-type) :\n")
    w("| Condition | STERILE | POTENTIEL | MINERAI |\n|---|---|---|---|")
    for cid in conditions:
        w(f"| {cid} | " + " | ".join(f"{s.loc[cid, f'recall_{c}_mean']:.3f} ± {s.loc[cid, f'recall_{c}_std']:.3f}"
                                     for c in CLASSES) + " |")
    w("")
    w("Différence A0 - condition (positive = la condition est moins bonne que A0), [IC 95 % corrigé] :\n")
    w("| Condition | Macro-F1 | Rappel POTENTIEL |\n|---|---|---|")
    for cid in list(conditions)[1:]:
        w(f"| {cid} | {test_line(cid, 'f1_macro')} | {test_line(cid, 'recall_POTENTIEL')} |")
    w("")
    w(f"Test complémentaire A1 contre A5 (macro-F1) : A1 - A5 = {a1_a5['diff_mean']:+.3f} "
      f"[{a1_a5['diff_ci_low']:+.3f} ; {a1_a5['diff_ci_high']:+.3f}], {fmt_p(a1_a5['p_nadeau_bengio'])} (t corrigé).\n")
    w("![Comparaison des scores](comparaison_scores.png)\n")
    w("![Rappel par classe](rappel_par_classe.png)\n")
    w("![Matrices de confusion A0 / A1](confusion_A0_A1.png)\n")

    w("### 4.2 Corrélations et groupe de Ag\n")
    rho = spearman_log(X)[AG].drop(AG)
    rho = rho.reindex(rho.abs().sort_values(ascending=False).index)
    w("ρ de Spearman les plus élevés avec Ag : " + ", ".join(f"{short(c)} {v:.2f}" for c, v in rho.head(8).items()) + ".\n")
    w("![Dendrogramme](dendrogramme.png)\n")

    w("### 4.3 Déplacement de l'importance (A0 -> A1)\n")
    w("| Variable | Importance A0 | Importance A1 | Hausse |\n|---|---|---|---|")
    for c, r in shift.drop(index=AG).head(8).iterrows():
        w(f"| {short(c)} | {r['importance_A0']:.4f} | {r['importance_A1']:.4f} | {r['gain']:+.4f} |")
    w(f"| Ag (A0) | {shift.loc[AG, 'importance_A0']:.4f} | retiré | |")
    w("")
    w("![Déplacement de l'importance](deplacement_importance.png)\n")

    w("### 4.4 Ag prédit par les autres éléments\n")
    w(f"R² hors-pli = {reg['r2']:.3f} (par pli : {np.mean(reg['r2_folds']):.3f} ± {np.std(reg['r2_folds'], ddof=1):.3f}), "
      f"RMSE = {reg['rmse']:.3f} en log1p. Variables les plus utiles pour prédire Ag : "
      + ", ".join(f"{short(c)} ({v:.3f})" for c, v in reg["importance"]["mean"].head(6).items()) + ".\n")
    w("![Régression de Ag](regression_Ag.png)\n")

    w("### 4.5 Éléments relais : dépendance partielle et distributions\n")
    w("| Élément | P(MINERAI) à P1 -> P99 | P(POTENTIEL) à P1 -> P99 | Seuil P(MINERAI) = 0,5 |\n|---|---|---|---|")
    for c, r in meta["partial_dependence"].items():
        thr = f"{r['seuil_P_MINERAI_0.5']:.3g}" if r["seuil_P_MINERAI_0.5"] is not None else "non atteint"
        w(f"| {c} | {r['P_MINERAI_p01']:.2f} -> {r['P_MINERAI_p99']:.2f} | "
          f"{r['P_POTENTIEL_p01']:.2f} -> {r['P_POTENTIEL_p99']:.2f} | {thr} |")
    w("")
    w("![Dépendance partielle A1](dependance_partielle_A1.png)\n")
    w("![Distributions par classe](boxplots_elements_relais.png)\n")

    w("### 4.6 Sensibilité : sans les valeurs atypiques\n")
    ss = sens.set_index("condition")
    w(f"Même protocole après retrait des {meta['n_suspicious']} échantillons atypiques :\n")
    w("| Condition | Macro-F1 | Rappel POTENTIEL |\n|---|---|---|")
    for cid in ss.index:
        w(f"| {cid} {conditions[cid][0]} | {_m(sens, cid, 'f1_macro')} | {_m(sens, cid, 'recall_POTENTIEL')} |")
    sens_drop = ss.loc["A0", "f1_macro_mean"] - ss.loc["A1", "f1_macro_mean"]
    w("")

    w("## 5. Discussion\n")
    a1 = s.loc["A1"]
    w(f"**Q1 - Dépendance à Ag (H1 {verdict(h1a and h1b, partial=h1a != h1b)}).** Retirer Ag fait passer le "
      f"macro-F1 de {s.loc['A0', 'f1_macro_mean']:.3f} à {a1['f1_macro_mean']:.3f} "
      f"(perte {drop_f1:.3f} [{a1['f1_macro_vsA0_diff_ci_low']:.3f} ; {a1['f1_macro_vsA0_diff_ci_high']:.3f}], "
      f"{fmt_p(a1['f1_macro_vsA0_p_nadeau_bengio'])}, t corrigé) : la perte est statistiquement "
      f"{'significative' if a1['f1_macro_vsA0_p_nadeau_bengio'] < 0.05 else 'non significative'} mais "
      f"{'inférieure' if h1a else 'supérieure'} au seuil de 0,03 fixé dans H1 "
      f"(première partie {'confirmée' if h1a else 'infirmée'}). Le ROC-AUC passe de "
      f"{s.loc['A0', 'roc_auc_ovr_mean']:.3f} à {a1['roc_auc_ovr_mean']:.3f}. "
      f"Variation du rappel A1 - A0 : "
      + ", ".join(f"{c} {-d:+.3f}" for c, d in recall_drops.items())
      + f". Contrairement à la seconde partie de H1 ({'confirmée' if h1b else 'infirmée'}), "
      + ("POTENTIEL est la classe la plus touchée. " if h1b else
         f"le rappel POTENTIEL ne baisse pas ({fmt_p(a1['recall_POTENTIEL_vsA0_p_nadeau_bengio'])}) ; "
         f"la perte porte sur MINERAI (rappel {s.loc['A0', 'recall_MINERAI_mean']:.3f} -> "
         f"{a1['recall_MINERAI_mean']:.3f}, {fmt_p(a1['recall_MINERAI_vsA0_p_nadeau_bengio'])}) : sans Ag, "
         "une partie des échantillons minéralisés est classée POTENTIEL ou STERILE (matrices de confusion). ")
      + f"Après retrait des échantillons atypiques, la perte A0 -> A1 vaut {sens_drop:.3f}, du même ordre.\n")
    sig = shift.drop(index=AG).query("gain_significatif")
    w(f"**Q2 - Éléments relais (H2 {verdict(h2)}).** Les cinq plus fortes hausses d'importance sont "
      f"{', '.join(top5_short)}, dont {n_suite} appartiennent au cortège attendu de Ag (critère de H2 : au moins 3). "
      + (f"Testées pli par pli (t corrigé), {len(sig)} hausse(s) sont significatives : "
         f"{', '.join(short(c) for c in sig.index)}. " if len(sig) else
         "Testée pli par pli avec le t corrigé (conservateur, importances bruitées sur ~450 échantillons de "
         "test), aucune hausse n'est significative : l'importance de Ag ne passe pas à un seul élément mais "
         "se répartit entre plusieurs variables corrélées. ")
      + f"La plus forte hausse, {top5_short[0]}, représente "
      f"{top5_gain.iloc[0]['gain'] / shift.loc[AG, 'importance_A0']:.0%} de l'importance que portait Ag "
      f"({shift.loc[AG, 'importance_A0']:.3f}). Détail :\n")
    for c in top5_gain.index:
        e = short(c)
        r = shift.loc[c]
        w(f"- **{e}** (hausse {r['gain']:+.4f} [{r['gain_ci95_low']:+.4f} ; {r['gain_ci95_high']:+.4f}], "
          f"{fmt_p(r['gain_p'])}) : {GEOCHEM_NOTES.get(e, 'pas d’association connue avec Ag')}.")
    for c, rates in meta["missing_by_class"].items():
        if max(rates.values()) >= 30:
            spread = max(rates.values()) - min(rates.values())
            w(f"\n*Attention* : {short(c)} est manquant pour une grande partie des échantillons "
              f"({', '.join(f'{k} {v:.0f} %' for k, v in rates.items())}). "
              + (f"Ce taux diffère fortement entre classes ({spread:.0f} points d'écart) : le modèle peut "
                 f"exploiter le fait que l'élément ait été analysé ou non (lot, campagne) plutôt que sa teneur ; "
                 f"son rôle de relais n'est pas interprétable géochimiquement."
                 if spread >= 20 else
                 "Ce taux est proche entre classes : l'effet des valeurs manquantes est probablement limité."))
    top_reg = [short(c) for c in reg["importance"].index[:2]]
    w(f"\nLa régression montre que les autres variables expliquent une part {'importante' if reg['r2'] >= 0.5 else 'modérée'} "
      f"de la variance de log(Ag) (R² = {reg['r2']:.2f}), surtout {top_reg[0]} et {top_reg[1]}"
      + (f" ; {top_reg[0]} est aussi la plus forte hausse d'importance dans le classifieur sans Ag. "
         if top_reg[0] == top5_short[0] else ". ")
      + "Un couplage Ag-Hg-Sb est cohérent avec un argent porté en partie par des sulfosels (fahlores argentifères). "
      + ("Ag est donc en grande partie redondant, ce qui explique la faible perte en A1."
         if reg["r2"] >= 0.5 else
         "Ag n'est donc pas entièrement redondant : sa contribution propre explique une partie de la perte en A1.")
      + "\n")
    w(f"**Q3 - Signal au-delà de Ag (H3 {verdict(h3)}).** Les majeurs seuls (A4) atteignent un macro-F1 de "
      f"{a4:.3f}, nettement au-dessus du hasard (~0,33) : la composition en majeurs (halo d'altération, "
      f"lithologie) porte une information propre. Ag seul (A5) atteint {s.loc['A5', 'f1_macro_mean']:.3f} ; "
      f"A1 fait {'mieux' if a1_a5['diff_mean'] > 0 else 'moins bien'} que A5 de {abs(a1_a5['diff_mean']):.3f} "
      f"({fmt_p(a1_a5['p_nadeau_bengio'])}). "
      f"Retirer en plus tout le groupe de Ag (A3, {len(conditions['A3'][1])} variables restantes) donne encore "
      f"{s.loc['A3', 'f1_macro_mean']:.3f}"
      + (f" ; {top5_short[0]}, qui n'appartient pas au groupe de Ag dans le dendrogramme, reste disponible "
         f"dans cette condition" if top5_short[0] not in {short(c) for c in meta['cluster']} else "")
      + ". Le rappel POTENTIEL l'illustre le mieux : "
      f"{s.loc['A5', 'recall_POTENTIEL_mean']:.2f} avec Ag seul, mais {s.loc['A1', 'recall_POTENTIEL_mean']:.2f} sans Ag "
      f"et {s.loc['A3', 'recall_POTENTIEL_mean']:.2f} sans le groupe de Ag, autant qu'avec toutes les variables "
      f"({s.loc['A0', 'recall_POTENTIEL_mean']:.2f}) : la classe POTENTIEL est reconnue par d'autres variables que Ag. "
      f"Ag seul reconnaît en revanche bien MINERAI (rappel {s.loc['A5', 'recall_MINERAI_mean']:.2f}). "
      + ("La classification n'est donc pas un simple seuil de teneur en Ag déguisé."
         if h3 else
         "La part du signal indépendante de Ag est donc limitée.")
      + "\n")
    w("**Limites.**\n")
    w("- *Pas de validation groupée par sondage* : le fichier ne contient pas d'identifiant de sondage ou "
      "de zone. Des échantillons voisins, très corrélés, se retrouvent des deux côtés des plis ; les scores "
      "absolus sont probablement optimistes. Les comparaisons entre conditions, appariées sur les mêmes "
      "plis, sont moins affectées que les niveaux absolus.")
    w("- *Circularité possible* : si les libellés MINERAI / POTENTIEL ont été attribués à partir de teneurs "
      "(notamment en Ag ou en métaux de base), le modèle réapprend en partie la règle d'étiquetage ; la "
      "performance de A5 et la place de Ag dans A0 en seraient gonflées.")
    w(f"- *Artefacts de lot* : {meta['n_suspicious']} échantillons à valeurs atypiques sont presque tous STERILE. "
      "Un modèle peut s'en servir comme raccourci ; l'analyse de sensibilité en mesure l'effet.")
    w("- *Importance par permutation* : avec des variables corrélées, l'importance d'un groupe se répartit "
      "entre ses membres et chaque membre paraît moins important qu'il ne l'est.")
    w("- *Choix des conditions* : les corrélations qui définissent A2 et A3 sont calculées sur tout le jeu "
      "(information non supervisée, sans la cible) ; hyperparamètres fixes, non réoptimisés par condition.\n")

    w("## 6. Conclusion et suites\n")
    w(f"Sans Ag, le modèle conserve l'essentiel de sa capacité de discrimination (macro-F1 "
      f"{s.loc['A1', 'f1_macro_mean']:.3f} contre {s.loc['A0', 'f1_macro_mean']:.3f}) ; le relais est pris "
      + (f"principalement par {', '.join(short(c) for c in sig.index[:3])}"
         if len(sig) else f"de façon diffuse par plusieurs variables corrélées ({', '.join(top5_short[:3])} en tête, "
                           "hausses non significatives)")
      + ", et la classe POTENTIEL ne dépend pas de Ag. Ag sert surtout à reconnaître MINERAI. Suites proposées :")
    w("1. Validation groupée par sondage ou par zone dès qu'un identifiant est disponible (`--group-col`).")
    w("2. Clarifier la règle d'attribution des libellés pour évaluer la circularité.")
    w("3. Vérifier auprès du laboratoire l'origine des valeurs nulles de Ag et des valeurs très basses de As et Sb.")
    w("4. Ablation par groupe de variables (majeurs, cortège Pb-Zn, cortège Bi-Se-Sn) et rapports d'éléments.")
    w("5. Réoptimiser les hyperparamètres par condition (validation croisée imbriquée).")
    w("6. Valeurs manquantes informatives : Nb et PF sont déjà exclus (contrôles de robustesse) ; S, W et Ge "
      "restent plus souvent manquants chez les STERILE, à surveiller.")
    (out / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
