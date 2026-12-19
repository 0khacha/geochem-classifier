"""Régénérer toutes les figures de reports/ avec le pipeline actuel.

Le modèle est réentraîné avec ``src.train.train`` (découpage stratifié,
sélection du modèle par validation croisée sur l'entraînement, évaluation
unique sur le hold-out). Les figures d'évaluation utilisent ce hold-out ;
les figures descriptives (répartition, corrélations, distributions)
utilisent tout le jeu de données nettoyé.

Usage :
    python -m src.make_figures --data "data/BDD ICP.xlsx"
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from src.config import (
    CLASSES,
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    KEY_ELEMENTS,
    RANDOM_STATE,
    RESULTS_DIR,
    ROOT_DIR,
)
from src.plotting import (
    A4_WIDTH,
    CLASS_COLORS,
    bar_values,
    barh_values,
    class_boxplot,
    class_tick,
    confusion_plot,
    heatmap,
    save,
    setup_style,
    unit_label,
)
from src.preprocess import signed_log1p
from src.train import train

logger = logging.getLogger(__name__)

REPORTS_DIR = ROOT_DIR / "reports"
AG = "Ag (g/t)"
TYPE_ORDER = {cls: i for i, cls in enumerate(CLASSES)}


def spearman_log(X: pd.DataFrame) -> pd.DataFrame:
    """Spearman sur log1p (identique au Spearman brut : la transformation est monotone)."""
    return X.apply(signed_log1p).corr(method="spearman")


def clustered_order(corr: pd.DataFrame) -> list[str]:
    dist = (1 - corr.abs()).clip(lower=0).fillna(1).to_numpy(copy=True)
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist, checks=False), method="average")
    return list(corr.index[leaves_list(Z)])


def short(col: str) -> str:
    return col.split(" ")[0]


# ---------------------------------------------------------------------------
# Figures individuelles
# ---------------------------------------------------------------------------
def plot_class_distribution(ax, y: pd.Series):
    counts = y.value_counts().reindex(CLASSES, fill_value=0)
    total = counts.sum()
    bars = ax.bar(counts.index, counts.values, color=[CLASS_COLORS[c] for c in counts.index])
    for b, n in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, n, f"{n}\n({n / total:.1%})", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Nombre d'échantillons")
    ax.set_title(f"Répartition des classes (n = {total})")


def plot_importance(ax, imp: pd.DataFrame, top: int):
    sub = imp.head(top).iloc[::-1]
    barh_values(ax, [short(f) for f in sub["feature"]], sub["importance_mean"], sub["importance_std"])
    ax.set_xlabel("Baisse du macro-F1 quand la variable est permutée")
    ax.set_title(f"Importance par permutation (jeu de test) - top {top}")


def plot_type_correlation(ax, X, y, top=10):
    code = y.map(TYPE_ORDER)
    corr = X.apply(signed_log1p).corrwith(code, method="spearman")
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index).head(top).iloc[::-1]
    colors = ["#D62728" if v > 0 else "#4C72B0" for v in corr.values]
    barh_values(ax, [short(c) for c in corr.index], corr.values, color=colors, fmt="{:.2f}")
    ax.set_xlabel("ρ de Spearman avec le Type (STERILE=0 < POTENTIEL=1 < MINERAI=2)")
    ax.set_title(f"Top {top} - corrélations avec le Type")


def plot_scatter(ax, X, y, xcol, ycol):
    for cls in CLASSES:
        m = (y == cls) & (X[xcol] > 0) & (X[ycol] > 0)
        ax.scatter(X.loc[m, xcol], X.loc[m, ycol], s=5, alpha=0.5, color=CLASS_COLORS[cls],
                   label=f"{cls} (n={int(m.sum())})")
    rho = X[[xcol, ycol]].corr(method="spearman").iloc[0, 1]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(unit_label(xcol, True))
    ax.set_ylabel(unit_label(ycol, True))
    ax.set_title(f"{short(ycol)} vs {short(xcol)}")
    ax.text(0.03, 0.95, f"ρ = {rho:.2f}", transform=ax.transAxes, va="top", fontsize=8,
            bbox={"fc": "white", "ec": "0.7"})
    ax.legend(loc="lower right", fontsize=6, markerscale=2)


def plot_small_corr(ax, X, y, cols):
    data = X[cols].apply(signed_log1p)
    data["Type"] = y.map(TYPE_ORDER)
    corr = data.corr(method="spearman")
    corr.index = corr.columns = [short(c) for c in corr.columns]
    heatmap(ax, corr, min_abs=0.0, fontsize=7)
    ax.set_title("Corrélations de Spearman (log)\nvariables les plus importantes + Type")


# ---------------------------------------------------------------------------
# Assemblages
# ---------------------------------------------------------------------------
def make_all(data, reports_dir=REPORTS_DIR, model="all", model_path=DEFAULT_MODEL_PATH,
             results_dir=RESULTS_DIR, random_state=RANDOM_STATE) -> list[Path]:
    setup_style()
    reports_dir = Path(reports_dir)
    bundle = train(data=data, model=model, out=model_path, results_dir=results_dir,
                   random_state=random_state)
    logger.info("Modèle utilisé pour les figures : %s", bundle["model_name"])
    split = bundle["split"]
    X, y = split["X"], split["y"]
    X_test, y_test = X.iloc[split["test_idx"]], y.iloc[split["test_idx"]]
    pipeline = bundle["pipeline"]
    y_pred = pipeline.predict(X_test)
    metrics = bundle["metrics"]
    imp = pd.read_csv(Path(results_dir) / "permutation_importance.csv")
    written = []

    # 1. Répartition des classes (nom historique conservé)
    fig, ax = plt.subplots(figsize=(A4_WIDTH * 0.6, 3.6))
    plot_class_distribution(ax, y)
    written.append(save(fig, reports_dir / "distribution_echantillons.PNG"))

    # 2. Importance par permutation top 15 (nom historique conservé)
    fig, ax = plt.subplots(figsize=(A4_WIDTH, 5))
    plot_importance(ax, imp, 15)
    written.append(save(fig, reports_dir / "importance_des_features.PNG"))

    # 3. Matrice de corrélation : variables les plus importantes + Type (nom historique)
    top8 = imp.head(8)["feature"].tolist()
    fig, ax = plt.subplots(figsize=(A4_WIDTH * 0.75, 5.5))
    plot_small_corr(ax, X, y, top8)
    written.append(save(fig, reports_dir / "heatmap_corr.PNG"))

    # 4. Matrice de confusion (hold-out)
    labels = metrics["confusion_matrix"]["labels"]
    fig, ax = plt.subplots(figsize=(A4_WIDTH * 0.65, 4.6))
    confusion_plot(ax, np.array(metrics["confusion_matrix"]["matrix"]), labels,
                   title=f"Matrice de confusion - jeu de test (n = {len(y_test)})\n"
                         f"modèle : {bundle['model_name']}, macro-F1 = {metrics['f1_macro']:.3f}")
    written.append(save(fig, reports_dir / "matrice_confusion.png"))

    # 5. Métriques par classe
    pc = metrics["per_class"]
    fig, ax = plt.subplots(figsize=(A4_WIDTH, 3.8))
    x = np.arange(len(labels))
    w = 0.26
    for k, (key, name, alpha) in enumerate([("precision", "Précision", 0.55),
                                            ("recall", "Rappel", 0.8), ("f1-score", "F1", 1.0)]):
        vals = [pc[c][key] for c in labels]
        bars = bar_values(ax, x + (k - 1) * w, vals, width=w, fmt="{:.2f}",
                          color=[CLASS_COLORS[c] for c in labels])
        for b in bars:
            b.set_alpha(alpha)
            ax.text(b.get_x() + b.get_width() / 2, 0.03, name, rotation=90, ha="center",
                    va="bottom", fontsize=7, color="black")
    ax.set_xticks(x, [class_tick(c, int(pc[c]["support"])) for c in labels])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (jeu de test)")
    ax.set_title(f"Précision, rappel et F1 par classe - jeu de test (n = {len(y_test)})")
    written.append(save(fig, reports_dir / "metriques_par_classe.png"))

    # 6. Heatmap Spearman complète, ordonnée par classification hiérarchique
    corr = spearman_log(X)
    order = clustered_order(corr)
    corr_o = corr.loc[order, order]
    corr_o.index = corr_o.columns = [short(c) for c in order]
    fig, ax = plt.subplots(figsize=(A4_WIDTH * 1.15, A4_WIDTH))
    heatmap(ax, corr_o, min_abs=0.3, fontsize=5)
    ax.set_title("Corrélations de Spearman (valeurs log), ordre de classification hiérarchique\n"
                 "seuls les |ρ| ≥ 0,30 sont écrits")
    written.append(save(fig, reports_dir / "heatmap_spearman_clusterisee.png"))

    # 7. Boîtes à moustaches des éléments clés
    keys = [AG] + [c for c in KEY_ELEMENTS if c != AG]
    fig, axes = plt.subplots(2, 4, figsize=(A4_WIDTH * 1.25, 6.5))
    for ax, col in zip(axes.flat, keys):
        class_boxplot(ax, X[col], y, col)
    axes.flat[-1].set_visible(False)
    fig.suptitle("Distribution par classe des éléments clés (médiane écrite sur chaque boîte)")
    fig.tight_layout()
    written.append(save(fig, reports_dir / "boxplots_elements_cles.png"))

    # 8. Figure de synthèse (Figure_1.png, nom historique)
    spearman_ag = X.apply(signed_log1p).corr(method="spearman")[AG].drop(AG)
    best_partner = spearman_ag.abs().idxmax()
    fig, axes = plt.subplots(2, 3, figsize=(A4_WIDTH * 1.6, 8.5))
    plot_class_distribution(axes[0, 0], y)
    plot_importance(axes[0, 1], imp, 10)
    plot_type_correlation(axes[0, 2], X, y)
    class_boxplot(axes[1, 0], X[AG], y, AG)
    axes[1, 0].set_title("Ag par classe")
    plot_scatter(axes[1, 1], X, y, AG, best_partner)
    plot_small_corr(axes[1, 2], X, y, top8)
    fig.suptitle(f"Synthèse - modèle {bundle['model_name']} (macro-F1 test = {metrics['f1_macro']:.3f})",
                 fontsize=12)
    fig.tight_layout()
    written.append(save(fig, reports_dir / "Figure_1.png"))

    # 9. Analyse de l'argent (Figure_argent.png, nom historique)
    written.append(plot_silver(X, y, reports_dir / "Figure_argent.png"))

    for p in written:
        logger.info("Figure écrite : %s", p)
    return written


def plot_silver(X, y, path):
    ag = X[AG].dropna()
    ag_pos = ag[ag > 0]
    spearman_ag = X.apply(signed_log1p).corr(method="spearman")[AG].drop(AG)
    top = spearman_ag.reindex(spearman_ag.abs().sort_values(ascending=False).index)
    p75 = float(ag.quantile(0.75))

    fig, axes = plt.subplots(3, 3, figsize=(A4_WIDTH * 1.6, 12))
    # Histogramme log10
    ax = axes[0, 0]
    counts, edges, bars = ax.hist(np.log10(ag_pos), bins=20, color="#B0B0B0", edgecolor="white")
    for c, left, right in zip(counts, edges[:-1], edges[1:]):
        if c:
            ax.text((left + right) / 2, c, f"{int(c)}", ha="center", va="bottom", fontsize=6)
    for q, ls in [(0.5, ":"), (0.75, "--"), (0.9, "-.")]:
        v = float(ag.quantile(q))
        ax.axvline(np.log10(v), color="black", ls=ls, lw=1, label=f"P{int(q * 100)} = {v:.3g} g/t")
    ax.set_xlabel("log10(Ag en g/t)")
    ax.set_ylabel("Nombre d'échantillons")
    ax.set_title(f"Distribution de Ag (n = {len(ag)})")
    ax.legend(fontsize=7)

    # Corrélations avec Ag
    ax = axes[0, 1]
    t8 = top.head(8).iloc[::-1]
    barh_values(ax, [short(c) for c in t8.index], t8.values, fmt="{:.2f}",
                color=["#D62728" if v > 0 else "#4C72B0" for v in t8.values])
    ax.set_xlabel("ρ de Spearman avec Ag")
    ax.set_title("Éléments les plus corrélés à Ag")

    # Ag par classe
    class_boxplot(axes[0, 2], X[AG], y, AG)
    axes[0, 2].axhline(p75, color="black", ls="--", lw=0.8)
    axes[0, 2].text(0.02, p75, f"P75 = {p75:.3g}", transform=axes[0, 2].get_yaxis_transform(),
                    va="bottom", fontsize=7)
    axes[0, 2].set_title("Ag par classe")

    # Nuages Ag vs 4 éléments les plus corrélés
    for ax, col in zip([axes[1, 0], axes[1, 1], axes[1, 2], axes[2, 0]], top.index[:4]):
        plot_scatter(ax, X, y, AG, col)

    # Matrice de corrélation des associations
    ax = axes[2, 1]
    cols = [AG] + top.index[:6].tolist()
    corr = X[cols].apply(signed_log1p).corr(method="spearman")
    corr.index = corr.columns = [short(c) for c in cols]
    heatmap(ax, corr, fontsize=7)
    ax.set_title("Corrélations de Spearman (log)\nAg et éléments associés")

    # Courbe de Lorenz
    ax = axes[2, 2]
    s = np.sort(ag_pos.to_numpy())[::-1]
    cum = np.cumsum(s) / s.sum() * 100
    pct = np.arange(1, len(s) + 1) / len(s) * 100
    ax.plot(pct, cum, color="#D62728")
    for share in (1, 10):
        k = max(1, int(round(len(s) * share / 100)))
        ax.plot(share, cum[k - 1], "o", color="black", ms=3)
        ax.annotate(f"{share} % des échantillons\n= {cum[k - 1]:.0f} % du Ag cumulé",
                    (share, cum[k - 1]), xytext=(share + 15, cum[k - 1] - 18 - share),
                    fontsize=7, arrowprops={"arrowstyle": "-", "lw": 0.6})
    ax.set_xlabel("% des échantillons (du plus riche au plus pauvre)")
    ax.set_ylabel("% du Ag cumulé")
    ax.set_title("Concentration de Ag (courbe de Lorenz)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)

    fig.suptitle("Analyse de la minéralisation argentifère", fontsize=12)
    fig.tight_layout()
    return save(fig, path)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Régénérer les figures de reports/.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Fichier Excel/CSV brut")
    parser.add_argument("--reports-dir", default=str(REPORTS_DIR), help="Dossier des figures")
    parser.add_argument("--model", default="all", help="Modèle (défaut : choix par validation croisée)")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Où sauvegarder le pipeline")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR), help="Dossier des résultats d'entraînement")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    make_all(args.data, args.reports_dir, args.model, args.model_path, args.results_dir)


if __name__ == "__main__":
    main()
