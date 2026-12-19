"""Analyse géochimique générale : différences entre STERILE, POTENTIEL et MINERAI.

- Statistiques par Type (médianes) et test de Kruskal-Wallis par variable
  (non paramétrique, adapté aux teneurs très asymétriques)
- Corrélation de Spearman de chaque variable avec le Type ordonné
  (STERILE < POTENTIEL < MINERAI) et matrice de corrélation
- Importance des variables : RandomForest entraîné sur un jeu
  d'entraînement, importance par permutation mesurée sur un jeu de test
- Figures et rapport dans results/geochemical/

Les statistiques et corrélations sont DESCRIPTIVES (calculées sur tout le
jeu de données). Seule l'importance des variables est évaluée sur hold-out.

Usage :
    python -m src.geochemical_analysis --data dataset/raw/BDD_ICP.xlsx
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from src.config import CLASSES, DEFAULT_DATA_PATH, FEATURE_COLUMNS, RANDOM_STATE, RESULTS_DIR, TARGET_COL  # noqa: E402
from src.preprocess import load_encoded  # noqa: E402
from src.train import build_pipeline, split_indices  # noqa: E402

logger = logging.getLogger(__name__)

TYPE_ORDER = {cls: i for i, cls in enumerate(CLASSES)}  # STERILE=0, POTENTIEL=1, MINERAI=2
TYPE_COLORS = {"STERILE": "#4C72B0", "POTENTIEL": "#DD8452", "MINERAI": "#C44E52"}


class GeochemicalAnalyzer:
    """Analyse des relations entre composition et Type d'échantillon."""

    def __init__(self, file_path=DEFAULT_DATA_PATH, outdir=RESULTS_DIR / "geochemical",
                 random_state=RANDOM_STATE):
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state
        self.df = load_encoded(file_path)
        self.features = [c for c in FEATURE_COLUMNS if c in self.df.columns]

    # --- Statistiques descriptives ---
    def statistical_analysis(self) -> pd.DataFrame:
        """Médianes par Type et test de Kruskal-Wallis (descriptif)."""
        rows = []
        for col in self.features:
            groups = [self.df.loc[self.df[TARGET_COL] == c, col].dropna() for c in CLASSES]
            groups = [g for g in groups if len(g)]
            if len(groups) < 2 or all(g.nunique() <= 1 for g in groups):
                h, p = np.nan, np.nan
            else:
                try:
                    h, p = stats.kruskal(*groups)
                except ValueError:  # toutes les valeurs identiques
                    h, p = np.nan, np.nan
            row = {"variable": col, "kruskal_H": h, "p_value": p}
            for cls in CLASSES:
                row[f"mediane_{cls}"] = self.df.loc[self.df[TARGET_COL] == cls, col].median()
            rows.append(row)
        result = pd.DataFrame(rows).sort_values("kruskal_H", ascending=False)
        result["significatif_p<0.05"] = result["p_value"] < 0.05
        result.to_csv(self.outdir / "statistiques_par_type.csv", index=False)
        logger.info("%d variables diffèrent significativement entre Types (Kruskal-Wallis, p < 0,05)",
                    int(result["significatif_p<0.05"].sum()))
        return result

    # --- Importance des variables (hold-out) ---
    def feature_importance_analysis(self) -> tuple[pd.DataFrame, float]:
        """RandomForest entraîné sur 80 %, importance par permutation sur les 20 % restants."""
        X, y = self.df[self.features], self.df[TARGET_COL]
        train_idx, test_idx = split_indices(y, test_size=0.2, random_state=self.random_state)
        model = build_pipeline("rf", self.random_state).fit(X.iloc[train_idx], y.iloc[train_idx])
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        f1 = f1_score(y_test, model.predict(X_test), average="macro")
        perm = permutation_importance(model, X_test, y_test, scoring="f1_macro",
                                      n_repeats=10, random_state=self.random_state)
        importance = pd.DataFrame({
            "variable": self.features, "importance": perm.importances_mean, "std": perm.importances_std,
        }).sort_values("importance", ascending=False)
        importance.to_csv(self.outdir / "importance_permutation_holdout.csv", index=False)
        logger.info("RandomForest : macro-F1 sur le jeu de test = %.3f", f1)
        return importance, f1

    # --- Corrélations (descriptif) ---
    def correlation_analysis(self) -> tuple[pd.DataFrame, pd.Series]:
        """Corrélation de Spearman avec le Type ordonné et entre variables."""
        type_code = self.df[TARGET_COL].map(TYPE_ORDER)
        type_corr = self.df[self.features].corrwith(type_code, method="spearman")
        type_corr = type_corr.reindex(type_corr.abs().sort_values(ascending=False).index)
        type_corr.rename("spearman_vs_type").to_csv(self.outdir / "correlations_avec_type.csv")
        corr_matrix = self.df[self.features].corr(method="spearman")
        corr_matrix.to_csv(self.outdir / "matrice_correlation_spearman.csv")
        return corr_matrix, type_corr

    # --- Figures ---
    def create_visualizations(self, importance: pd.DataFrame, type_corr: pd.Series,
                              corr_matrix: pd.DataFrame) -> None:
        counts = self.df[TARGET_COL].value_counts().reindex(CLASSES, fill_value=0)
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        axes[0].bar(counts.index, counts.values, color=[TYPE_COLORS[c] for c in counts.index])
        for i, v in enumerate(counts.values):
            axes[0].text(i, v, str(v), ha="center", va="bottom", fontweight="bold")
        axes[0].set_title("Répartition des Types")
        axes[0].set_ylabel("Nombre d'échantillons")

        top = importance.head(10).iloc[::-1]
        axes[1].barh(top["variable"], top["importance"], xerr=top["std"], color="#4C72B0")
        axes[1].set_title("Importance par permutation (jeu de test)")
        axes[1].set_xlabel("Baisse du macro-F1")

        tc = type_corr.head(15).iloc[::-1]
        axes[2].barh(tc.index, tc.values, color=["#C44E52" if v > 0 else "#4C72B0" for v in tc.values])
        axes[2].axvline(0, color="black", lw=0.8)
        axes[2].set_title("Corrélation de Spearman avec le Type\n(> 0 : plus élevé vers MINERAI)")
        fig.tight_layout()
        fig.savefig(self.outdir / "vue_ensemble.png", dpi=150)
        plt.close(fig)

        # Boîtes à moustaches des 6 variables les plus importantes (échelle log)
        top6 = importance.head(6)["variable"].tolist()
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        for ax, col in zip(axes.flat, top6):
            sns.boxplot(data=self.df, x=TARGET_COL, y=col, order=CLASSES, hue=TARGET_COL,
                        palette=TYPE_COLORS, legend=False, ax=ax)
            if (self.df[col] > 0).all():
                ax.set_yscale("log")
            ax.set_title(col)
            ax.set_xlabel("")
        fig.suptitle("Distribution par Type des variables les plus importantes")
        fig.tight_layout()
        fig.savefig(self.outdir / "boxplots_top_variables.png", dpi=150)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(14, 12))
        sns.heatmap(corr_matrix, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, ax=ax,
                    cbar_kws={"label": "Spearman"})
        ax.set_title("Matrice de corrélation (Spearman)")
        fig.tight_layout()
        fig.savefig(self.outdir / "heatmap_correlations.png", dpi=150)
        plt.close(fig)

    # --- Rapport ---
    def generate_summary_report(self, stats_df, importance, f1, type_corr) -> Path:
        path = self.outdir / "RAPPORT.md"
        sig = stats_df.loc[stats_df["significatif_p<0.05"], "variable"].tolist()
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Rapport - Relations géochimiques\n\n")
            f.write(f"Échantillons : {len(self.df)} "
                    f"({self.df[TARGET_COL].value_counts().reindex(CLASSES, fill_value=0).to_dict()})\n\n")
            f.write("## Importance des variables (évaluée sur jeu de test)\n\n")
            f.write(f"RandomForest, macro-F1 sur le jeu de test : {f1:.3f}\n\n```\n")
            f.write(importance.head(10).to_string(index=False))
            f.write("\n```\n\n## Corrélation avec le Type (descriptif)\n\n```\n")
            f.write(type_corr.head(10).to_string())
            f.write("\n```\n\n## Tests de Kruskal-Wallis (descriptif)\n\n")
            f.write(f"{len(sig)} variables significatives (p < 0,05) : {', '.join(sig[:10])}\n\n```\n")
            f.write(stats_df.head(15).to_string(index=False))
            f.write("\n```\n")
        return path

    def run_complete_analysis(self) -> dict:
        stats_df = self.statistical_analysis()
        importance, f1 = self.feature_importance_analysis()
        corr_matrix, type_corr = self.correlation_analysis()
        self.create_visualizations(importance, type_corr, corr_matrix)
        report = self.generate_summary_report(stats_df, importance, f1, type_corr)
        return {"statistics": stats_df, "importance": importance, "holdout_f1_macro": f1,
                "type_correlations": type_corr, "report": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyse géochimique générale par Type.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Fichier Excel/CSV brut")
    parser.add_argument("--outdir", default=str(RESULTS_DIR / "geochemical"), help="Dossier de sortie")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    results = GeochemicalAnalyzer(args.data, args.outdir).run_complete_analysis()
    print("\nTop 10 variables (importance par permutation, jeu de test) :")
    print(results["importance"].head(10).to_string(index=False))
    print(f"\nRapport : {results['report']}")


if __name__ == "__main__":
    main()
