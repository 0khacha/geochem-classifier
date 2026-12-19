"""Analyse de l'argent (Ag) et des éléments qui lui sont associés.

- Seuil de « teneur forte » : percentile de Ag (P75 par défaut)
- Associations : corrélation de Spearman avec Ag (+ p-values), test de
  Mann-Whitney teneur forte vs faible pour les éléments associés
- Ratios Ag/Pb, Ag/Zn, Ag/Cu par Type et par classe de teneur
- Typologie des échantillons riches en Ag : KMeans sur les traceurs (log)
- Modèles prédictifs (RandomForest) évalués sur jeu de test (hold-out) :
  régression de log1p(Ag) et classification teneur forte / faible, avec
  importance par permutation sur le jeu de test
- Figures et rapport dans results/silver/

Associations, ratios et typologie sont DESCRIPTIFS (tout le jeu de données).

Usage :
    python -m src.silver_analysis --data dataset/raw/BDD_ICP.xlsx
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
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, r2_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, StandardScaler  # noqa: E402

from src.config import CLASSES, DEFAULT_DATA_PATH, FEATURE_COLUMNS, RANDOM_STATE, RESULTS_DIR, TARGET_COL  # noqa: E402
from src.preprocess import load_encoded, signed_log1p  # noqa: E402

logger = logging.getLogger(__name__)

AG_COL = "Ag (g/t)"
PATHFINDERS = ["Pb (g/t)", "Zn (g/t)", "Cu (g/t)", "As (ppm)", "Sb (ppm)", "Bi (g/t)", "Hg (ppm)", "Cd (g/t)", "S (%)"]
RATIO_PARTNERS = ["Pb (g/t)", "Zn (g/t)", "Cu (g/t)"]
TYPE_COLORS = {"STERILE": "#4C72B0", "POTENTIEL": "#DD8452", "MINERAI": "#C44E52"}


def _short(col: str) -> str:
    return col.split(" ")[0]


class SilverMineralizationAnalyzer:
    """Analyse spécialisée de la minéralisation argentifère."""

    def __init__(self, file_path=DEFAULT_DATA_PATH, outdir=RESULTS_DIR / "silver",
                 high_grade_quantile=0.75, random_state=RANDOM_STATE):
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.random_state = random_state
        self.high_grade_quantile = high_grade_quantile
        df = load_encoded(file_path)
        n_missing = int(df[AG_COL].isna().sum())
        if n_missing:
            logger.info("%d échantillon(s) sans valeur Ag exclus de l'analyse argent", n_missing)
        self.df = df[df[AG_COL].notna()].reset_index(drop=True)
        self.features = [c for c in FEATURE_COLUMNS if c in self.df.columns]
        self.high_grade_threshold = float(self.df[AG_COL].quantile(high_grade_quantile))
        self.df["Ag_fort"] = (self.df[AG_COL] > self.high_grade_threshold).astype(int)
        logger.info("Seuil teneur forte (P%d de Ag) : %.3g g/t (%d échantillons au-dessus)",
                    round(high_grade_quantile * 100), self.high_grade_threshold, int(self.df["Ag_fort"].sum()))

    # --- Associations (descriptif) ---
    def identify_silver_associations(self, min_abs_rho=0.3) -> pd.DataFrame:
        rows = []
        high = self.df[self.df["Ag_fort"] == 1]
        low = self.df[self.df["Ag_fort"] == 0]
        for col in self.features:
            if col == AG_COL:
                continue
            pair = self.df[[AG_COL, col]].dropna()
            if len(pair) < 3 or pair[col].nunique() <= 1:
                continue
            rho, p = stats.spearmanr(pair[AG_COL], pair[col])
            h, lo = high[col].dropna(), low[col].dropna()
            try:
                _, p_mw = stats.mannwhitneyu(h, lo, alternative="two-sided")
            except ValueError:  # groupe vide ou valeurs toutes identiques
                p_mw = np.nan
            rows.append({
                "element": col, "spearman_rho": rho, "p_value": p,
                "mediane_Ag_fort": h.median(), "mediane_Ag_faible": lo.median(), "mannwhitney_p": p_mw,
            })
        corr = pd.DataFrame(rows)
        corr = corr.reindex(corr["spearman_rho"].abs().sort_values(ascending=False).index)
        corr["associe"] = (corr["spearman_rho"].abs() >= min_abs_rho) & (corr["p_value"] < 0.05)
        corr.to_csv(self.outdir / "associations_Ag.csv", index=False)
        self.associated = corr.loc[corr["associe"], "element"].tolist()
        logger.info("Éléments associés à Ag (|rho| >= %.1f, p < 0,05) : %s",
                    min_abs_rho, ", ".join(self.associated) or "aucun")
        return corr

    # --- Ratios et typologie (descriptif) ---
    def advanced_silver_analysis(self, n_clusters=3) -> dict:
        ratios = pd.DataFrame(index=self.df.index)
        for partner in RATIO_PARTNERS:
            if partner in self.df.columns:
                # Unités homogènes (g/t) ; +1 pour éviter les divisions par zéro
                ratios[f"Ag/{_short(partner)}"] = self.df[AG_COL] / (self.df[partner] + 1)
        ratio_by_type = ratios.groupby(self.df[TARGET_COL]).median().reindex(CLASSES)
        ratio_by_grade = ratios.groupby(self.df["Ag_fort"].map({0: "Ag faible", 1: "Ag fort"})).median()
        ratio_by_type.to_csv(self.outdir / "ratios_par_type.csv")
        ratio_by_grade.to_csv(self.outdir / "ratios_par_teneur.csv")
        self.ratios = ratios

        clusters = None
        cols = [c for c in PATHFINDERS if c in self.df.columns]
        rich = self.df[self.df["Ag_fort"] == 1]
        if len(cols) >= 3 and len(rich) >= 3 * n_clusters:
            prep = Pipeline([
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("log", FunctionTransformer(signed_log1p)),
                ("scaler", StandardScaler()),
            ])
            Z = prep.fit_transform(rich[cols])
            labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=self.random_state).fit_predict(Z)
            profile = rich[cols + [AG_COL]].groupby(labels).median()
            profile["n"] = pd.Series(labels).value_counts().sort_index().to_numpy()
            profile["part_MINERAI"] = rich.groupby(labels)[TARGET_COL].apply(lambda s: (s == "MINERAI").mean())
            profile.index.name = "groupe"
            profile.to_csv(self.outdir / "typologie_echantillons_riches_Ag.csv")
            clusters = profile
        else:
            logger.info("Typologie non calculée : pas assez d'échantillons riches en Ag")
        return {"ratio_by_type": ratio_by_type, "ratio_by_grade": ratio_by_grade, "clusters": clusters}

    # --- Figures ---
    def create_silver_visualizations(self, corr: pd.DataFrame) -> None:
        fig, axes = plt.subplots(1, 3, figsize=(20, 6))
        sns.boxplot(data=self.df, x=TARGET_COL, y=AG_COL, order=CLASSES, hue=TARGET_COL,
                    palette=TYPE_COLORS, legend=False, ax=axes[0])
        if (self.df[AG_COL] > 0).all():
            axes[0].set_yscale("log")
        axes[0].axhline(self.high_grade_threshold, color="black", ls="--", lw=1,
                        label=f"seuil teneur forte ({self.high_grade_threshold:.3g} g/t)")
        axes[0].legend(fontsize=8)
        axes[0].set_title("Ag par Type")

        top = corr.head(12).iloc[::-1]
        axes[1].barh(top["element"], top["spearman_rho"],
                     color=["#C44E52" if v < 0 else "#55A868" for v in top["spearman_rho"]])
        axes[1].axvline(0, color="black", lw=0.8)
        axes[1].set_title("Corrélation de Spearman avec Ag")

        if not self.ratios.empty:
            data = self.ratios.apply(np.log10).assign(**{TARGET_COL: self.df[TARGET_COL]})
            melted = data.melt(id_vars=TARGET_COL, var_name="ratio", value_name="log10")
            sns.boxplot(data=melted, x="ratio", y="log10", hue=TARGET_COL, hue_order=CLASSES,
                        palette=TYPE_COLORS, ax=axes[2])
            axes[2].set_ylabel("log10(ratio)")
            axes[2].set_title("Ratios Ag / métaux de base par Type")
        fig.tight_layout()
        fig.savefig(self.outdir / "analyse_argent.png", dpi=150)
        plt.close(fig)

    # --- Modèles (hold-out) ---
    def build_silver_prediction_models(self) -> dict:
        """Régression de log1p(Ag) et classification teneur forte, évaluées sur jeu de test."""
        X = self.df[[c for c in self.features if c != AG_COL]]
        ag = self.df[AG_COL]
        X_train, X_test, ag_train, ag_test = train_test_split(
            X, ag, test_size=0.2, random_state=self.random_state, stratify=self.df[TARGET_COL],
        )

        def make(est):
            return Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                             ("model", est)])

        reg = make(RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                         random_state=self.random_state)).fit(X_train, np.log1p(ag_train))
        pred_ag = np.expm1(reg.predict(X_test))
        r2_log = r2_score(np.log1p(ag_test), np.log1p(pred_ag))
        mae = mean_absolute_error(ag_test, pred_ag)

        # Seuil recalculé sur l'entraînement seul pour ne rien apprendre du test
        threshold = float(ag_train.quantile(self.high_grade_quantile))
        y_train, y_test = (ag_train > threshold).astype(int), (ag_test > threshold).astype(int)
        clf = make(RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                          n_jobs=-1, random_state=self.random_state)).fit(X_train, y_train)
        bal_acc = balanced_accuracy_score(y_test, clf.predict(X_test))
        auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1]) if y_test.nunique() == 2 else np.nan

        perm = permutation_importance(clf, X_test, y_test, scoring="balanced_accuracy",
                                      n_repeats=10, random_state=self.random_state)
        importance = pd.DataFrame({
            "element": X.columns, "importance": perm.importances_mean, "std": perm.importances_std,
        }).sort_values("importance", ascending=False)
        importance.to_csv(self.outdir / "importance_teneur_forte_holdout.csv", index=False)

        results = {
            "r2_log1p_test": float(r2_log), "mae_test_g_t": float(mae),
            "balanced_accuracy_test": float(bal_acc), "roc_auc_test": float(auc),
            "seuil_entrainement_g_t": threshold, "n_train": len(X_train), "n_test": len(X_test),
            "importance": importance,
        }
        logger.info("Régression log1p(Ag) : R² test = %.3f, MAE = %.3g g/t", r2_log, mae)
        logger.info("Classification teneur forte : balanced accuracy test = %.3f, ROC-AUC = %.3f", bal_acc, auc)
        return results

    # --- Rapport ---
    def generate_silver_report(self, corr, advanced, model_results) -> Path:
        path = self.outdir / "RAPPORT_ARGENT.md"
        ag = self.df[AG_COL].describe()
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Rapport - Minéralisation argentifère\n\n")
            f.write(f"Échantillons avec Ag : {len(self.df)}  \n")
            f.write(f"Ag médiane : {ag['50%']:.3g} g/t, moyenne : {ag['mean']:.3g} g/t, max : {ag['max']:.3g} g/t  \n")
            f.write(f"Seuil teneur forte (P{round(self.high_grade_quantile * 100)}) : {self.high_grade_threshold:.3g} g/t\n\n")
            f.write("## Éléments associés (descriptif)\n\n```\n")
            f.write(corr.head(10).to_string(index=False))
            f.write("\n```\n\n## Ratios médians par Type (descriptif)\n\n```\n")
            f.write(advanced["ratio_by_type"].to_string())
            if advanced["clusters"] is not None:
                f.write("\n```\n\n## Typologie des échantillons riches en Ag (médianes par groupe)\n\n```\n")
                f.write(advanced["clusters"].to_string())
            f.write("\n```\n\n## Modèles (évalués sur jeu de test)\n\n")
            f.write(f"- Régression log1p(Ag) : R² = {model_results['r2_log1p_test']:.3f}, "
                    f"MAE = {model_results['mae_test_g_t']:.3g} g/t\n")
            f.write(f"- Classification teneur forte : balanced accuracy = {model_results['balanced_accuracy_test']:.3f}, "
                    f"ROC-AUC = {model_results['roc_auc_test']:.3f}\n\n```\n")
            f.write(model_results["importance"].head(10).to_string(index=False))
            f.write("\n```\n")
        return path

    def run_complete_silver_analysis(self) -> dict:
        corr = self.identify_silver_associations()
        advanced = self.advanced_silver_analysis()
        self.create_silver_visualizations(corr)
        model_results = self.build_silver_prediction_models()
        report = self.generate_silver_report(corr, advanced, model_results)
        return {"correlations": corr, "associated_elements": self.associated,
                "advanced": advanced, "model_results": model_results, "report": report}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyse de la minéralisation argentifère.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Fichier Excel/CSV brut")
    parser.add_argument("--outdir", default=str(RESULTS_DIR / "silver"), help="Dossier de sortie")
    parser.add_argument("--quantile", type=float, default=0.75, help="Percentile du seuil de teneur forte")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    results = SilverMineralizationAnalyzer(args.data, args.outdir, args.quantile).run_complete_silver_analysis()
    print(f"\nÉléments associés à Ag : {', '.join(results['associated_elements']) or 'aucun'}")
    print(f"Rapport : {results['report']}")


if __name__ == "__main__":
    main()
