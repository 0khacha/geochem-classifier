"""Relations entre l'argent (Ag) et les autres éléments / oxydes.

- Corrélations Pearson (sur log1p) et Spearman, Ag vs chaque variable
- Nuages de points Ag vs variables les plus corrélées (échelle log)
- Régression RandomForest de log1p(Ag) : R² et importance par permutation
  calculés sur un jeu de test (hold-out) jamais vu à l'entraînement
- Option Lasso (coefficients signés, même hold-out)
- Minimums et P10 par Type

Les données sont lues brutes via ``load_encoded`` (mêmes règles de nettoyage
que l'entraînement), pas depuis un CSV suréchantillonné et normalisé.

Usage :
    python -m src.analyze_ag --data dataset/raw/BDD_ICP.xlsx [--with-lasso]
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
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LassoCV  # noqa: E402
from sklearn.metrics import mean_squared_error, r2_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, StandardScaler  # noqa: E402

from src.config import CLASSES, DEFAULT_DATA_PATH, FEATURE_COLUMNS, RANDOM_STATE, RESULTS_DIR, TARGET_COL  # noqa: E402
from src.preprocess import load_encoded, signed_log1p  # noqa: E402

logger = logging.getLogger(__name__)

AG_COL = "Ag (g/t)"
TYPE_COLORS = {"STERILE": "#4C72B0", "POTENTIEL": "#DD8452", "MINERAI": "#C44E52"}


def compute_correlations(df: pd.DataFrame, outdir: Path) -> tuple[pd.Series, pd.Series]:
    """Corrélations de Ag avec chaque variable (Pearson sur log1p, Spearman)."""
    features = [c for c in FEATURE_COLUMNS if c in df.columns]
    logged = df[features].apply(signed_log1p)
    pearson = logged.corr()[AG_COL].drop(AG_COL).sort_values(ascending=False)
    spearman = df[features].corr(method="spearman")[AG_COL].drop(AG_COL).sort_values(ascending=False)
    pearson.rename("pearson_log1p").to_csv(outdir / "correlations_pearson_Ag.csv")
    spearman.rename("spearman").to_csv(outdir / "correlations_spearman_Ag.csv")

    top = spearman.reindex(spearman.abs().sort_values(ascending=False).index).head(20)
    fig, ax = plt.subplots(figsize=(8, max(4, len(top) * 0.35)))
    ax.barh(top.index[::-1], top.values[::-1],
            color=["#C44E52" if v < 0 else "#55A868" for v in top.values[::-1]])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Corrélation de Spearman avec Ag")
    ax.set_title("Top corrélations avec Ag")
    fig.tight_layout()
    fig.savefig(outdir / "top_correlations_Ag.png", dpi=150)
    plt.close(fig)
    return pearson, spearman


def scatter_top_pairs(df: pd.DataFrame, spearman: pd.Series, outdir: Path, k: int = 6) -> None:
    """Ag vs les ``k`` variables les plus corrélées, couleur par Type."""
    candidates = spearman.abs().sort_values(ascending=False).head(k).index.tolist()
    ncols = 3
    nrows = int(np.ceil(len(candidates) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows), squeeze=False)
    for ax, feat in zip(axes.flat, candidates):
        for cls in CLASSES:
            sub = df[df[TARGET_COL] == cls]
            ax.scatter(sub[feat], sub[AG_COL], s=10, alpha=0.6, label=cls, color=TYPE_COLORS[cls])
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_xlabel(feat)
        ax.set_ylabel(AG_COL)
        ax.set_title(f"Ag vs {feat} (rho = {spearman[feat]:.2f})")
    for ax in list(axes.flat)[len(candidates):]:
        ax.set_visible(False)
    axes.flat[0].legend(title=TARGET_COL, fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "scatter_Ag_top_features.png", dpi=150)
    plt.close(fig)


def _split(df: pd.DataFrame, random_state: int):
    data = df[df[AG_COL].notna()]
    features = [c for c in FEATURE_COLUMNS if c != AG_COL and c in data.columns]
    X, y = data[features], np.log1p(data[AG_COL])
    return train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=data[TARGET_COL])


def regression_rf(df: pd.DataFrame, outdir: Path, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Prédire log1p(Ag) à partir des autres variables ; évaluation hold-out."""
    X_train, X_test, y_train, y_test = _split(df, random_state)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("rf", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=random_state)),
    ]).fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    with open(outdir / "rf_regression_metrics.txt", "w", encoding="utf-8") as f:
        f.write("Cible : log1p(Ag), évaluation sur jeu de test (hold-out)\n")
        f.write(f"R2: {r2:.4f}\nRMSE (log1p): {rmse:.4f}\n")
        f.write(f"n_train: {len(X_train)}, n_test: {len(X_test)}\n")
    logger.info("Régression RF de log1p(Ag) : R² test = %.3f, RMSE = %.3f", r2, rmse)

    perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=random_state)
    imp = pd.DataFrame({
        "Feature": X_test.columns, "Importance": perm.importances_mean, "Std": perm.importances_std,
    }).sort_values("Importance", ascending=False)
    imp.to_csv(outdir / "rf_feature_importance_for_Ag.csv", index=False)

    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["Feature"], top["Importance"], xerr=top["Std"], color="#4C72B0")
    ax.set_xlabel("Baisse du R² quand la variable est permutée (jeu de test)")
    ax.set_title("Variables qui expliquent Ag (importance par permutation)")
    fig.tight_layout()
    fig.savefig(outdir / "rf_feature_importance_for_Ag.png", dpi=150)
    plt.close(fig)
    return imp


def regression_lasso(df: pd.DataFrame, outdir: Path, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Lasso sur variables log-transformées et standardisées ; coefficients signés."""
    X_train, X_test, y_train, y_test = _split(df, random_state)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
        ("lasso", LassoCV(cv=5, random_state=random_state, max_iter=20000)),
    ]).fit(X_train, y_train)
    lasso = model.named_steps["lasso"]
    r2 = r2_score(y_test, model.predict(X_test))
    coefs = pd.DataFrame({"Feature": X_train.columns, "Coef": lasso.coef_}).sort_values("Coef", ascending=False)
    coefs.to_csv(outdir / "lasso_coefficients_for_Ag.csv", index=False)
    with open(outdir / "lasso_alpha.txt", "w", encoding="utf-8") as f:
        f.write(f"Alpha choisi: {lasso.alpha_:.6f}\nR2 test: {r2:.4f}\n")
    logger.info("Lasso log1p(Ag) : R² test = %.3f (alpha = %.4g)", r2, lasso.alpha_)

    top = coefs.reindex(coefs["Coef"].abs().sort_values(ascending=False).index).head(12)
    top = top.sort_values("Coef")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top["Feature"], top["Coef"], color=["#C44E52" if v < 0 else "#55A868" for v in top["Coef"]])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Coefficient (variables standardisées)")
    ax.set_title("Lasso : coefficients signés pour log1p(Ag)")
    fig.tight_layout()
    fig.savefig(outdir / "lasso_top_signed_coeffs_for_Ag.png", dpi=150)
    plt.close(fig)
    return coefs


def compute_minimums(df: pd.DataFrame, outdir: Path) -> pd.DataFrame:
    """Minimum et P10 de chaque variable par Type (statistique descriptive)."""
    features = [c for c in FEATURE_COLUMNS if c in df.columns]
    results = {}
    for cls in CLASSES:
        sub = df.loc[df[TARGET_COL] == cls, features]
        if sub.empty:
            continue
        results[f"{cls}_min"] = sub.min()
        results[f"{cls}_p10"] = sub.quantile(0.10)
    res = pd.DataFrame(results)
    res.to_csv(outdir / "minimums_by_type.csv")
    return res


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analyse des relations entre Ag et les autres variables.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Fichier Excel/CSV brut")
    parser.add_argument("--outdir", default=str(RESULTS_DIR / "ag"), help="Dossier de sortie")
    parser.add_argument("--with-lasso", action="store_true", help="Inclure une régression Lasso")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df = load_encoded(args.data)

    pearson, spearman = compute_correlations(df, outdir)
    scatter_top_pairs(df, spearman, outdir)
    imp = regression_rf(df, outdir)
    if args.with_lasso:
        regression_lasso(df, outdir)
    minimums = compute_minimums(df, outdir)

    with open(outdir / "SUMMARY.md", "w", encoding="utf-8") as f:
        f.write("# Résultats - Analyse Ag\n\n")
        f.write("## Corrélations de Spearman avec Ag (top 10, |rho|)\n\n```\n")
        f.write(spearman.reindex(spearman.abs().sort_values(ascending=False).index).head(10).to_string())
        f.write("\n```\n\n## Variables qui expliquent Ag (permutation, jeu de test)\n\n```\n")
        f.write(imp.head(10).to_string(index=False))
        f.write("\n```\n\n## Minimums et P10 par Type\n\n```\n")
        f.write(minimums.to_string())
        f.write("\n```\n")
    print(f"\nRésultats écrits dans : {outdir}")
    print("Top 5 corrélations (Spearman) avec Ag :")
    print(spearman.reindex(spearman.abs().sort_values(ascending=False).index).head(5).to_string())


if __name__ == "__main__":
    main()
