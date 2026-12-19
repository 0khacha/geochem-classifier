"""Entraînement du classifieur géochimique sans fuite de données.

Toutes les étapes ajustées sur les données (imputation, transformation log,
normalisation, modèle) sont dans un seul ``Pipeline`` scikit-learn : elles
ne voient que les plis d'entraînement en validation croisée, puis que le jeu
d'entraînement pour le modèle final. Le jeu de test (hold-out) n'est utilisé
qu'une seule fois, pour l'évaluation finale.

Usage :
    python -m src.train --data dataset/raw/BDD_ICP.xlsx --model all
    python -m src.train --model rf --group-col Sondage
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (  # noqa: E402
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from src.config import (  # noqa: E402
    CLASSES,
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    EXCLUDED_FEATURES,
    RANDOM_STATE,
    RESULTS_DIR,
    TARGET_COL,
)
from src.preprocess import feature_columns, load_encoded, signed_log1p  # noqa: E402

logger = logging.getLogger(__name__)

MODEL_NAMES = ["rf", "extratrees", "hgb", "svm", "logreg"]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def make_estimator(name: str, random_state: int = RANDOM_STATE):
    """Classifieur de base, avec pondération des classes (pas de suréchantillonnage)."""
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            n_jobs=-1, random_state=random_state,
        )
    if name == "extratrees":
        return ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            n_jobs=-1, random_state=random_state,
        )
    if name == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=0.1, max_iter=300, early_stopping=True,
            class_weight="balanced", random_state=random_state,
        )
    if name == "svm":
        return SVC(
            C=10.0, gamma="scale", probability=True, class_weight="balanced",
            random_state=random_state,
        )
    if name == "logreg":
        return LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")
    raise ValueError(f"Modèle inconnu : {name!r} (choix : {MODEL_NAMES})")


def build_pipeline(name: str, random_state: int = RANDOM_STATE) -> Pipeline:
    """Imputation médiane -> log1p -> standardisation -> modèle."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
        ("model", make_estimator(name, random_state)),
    ])


# ---------------------------------------------------------------------------
# Découpage
# ---------------------------------------------------------------------------
def split_indices(y, groups=None, test_size=0.2, random_state=RANDOM_STATE):
    """Indices (positionnels) train / test.

    Sans groupes : découpage stratifié classique.
    Avec groupes : découpage stratifié groupé (un sondage / une zone est
    entièrement d'un seul côté).
    """
    y = np.asarray(y)
    idx = np.arange(len(y))
    if groups is None:
        train_idx, test_idx = train_test_split(
            idx, test_size=test_size, stratify=y, random_state=random_state
        )
        return np.sort(train_idx), np.sort(test_idx)

    n_splits = max(2, int(round(1 / test_size)))
    n_groups = pd.Series(groups).nunique()
    if n_groups < n_splits:
        raise ValueError(
            f"Seulement {n_groups} groupes distincts : impossible de réserver "
            f"~{test_size:.0%} des groupes pour le test."
        )
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf.split(idx, y, groups))
    return np.sort(train_idx), np.sort(test_idx)


def make_cv(y, groups=None, n_splits=5, random_state=RANDOM_STATE):
    """Validation croisée stratifiée (groupée si ``groups`` est fourni)."""
    min_class = int(pd.Series(y).value_counts().min())
    n_splits = max(2, min(n_splits, min_class))
    if groups is None:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    n_splits = max(2, min(n_splits, pd.Series(groups).nunique()))
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


# ---------------------------------------------------------------------------
# Comparaison et évaluation
# ---------------------------------------------------------------------------
def compare_models(names, X_train, y_train, groups_train=None, random_state=RANDOM_STATE):
    """Macro-F1 en validation croisée, sur le jeu d'entraînement uniquement."""
    cv = make_cv(y_train, groups_train, random_state=random_state)
    results = {}
    for name in names:
        scores = cross_validate(
            build_pipeline(name, random_state), X_train, y_train,
            groups=groups_train, cv=cv,
            scoring={"f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy"},
            n_jobs=None, error_score="raise",
        )
        results[name] = {
            "cv_f1_macro_mean": float(scores["test_f1_macro"].mean()),
            "cv_f1_macro_std": float(scores["test_f1_macro"].std()),
            "cv_balanced_accuracy_mean": float(scores["test_balanced_accuracy"].mean()),
            "n_splits": int(cv.get_n_splits()),
        }
        logger.info(
            "  %-11s macro-F1 CV = %.3f ± %.3f",
            name, results[name]["cv_f1_macro_mean"], results[name]["cv_f1_macro_std"],
        )
    return results


def evaluate(pipeline, X_test, y_test, results_dir: Path, random_state=RANDOM_STATE):
    """Évaluation unique sur le hold-out + importance par permutation."""
    results_dir.mkdir(parents=True, exist_ok=True)
    model_classes = list(pipeline.classes_)
    labels = [c for c in CLASSES if c in model_classes]

    y_pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)  # colonnes dans l'ordre de classes_

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", labels=labels)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
    }
    try:
        metrics["roc_auc_ovr"] = float(
            roc_auc_score(y_test, proba, multi_class="ovr", labels=model_classes)
        )
    except ValueError as exc:  # une classe absente du test
        logger.warning("ROC-AUC non calculable : %s", exc)
        metrics["roc_auc_ovr"] = None

    report = classification_report(
        y_test, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    metrics["per_class"] = {
        c: {k: float(report[c][k]) for k in ("precision", "recall", "f1-score", "support")}
        for c in labels
    }
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    metrics["confusion_matrix"] = {"labels": labels, "matrix": cm.tolist()}

    logger.info("\nÉvaluation sur le jeu de test (hold-out, %d échantillons) :", len(y_test))
    logger.info("  Accuracy           : %.3f", metrics["accuracy"])
    logger.info("  Macro-F1           : %.3f", metrics["f1_macro"])
    logger.info("  Balanced accuracy  : %.3f", metrics["balanced_accuracy"])
    if metrics["roc_auc_ovr"] is not None:
        logger.info("  ROC-AUC (OvR)      : %.3f", metrics["roc_auc_ovr"])
    logger.info(
        "\nRapport par classe :\n%s",
        classification_report(y_test, y_pred, labels=labels, zero_division=0),
    )
    if "POTENTIEL" in metrics["per_class"]:
        pot = metrics["per_class"]["POTENTIEL"]
        logger.info(
            ">>> Rappel POTENTIEL (classe la plus difficile) : %.3f "
            "(%d échantillons POTENTIEL dans le test)",
            pot["recall"], pot["support"],
        )
    logger.info("Matrice de confusion (lignes = vrai, colonnes = prédit) %s :\n%s", labels, cm)

    # --- Matrice de confusion (PNG) ---
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matrice de confusion (jeu de test)")
    fig.tight_layout()
    fig.savefig(results_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # --- Importance par permutation, sur le jeu de test ---
    perm = permutation_importance(
        pipeline, X_test, y_test, scoring="f1_macro", n_repeats=10,
        random_state=random_state, n_jobs=None,
    )
    importance = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(results_dir / "permutation_importance.csv", index=False)

    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#4C72B0")
    ax.set_xlabel("Baisse du macro-F1 quand la variable est permutée")
    ax.set_title("Importance par permutation (jeu de test) - top 15")
    fig.tight_layout()
    fig.savefig(results_dir / "permutation_importance.png", dpi=150)
    plt.close(fig)

    logger.info("\nTop 10 variables (importance par permutation) :\n%s",
                importance.head(10).to_string(index=False))
    metrics["permutation_importance_top10"] = importance.head(10).to_dict(orient="records")
    return metrics


# ---------------------------------------------------------------------------
# Entraînement complet
# ---------------------------------------------------------------------------
def train(
    data=DEFAULT_DATA_PATH,
    model="all",
    group_col=None,
    test_size=0.2,
    out=DEFAULT_MODEL_PATH,
    results_dir=RESULTS_DIR,
    drop_cols=None,
    random_state=RANDOM_STATE,
    all_features=False,
):
    """Charger, découper, comparer, entraîner, évaluer et sauvegarder.

    Par défaut, les colonnes de ``config.EXCLUDED_FEATURES`` ne sont pas
    utilisées (voir experiments/robustness) ; ``all_features=True`` les garde.

    Returns:
        dict : l'objet sauvegardé (pipeline + métadonnées), avec en plus
        les indices train/test sous la clé ``split`` (non sauvegardés).
    """
    out, results_dir = Path(out), Path(results_dir)
    excluded = [] if all_features else list(EXCLUDED_FEATURES)
    drop_cols = list(dict.fromkeys(excluded + list(drop_cols or [])))
    columns = feature_columns(drop_cols)
    keep = [group_col] if group_col else None
    df = load_encoded(data, drop_cols=drop_cols, keep_cols=keep)
    if excluded:
        logger.info("Colonnes exclues du modèle de production : %s", excluded)
    X, y = df[columns], df[TARGET_COL]
    groups = df[group_col].astype(str).to_numpy() if group_col else None

    # 1. Découpage AVANT tout ajustement
    train_idx, test_idx = split_indices(y, groups, test_size, random_state)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups[train_idx] if groups is not None else None
    logger.info(
        "Découpage %s : %d entraînement / %d test",
        f"groupé par '{group_col}'" if group_col else "stratifié",
        len(train_idx), len(test_idx),
    )

    # 2. Choix du modèle par validation croisée sur l'entraînement seul
    names = MODEL_NAMES if model == "all" else [model]
    logger.info("\nValidation croisée sur le jeu d'entraînement :")
    cv_results = compare_models(names, X_train, y_train, groups_train, random_state)
    best = max(cv_results, key=lambda n: cv_results[n]["cv_f1_macro_mean"])
    if len(names) > 1:
        logger.info("Meilleur modèle (macro-F1 CV) : %s", best)

    # 3. Ajustement final sur tout le jeu d'entraînement
    pipeline = build_pipeline(best, random_state).fit(X_train, y_train)

    # 4. Évaluation unique sur le hold-out
    metrics = evaluate(pipeline, X_test, y_test, results_dir, random_state)

    bundle = {
        "pipeline": pipeline,
        "model_name": best,
        "columns": columns,
        "excluded_features": excluded,
        "classes": [str(c) for c in pipeline.classes_],
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_file": Path(data).name,
        "group_col": group_col,
        "test_size": test_size,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "cv_results": cv_results,
        "metrics": metrics,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)

    summary = {k: v for k, v in bundle.items() if k != "pipeline"}
    summary["model_path"] = str(out)
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info("\nPipeline sauvegardé : %s", out)
    logger.info("Métriques sauvegardées : %s", results_dir / "metrics.json")

    bundle["split"] = {"train_idx": train_idx, "test_idx": test_idx, "X": X, "y": y}
    return bundle


def main(argv=None):
    parser = argparse.ArgumentParser(description="Entraîner le classifieur géochimique.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Fichier Excel/CSV brut")
    parser.add_argument("--model", default="all", choices=MODEL_NAMES + ["all"],
                        help="Modèle à entraîner, ou 'all' pour comparer en validation croisée")
    parser.add_argument("--group-col", default=None,
                        help="Colonne d'identifiant de sondage / zone pour une validation groupée")
    parser.add_argument("--test-size", type=float, default=0.2, help="Part réservée au test")
    parser.add_argument("--out", default=str(DEFAULT_MODEL_PATH), help="Chemin du pipeline sauvegardé")
    parser.add_argument("--results-dir", default=str(RESULTS_DIR), help="Dossier des résultats")
    parser.add_argument("--drop-cols", nargs="*", default=None,
                        help="Variables à exclure (ex. --drop-cols \"Nb (g/t)\")")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Graine aléatoire")
    parser.add_argument("--all-features", action="store_true",
                        help="Utiliser aussi les colonnes de config.EXCLUDED_FEATURES")
    args = parser.parse_args(argv)

    if not 0 < args.test_size < 1:
        parser.error("--test-size doit être entre 0 et 1")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train(
        data=args.data, model=args.model, group_col=args.group_col,
        test_size=args.test_size, out=args.out, results_dir=args.results_dir,
        drop_cols=args.drop_cols, random_state=args.seed, all_features=args.all_features,
    )


if __name__ == "__main__":
    main()
