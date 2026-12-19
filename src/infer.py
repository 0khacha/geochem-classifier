"""Prédiction de la catégorie d'échantillons géochimiques.

Usage en ligne de commande :
    python -m src.infer --input nouveaux.xlsx --output predictions.csv

Usage en Python :
    from src.infer import predict_sample, predict_file
    predict_sample({"Ag (g/t)": "<0,5", "Pb (g/t)": 1250, ...})
    predict_file("nouveaux.xlsx")

Les valeurs brutes (``"12,5"``, ``"<0,5"``, ``">10000"``, cellules vides)
sont converties avec exactement les mêmes règles qu'à l'entraînement
(``src.preprocess.parse_value``). Les valeurs absentes sont imputées par la
médiane d'entraînement, à l'intérieur du pipeline.
"""
from __future__ import annotations

import argparse
import logging
import warnings
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from src.config import CLASSES, DEFAULT_MODEL_PATH, FEATURE_COLUMNS
from src.preprocess import clean_features, match_columns, read_table

logger = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _load_bundle_cached(path: str, mtime: float) -> dict:
    with warnings.catch_warnings():
        # L'avertissement de version est remplacé par un message plus clair
        warnings.filterwarnings("ignore", message=".*Trying to unpickle estimator.*")
        bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError(
            f"{path} n'est pas un pipeline produit par src.train. "
            "Réentraîner avec : python -m src.train"
        )
    trained_with = bundle.get("sklearn_version")
    if trained_with and trained_with != sklearn.__version__:
        logger.warning(
            "Modèle entraîné avec scikit-learn %s, version installée %s : "
            "réentraîner si les prédictions semblent incohérentes.",
            trained_with, sklearn.__version__,
        )
    return bundle


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict:
    """Charger l'objet sauvegardé par ``src.train`` (pipeline + métadonnées)."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {path}. Entraîner d'abord : python -m src.train"
        )
    return _load_bundle_cached(str(path.resolve()), path.stat().st_mtime)


def _predict_frame(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    """Prédiction + probabilités, colonnes alignées sur ``classes_``."""
    pipeline = bundle["pipeline"]
    proba = pipeline.predict_proba(X)
    out = pd.DataFrame(index=X.index)
    out["prediction"] = pipeline.predict(X)
    # Toujours passer par classes_ du modèle, jamais par un indice codé en dur.
    # Les colonnes sont seulement présentées dans l'ordre STERILE, POTENTIEL, MINERAI.
    model_classes = [str(c) for c in pipeline.classes_]
    ordered = [c for c in CLASSES if c in model_classes]
    ordered += [c for c in model_classes if c not in ordered]
    for cls in ordered:
        out[f"proba_{cls}"] = proba[:, model_classes.index(cls)]
    return out


def sample_to_frame(sample, columns: Sequence[str]) -> pd.DataFrame:
    """Convertir un échantillon (dict ou liste) en DataFrame d'une ligne."""
    columns = list(columns)
    if isinstance(sample, Mapping):
        raw = pd.DataFrame([dict(sample)])
    elif isinstance(sample, (str, bytes)):
        raise TypeError("sample doit être un dict {colonne: valeur} ou une liste de valeurs")
    elif isinstance(sample, Sequence) or hasattr(sample, "__len__"):
        values = list(sample)
        # Liste complète au format d'entrée (36 valeurs) ou liste des seules colonnes du modèle
        if len(values) == len(FEATURE_COLUMNS):
            names = FEATURE_COLUMNS
        elif len(values) == len(columns):
            names = columns
        else:
            raise ValueError(
                f"{len(values)} valeurs fournies ; attendu {len(FEATURE_COLUMNS)} (ordre : {FEATURE_COLUMNS}) "
                f"ou {len(columns)} (colonnes du modèle : {columns})"
            )
        raw = pd.DataFrame([values], columns=names, dtype=object)
    else:
        raise TypeError("sample doit être un dict {colonne: valeur} ou une liste de valeurs")
    return raw


def log_ignored_inputs(df: pd.DataFrame, columns: Sequence[str]) -> list[str]:
    """Signaler (niveau info) les colonnes d'entrée connues que le modèle n'utilise pas.

    Cas de Nb et PF (``config.EXCLUDED_FEATURES``) : présents dans le format
    d'entrée, exclus du modèle de production.
    """
    present = match_columns(df, FEATURE_COLUMNS)
    ignored = [c for c in FEATURE_COLUMNS if c in present and c not in set(columns)]
    if ignored:
        logger.info("Colonnes présentes mais non utilisées par le modèle (ignorées) : %s", ignored)
    return ignored


def predict_sample(sample, model_path: str | Path = DEFAULT_MODEL_PATH, bundle: dict | None = None) -> dict:
    """Prédire la catégorie d'un échantillon.

    Args:
        sample: dict ``{colonne: valeur}`` (recommandé ; les colonnes absentes
            sont imputées) ou liste de valeurs dans l'ordre documenté
            (``src.config.FEATURE_COLUMNS``). Les chaînes brutes comme
            ``"<0,5"`` sont acceptées.
        model_path: chemin du pipeline sauvegardé
        bundle: objet déjà chargé par ``load_model`` (évite un rechargement)

    Returns:
        dict : ``{"prediction": "MINERAI", "probabilities": {"STERILE": ..., ...},
        "missing_columns": [...], "unexpected_columns": [...]}``
    """
    bundle = bundle or load_model(model_path)
    columns = bundle["columns"]
    raw = sample_to_frame(sample, columns)
    log_ignored_inputs(raw, columns)
    X, missing, unexpected = clean_features(raw, columns)
    if missing:
        logger.warning("Colonnes absentes (imputées par la médiane) : %s", missing)
    if unexpected:
        logger.warning("Colonnes inattendues (ignorées) : %s", unexpected)

    row = _predict_frame(bundle, X).iloc[0]
    probabilities = {
        col.removeprefix("proba_"): float(row[col]) for col in row.index if col.startswith("proba_")
    }
    return {
        "prediction": str(row["prediction"]),
        "probabilities": probabilities,
        "missing_columns": missing,
        "unexpected_columns": unexpected,
    }


def predict_dataframe(df: pd.DataFrame, bundle: dict) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Prédire un DataFrame brut ; retourne (résultat, manquantes, inattendues)."""
    columns = bundle["columns"]
    log_ignored_inputs(df, columns)
    X, missing, unexpected = clean_features(df, columns)
    if missing:
        logger.warning("Colonnes absentes du fichier (imputées par la médiane) : %s", missing)
    if unexpected:
        logger.warning("Colonnes inattendues (ignorées pour la prédiction) : %s", unexpected)
    preds = _predict_frame(bundle, X)
    result = df.copy()
    for col in preds.columns:
        result[col] = preds[col]
    return result, missing, unexpected


def predict_file(path: str | Path, model_path: str | Path = DEFAULT_MODEL_PATH, bundle: dict | None = None) -> pd.DataFrame:
    """Prédire tous les échantillons d'un fichier Excel/CSV.

    Retourne le tableau d'origine complété par les colonnes ``prediction``,
    ``proba_STERILE``, ``proba_POTENTIEL`` et ``proba_MINERAI``.
    """
    bundle = bundle or load_model(model_path)
    result, _, _ = predict_dataframe(read_table(path), bundle)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Prédire la catégorie d'échantillons ICP.")
    parser.add_argument("--input", required=True, help="Fichier Excel/CSV à prédire")
    parser.add_argument("--output", default="predictions.csv", help="Fichier CSV (ou .xlsx) de sortie")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Pipeline sauvegardé")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    result = predict_file(args.input, model_path=args.model)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() in {".xlsx", ".xls"}:
        result.to_excel(out, index=False)
    else:
        result.to_csv(out, index=False)

    print(f"{len(result)} échantillon(s) prédit(s) -> {out}")
    print("Répartition des prédictions :")
    print(result["prediction"].value_counts().to_string())


if __name__ == "__main__":
    main()
