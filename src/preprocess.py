"""Lecture et nettoyage des données ICP.

Une seule implémentation du nettoyage, partagée par l'entraînement,
l'inférence et les scripts d'analyse :

- ``parse_value``      : convertit une valeur brute de laboratoire en float
- ``normalize_label``  : normalise les libellés de la colonne Type
- ``clean_features``   : extrait et convertit les colonnes attendues
- ``load_encoded``     : DataFrame nettoyé (variables + Type normalisé)
- ``load_dataset``     : (X, y) prêts pour le pipeline

Aucune imputation, normalisation ni rééquilibrage n'est fait ici : ces
étapes sont dans le pipeline scikit-learn (voir ``src.train``) afin d'être
ajustées uniquement sur les données d'entraînement.
"""
from __future__ import annotations

import argparse
import logging
import math
import numbers
import re
import unicodedata
from pathlib import Path
from typing import IO, Iterable

import numpy as np
import pandas as pd

from src.config import (
    CLASSES,
    DEFAULT_DATA_PATH,
    FEATURE_COLUMNS,
    SIGNED_COLUMNS,
    TARGET_COL,
)

logger = logging.getLogger(__name__)

# Chaînes interprétées comme "valeur absente"
_MISSING_TOKENS = {
    "", "nd", "n.d", "n.d.", "na", "n/a", "nan", "none", "null",
    "-", "--", "---", "?", "x",
}

# Variantes de libellés acceptées -> classe canonique
_LABEL_ALIASES = {
    "STERILE": "STERILE",
    "STERILES": "STERILE",
    "POTENTIEL": "POTENTIEL",
    "POTENTIELLE": "POTENTIEL",
    "POTENTIAL": "POTENTIEL",
    "MINERAI": "MINERAI",
    "MINERAIS": "MINERAI",
    "ORE": "MINERAI",
}


# ---------------------------------------------------------------------------
# Valeurs
# ---------------------------------------------------------------------------
def parse_value(value, allow_negative: bool = False) -> float:
    """Convertir une valeur brute de laboratoire en float.

    Règles :
    - virgule décimale : ``"12,5"`` -> 12.5
    - ``"<x"`` (sous la limite de détection) -> x / 2
    - ``">x"`` (au-dessus de la limite haute) -> x
    - valeur négative (convention labo pour "< |x|") -> |x| / 2,
      sauf si ``allow_negative`` est vrai (ex. perte au feu)
    - vide, ``nd``, ``-`` ou non convertible -> NaN (jamais 0)
    """
    if value is None or isinstance(value, bool):
        return math.nan

    if isinstance(value, numbers.Number):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return math.nan
        return _apply_sign_rule(number, allow_negative)

    if not isinstance(value, str):
        return math.nan

    text = value.strip().replace("\u00a0", "").replace(" ", "")
    if text.lower() in _MISSING_TOKENS:
        return math.nan
    text = text.replace(",", ".")

    censor = None
    if text[0] in "<≤":
        censor, text = "<", text[1:].lstrip("=")
    elif text[0] in ">≥":
        censor, text = ">", text[1:].lstrip("=")

    try:
        number = float(text)
    except ValueError:
        return math.nan
    if math.isnan(number) or math.isinf(number):
        return math.nan

    if censor == "<":
        return abs(number) / 2
    if censor == ">":
        return abs(number)
    return _apply_sign_rule(number, allow_negative)


def _apply_sign_rule(number: float, allow_negative: bool) -> float:
    if number < 0 and not allow_negative:
        return abs(number) / 2
    return number


def signed_log1p(x):
    """log1p symétrique : sign(x) * log(1 + |x|).

    Identique à log1p pour les valeurs positives et défini pour les rares
    valeurs négatives conservées (perte au feu).
    """
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


# ---------------------------------------------------------------------------
# Libellés
# ---------------------------------------------------------------------------
def normalize_label(label) -> str | None:
    """Normaliser un libellé (casse, accents, espaces).

    ``"Stérile"``, ``"STERILE"``, ``" sterile "`` -> ``"STERILE"``.
    Retourne ``None`` si le libellé est absent ou inconnu.
    """
    if label is None or (isinstance(label, float) and math.isnan(label)):
        return None
    text = unicodedata.normalize("NFKD", str(label))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^A-Za-z]", "", text).upper()
    return _LABEL_ALIASES.get(text)


# ---------------------------------------------------------------------------
# Colonnes
# ---------------------------------------------------------------------------
def _column_key(name) -> str:
    """Clé de comparaison tolérante pour les noms de colonnes."""
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", "", text).lower()


def match_columns(df: pd.DataFrame, expected: Iterable[str]) -> dict[str, str]:
    """Associer chaque colonne attendue à une colonne du DataFrame.

    La comparaison ignore la casse, les espaces et les accents
    (``"SiO2(%) "`` correspond à ``"SiO2 (%)"``).
    Retourne ``{colonne_attendue: colonne_du_fichier}``.
    """
    available = {}
    for col in df.columns:
        available.setdefault(_column_key(col), col)
    mapping = {}
    for col in expected:
        key = _column_key(col)
        if key in available:
            mapping[col] = available[key]
    return mapping


def clean_features(
    df: pd.DataFrame,
    columns: Iterable[str] = FEATURE_COLUMNS,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Extraire et convertir les colonnes attendues, dans l'ordre attendu.

    Returns:
        (X, manquantes, inattendues)
        - X : DataFrame float avec exactement ``columns`` (NaN si absente)
        - manquantes : colonnes attendues absentes du fichier
        - inattendues : colonnes du fichier non utilisées (hors ``Type``)
    """
    columns = list(columns)
    mapping = match_columns(df, columns)
    missing = [c for c in columns if c not in mapping]
    used = set(mapping.values())
    target_keys = {_column_key(TARGET_COL)}
    # Les colonnes du format d'entrée (36 variables) non utilisées par le modèle
    # sont ignorées sans être signalées comme inattendues.
    known_keys = target_keys | {_column_key(c) for c in FEATURE_COLUMNS}
    unexpected = [
        str(c) for c in df.columns
        if c not in used and _column_key(c) not in known_keys
    ]

    data = {}
    for col in columns:
        if col in mapping:
            allow_negative = col in SIGNED_COLUMNS
            data[col] = [parse_value(v, allow_negative) for v in df[mapping[col]]]
        else:
            data[col] = [math.nan] * len(df)
    X = pd.DataFrame(data, index=df.index, columns=columns, dtype=float)
    return X, missing, unexpected


# ---------------------------------------------------------------------------
# Fichiers
# ---------------------------------------------------------------------------
def read_table(source: str | Path | IO, name: str | None = None) -> pd.DataFrame:
    """Lire un fichier Excel ou CSV sans conversion automatique des valeurs.

    Les CSV sont lus en texte (``"12,5"`` reste une chaîne et sera converti
    par ``parse_value``), avec détection automatique du séparateur.
    ``source`` peut être un chemin ou un objet fichier (``name`` donne alors
    l'extension).
    """
    filename = name or getattr(source, "name", None) or str(source)
    suffix = Path(str(filename)).suffix.lower()
    if suffix in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(source)
    if suffix in {".csv", ".txt", ".tsv"}:
        return pd.read_csv(
            source, sep=None, engine="python", dtype=str,
            keep_default_na=False, encoding="utf-8-sig",
        )
    raise ValueError(f"Format de fichier non pris en charge : {filename!r} (attendu .xlsx, .xls ou .csv)")


def load_encoded(
    path: str | Path = DEFAULT_DATA_PATH,
    drop_cols: Iterable[str] | None = None,
    keep_cols: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Charger et nettoyer le jeu de données.

    Args:
        path: fichier Excel/CSV contenant la colonne ``Type``
        drop_cols: variables explicatives à exclure (parmi les 36)
        keep_cols: colonnes non explicatives à conserver telles quelles
            (ex. identifiant de sondage pour une validation groupée)

    Returns:
        DataFrame : variables (float, NaN si absente/illisible), ``Type``
        normalisé (STERILE / POTENTIEL / MINERAI), puis ``keep_cols``.
        Les lignes à libellé inconnu et les doublons exacts sont retirés.
    """
    raw = read_table(path)
    target_map = match_columns(raw, [TARGET_COL])
    if TARGET_COL not in target_map:
        raise ValueError(f"Colonne cible '{TARGET_COL}' introuvable dans {path}")
    target_src = target_map[TARGET_COL]

    keep_cols = list(keep_cols or [])
    keep_map = match_columns(raw, keep_cols)
    absent_keep = [c for c in keep_cols if c not in keep_map]
    if absent_keep:
        raise ValueError(f"Colonne(s) introuvable(s) dans {path} : {absent_keep}")

    feature_cols = feature_columns(drop_cols)
    X, missing, unexpected = clean_features(raw, feature_cols)
    if missing:
        raise ValueError(
            f"Colonne(s) attendue(s) absente(s) de {path} : {missing}. "
            "Utiliser --drop-cols pour les exclure explicitement."
        )
    ignored = [c for c in unexpected if c not in keep_map.values()]
    if ignored:
        logger.info("Colonnes ignorées (non utilisées comme variables) : %s", ignored)

    # --- Libellés ---
    labels = raw[target_src].map(normalize_label)
    unknown = raw.loc[labels.isna(), target_src]
    if len(unknown):
        counts = unknown.astype(str).value_counts().to_dict()
        logger.warning(
            "%d ligne(s) retirée(s) : libellé Type absent ou inconnu %s",
            len(unknown), counts,
        )

    df = X.copy()
    df[TARGET_COL] = labels
    for col in keep_cols:
        df[col] = raw[keep_map[col]]
    df = df[labels.notna()]

    # --- Doublons exacts ---
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_dup = n_before - len(df)
    logger.info("Doublons exacts retirés : %d", n_dup)

    conflicts = df.duplicated(subset=feature_cols, keep=False).sum()
    if conflicts:
        logger.warning(
            "%d ligne(s) ont des analyses identiques mais des Types différents", conflicts
        )

    logger.info(
        "Jeu de données : %d échantillons, %d variables. Répartition : %s",
        len(df), len(feature_cols),
        df[TARGET_COL].value_counts().reindex(CLASSES, fill_value=0).to_dict(),
    )
    return df


def load_dataset(
    path: str | Path = DEFAULT_DATA_PATH,
    drop_cols: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Charger le jeu de données nettoyé sous forme ``(X, y)``."""
    df = load_encoded(path, drop_cols=drop_cols)
    feature_cols = feature_columns(drop_cols)
    return df[feature_cols], df[TARGET_COL]


def feature_columns(drop_cols: Iterable[str] | None = None) -> list[str]:
    """Liste des variables utilisées, après exclusion de ``drop_cols``."""
    if not drop_cols:
        return list(FEATURE_COLUMNS)
    drop_keys = {_column_key(c) for c in drop_cols}
    unknown = drop_keys - {_column_key(c) for c in FEATURE_COLUMNS}
    if unknown:
        logger.warning("--drop-cols : colonne(s) inconnue(s) ignorée(s) : %s", sorted(unknown))
    return [c for c in FEATURE_COLUMNS if _column_key(c) not in drop_keys]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Contrôle du nettoyage des données ICP.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Fichier Excel/CSV brut")
    parser.add_argument("--drop-cols", nargs="*", default=None, help="Variables à exclure")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    X, y = load_dataset(args.data, drop_cols=args.drop_cols)
    print("\nRépartition des classes :")
    print(y.value_counts().reindex(CLASSES, fill_value=0).to_string())
    print("\nValeurs manquantes par variable (imputées par la médiane dans le pipeline) :")
    na = X.isna().sum()
    print(na[na > 0].sort_values(ascending=False).to_string() or "aucune")


if __name__ == "__main__":
    main()
