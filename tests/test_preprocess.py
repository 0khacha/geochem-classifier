import math

import pandas as pd
import pytest

from src.config import CLASSES, FEATURE_COLUMNS
from src.preprocess import load_dataset, load_encoded, normalize_label, parse_value, read_table
from tests.make_synthetic import make_synthetic


@pytest.mark.parametrize(
    "raw, expected",
    [
        (12.5, 12.5),
        ("12,5", 12.5),
        (" 12,5 ", 12.5),
        ("<0,5", 0.25),
        ("< 0.5", 0.25),
        ("<20", 10.0),
        (">10000", 10000.0),
        (">10 000", 10000.0),
        (-2, 1.0),
        ("-0,4", 0.2),
        (0, 0.0),
        ("0", 0.0),
    ],
)
def test_parse_value_numbers(raw, expected):
    assert parse_value(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", [None, "", "   ", "nd", "ND", "n.d.", "-", "--", "abc", "<", float("nan"), True])
def test_parse_value_missing_is_nan_not_zero(raw):
    assert math.isnan(parse_value(raw))


def test_parse_value_allow_negative_keeps_sign():
    assert parse_value(-1.5, allow_negative=True) == -1.5
    assert parse_value("-1,5", allow_negative=True) == -1.5
    # une valeur censurée reste positive
    assert parse_value("<0,2", allow_negative=True) == pytest.approx(0.1)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Sterile", "STERILE"), ("Stérile", "STERILE"), ("STERILE", "STERILE"), (" sterile ", "STERILE"),
        ("STÉRILE", "STERILE"), ("Potentiel", "POTENTIEL"), ("potentiel", "POTENTIEL"),
        ("Minerai", "MINERAI"), ("minerai ", "MINERAI"), ("MINERAI", "MINERAI"),
    ],
)
def test_normalize_label_variants(raw, expected):
    assert normalize_label(raw) == expected


@pytest.mark.parametrize("raw", [None, float("nan"), "", "inconnu", "Stérile?x"])
def test_normalize_label_unknown(raw):
    assert normalize_label(raw) is None


def test_load_dataset_cleaning(synthetic_xlsx, caplog):
    raw = read_table(synthetic_xlsx)
    caplog.set_level("INFO")
    X, y = load_dataset(synthetic_xlsx)

    # colonnes : exactement les 36 attendues, dans l'ordre, en float
    assert list(X.columns) == FEATURE_COLUMNS
    assert all(dt.kind == "f" for dt in X.dtypes)
    assert "Echantillon" not in X.columns

    # libellés normalisés, inconnus retirés, doublons retirés et journalisés
    assert set(y.unique()) <= set(CLASSES)
    n_unknown = (raw["Type"] == "inconnu").sum()
    assert len(X) == len(raw) - n_unknown - 8
    assert "Doublons exacts retirés : 8" in caplog.text
    assert "inconnu" in caplog.text

    # valeurs censurées et absentes
    assert X["Ag (g/t)"].min() == pytest.approx(0.25)          # "<0,5" -> 0.25
    assert X["Pb (g/t)"].max() == pytest.approx(10000)          # ">10000" -> 10000
    assert X["Nb (g/t)"].isna().any()                           # vides -> NaN, pas 0
    assert X["K2O (%)"].isna().any()                            # "nd" -> NaN
    assert (X["Mo (ppm)"] > 0).all()                            # négatif -> |x|/2
    assert (X["PF (%)"] < 0).any()                              # PF négative conservée


def test_drop_cols(synthetic_xlsx):
    X, _ = load_dataset(synthetic_xlsx, drop_cols=["Nb (g/t)", "W (g/t)"])
    assert "Nb (g/t)" not in X.columns and "W (g/t)" not in X.columns
    assert len(X.columns) == len(FEATURE_COLUMNS) - 2


def test_missing_feature_column_raises(tmp_path):
    df = make_synthetic(60).drop(columns=["Zn (g/t)"])
    path = tmp_path / "incomplet.xlsx"
    df.to_excel(path, index=False)
    with pytest.raises(ValueError, match="Zn"):
        load_dataset(path)
    X, _ = load_dataset(path, drop_cols=["Zn (g/t)"])
    assert "Zn (g/t)" not in X.columns


def test_csv_with_semicolon_and_decimal_comma(synthetic_csv):
    X, y = load_dataset(synthetic_csv)
    assert list(X.columns) == FEATURE_COLUMNS
    assert X["SiO2 (%)"].between(10, 100).all()


def test_load_encoded_keeps_extra_columns(synthetic_xlsx):
    df = load_encoded(synthetic_xlsx, keep_cols=["Echantillon"])
    assert "Echantillon" in df.columns
    assert df["Echantillon"].astype(str).str.startswith("ECH-").all()
    assert pd.api.types.is_float_dtype(df["Ag (g/t)"])
