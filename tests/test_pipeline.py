import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import CLASSES, EXCLUDED_FEATURES, FEATURE_COLUMNS, MODEL_FEATURES
from src.infer import load_model, predict_file, predict_sample
from src.preprocess import load_encoded
from src.train import split_indices, train
from tests.make_synthetic import make_synthetic


def test_train_saves_bundle_and_metrics(trained):
    bundle, out_dir = trained
    model_path = out_dir / "models" / "geochem_pipeline.joblib"
    assert model_path.exists()
    saved = joblib.load(model_path)
    for key in ("pipeline", "columns", "classes", "sklearn_version", "metrics", "trained_at"):
        assert key in saved
    assert saved["columns"] == MODEL_FEATURES
    assert not set(EXCLUDED_FEATURES) & set(saved["columns"])
    assert sorted(saved["classes"]) == sorted(CLASSES)

    metrics = json.loads((out_dir / "results" / "metrics.json").read_text(encoding="utf-8"))["metrics"]
    for key in ("accuracy", "f1_macro", "balanced_accuracy", "roc_auc_ovr", "per_class", "confusion_matrix"):
        assert key in metrics
    assert "POTENTIEL" in metrics["per_class"]
    assert (out_dir / "results" / "confusion_matrix.png").exists()
    assert (out_dir / "results" / "permutation_importance.csv").exists()
    # Les classes sont bien séparables sur les données synthétiques
    assert metrics["f1_macro"] > 0.6


def test_no_test_row_in_training_set(trained):
    bundle, _ = trained
    split = bundle["split"]
    train_idx, test_idx = split["train_idx"], split["test_idx"]
    X = split["X"]

    # Aucun indice commun
    assert set(train_idx).isdisjoint(test_idx)
    assert len(train_idx) + len(test_idx) == len(X)

    # Aucune ligne de test identique à une ligne d'entraînement
    X_train = X.iloc[train_idx].fillna(-999).round(9)
    X_test = X.iloc[test_idx].fillna(-999).round(9)
    common = X_test.merge(X_train.drop_duplicates(), how="inner", on=list(X.columns))
    assert len(common) == 0


def test_preprocessing_fitted_on_training_rows_only(trained):
    bundle, _ = trained
    split = bundle["split"]
    X_train = split["X"].iloc[split["train_idx"]]
    imputer = bundle["pipeline"].named_steps["imputer"]
    np.testing.assert_allclose(imputer.statistics_, X_train.median().to_numpy())
    assert bundle["n_train"] == len(split["train_idx"])


def test_grouped_split_keeps_groups_apart(grouped_xlsx, tmp_path):
    df = load_encoded(grouped_xlsx, keep_cols=["Sondage"])
    groups = df["Sondage"].to_numpy()
    train_idx, test_idx = split_indices(df["Type"], groups, test_size=0.25)
    assert set(groups[train_idx]).isdisjoint(groups[test_idx])

    bundle = train(data=grouped_xlsx, model="logreg", group_col="Sondage",
                   out=tmp_path / "m.joblib", results_dir=tmp_path / "res")
    s = bundle["split"]
    assert set(groups[s["train_idx"]]).isdisjoint(groups[s["test_idx"]])
    assert bundle["group_col"] == "Sondage"


def test_predict_sample_dict_and_list(trained):
    bundle, out_dir = trained
    model_path = out_dir / "models" / "geochem_pipeline.joblib"

    rich = {"Ag (g/t)": "350", "Pb (g/t)": ">10000", "Zn (g/t)": "9000", "S (%)": "6,5",
            "Sb (ppm)": 500, "Cu (g/t)": 900, "Cd (g/t)": 40}
    res = predict_sample(rich, model_path=model_path)
    assert res["prediction"] in CLASSES
    assert set(res["probabilities"]) == set(CLASSES)
    assert sum(res["probabilities"].values()) == pytest.approx(1.0)
    assert "SiO2 (%)" in res["missing_columns"]

    poor = ["<0,5"] * len(FEATURE_COLUMNS)
    res_poor = predict_sample(poor, model_path=model_path)
    assert res_poor["probabilities"]["MINERAI"] < res["probabilities"]["MINERAI"]

    with pytest.raises(ValueError):
        predict_sample([1.0, 2.0], model_path=model_path)


def test_probabilities_follow_model_classes(trained):
    bundle, out_dir = trained
    loaded = load_model(out_dir / "models" / "geochem_pipeline.joblib")
    X = bundle["split"]["X"].iloc[:5]
    proba = loaded["pipeline"].predict_proba(X)
    res = predict_sample(X.iloc[0].to_dict(), bundle=loaded)
    for j, cls in enumerate(loaded["pipeline"].classes_):
        assert res["probabilities"][cls] == pytest.approx(proba[0, j])


def test_predict_file(trained, synthetic_xlsx, caplog):
    _, out_dir = trained
    caplog.set_level("WARNING")
    result = predict_file(synthetic_xlsx, model_path=out_dir / "models" / "geochem_pipeline.joblib")
    raw = pd.read_excel(synthetic_xlsx)
    assert len(result) == len(raw)
    for col in ("prediction", "proba_STERILE", "proba_POTENTIEL", "proba_MINERAI"):
        assert col in result.columns
    probas = result[["proba_STERILE", "proba_POTENTIEL", "proba_MINERAI"]].sum(axis=1)
    np.testing.assert_allclose(probas, 1.0)
    assert "Echantillon" in result.columns          # colonnes d'origine conservées
    assert "Echantillon" in caplog.text              # signalée comme inattendue


def test_predict_file_missing_column_is_imputed(trained, tmp_path, caplog):
    _, out_dir = trained
    small = make_synthetic(20).drop(columns=["Type", "Ge (g/t)"])
    path = tmp_path / "nouveaux.csv"
    small.to_csv(path, index=False, sep=";")
    caplog.set_level("WARNING")
    result = predict_file(path, model_path=out_dir / "models" / "geochem_pipeline.joblib")
    assert len(result) == len(small)
    assert result["prediction"].isin(CLASSES).all()
    assert "Ge (g/t)" in caplog.text


def test_infer_cli(trained, synthetic_xlsx, tmp_path):
    from src.infer import main

    _, out_dir = trained
    out = tmp_path / "preds.csv"
    main(["--input", str(synthetic_xlsx), "--output", str(out),
          "--model", str(out_dir / "models" / "geochem_pipeline.joblib")])
    preds = pd.read_csv(out)
    assert {"prediction", "proba_MINERAI"} <= set(preds.columns)


def test_excluded_columns_are_accepted_but_unused(trained, tmp_path, caplog):
    """Nb et PF restent acceptés en entrée sans être signalés ni utilisés."""
    _, out_dir = trained
    model_path = out_dir / "models" / "geochem_pipeline.joblib"
    full = make_synthetic(20).drop(columns=["Type"])
    caplog.set_level("INFO", logger="src.infer")
    path = tmp_path / "complet.csv"
    full.to_csv(path, index=False, sep=";")
    a = predict_file(path, model_path=model_path)
    warnings_text = " ".join(r.getMessage() for r in caplog.records if r.levelname == "WARNING")
    assert "Nb (g/t)" not in warnings_text and "PF (%)" not in warnings_text
    infos = " ".join(r.getMessage() for r in caplog.records if r.levelname == "INFO")
    assert "Nb (g/t)" in infos and "PF (%)" in infos
    caplog.clear()
    path2 = tmp_path / "sans_exclues.csv"
    full.drop(columns=EXCLUDED_FEATURES).to_csv(path2, index=False, sep=";")
    b = predict_file(path2, model_path=model_path)
    assert "non utilisées" not in caplog.text
    assert (a["prediction"].to_numpy() == b["prediction"].to_numpy()).all()
