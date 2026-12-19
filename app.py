"""Interface web simple pour le classifieur géochimique.

Lancement :
    pip install -r requirements-app.txt
    streamlit run app.py
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import CLASSES, DEFAULT_MODEL_PATH, FEATURE_COLUMNS
from src.infer import load_model, predict_dataframe, predict_sample
from src.preprocess import read_table

logging.basicConfig(level=logging.WARNING)

st.set_page_config(page_title="Classifieur géochimique", layout="wide")
st.title("Classifieur géochimique ICP")
st.caption(
    "Prédit la catégorie d'un échantillon : STERILE (loin de toute zone "
    "minéralisée), POTENTIEL (zone stérile pouvant être minéralisée "
    "latéralement ou en profondeur) ou MINERAI (zone minéralisée)."
)

model_path = st.sidebar.text_input("Chemin du modèle", str(DEFAULT_MODEL_PATH))
try:
    bundle = load_model(model_path)
except (FileNotFoundError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

st.sidebar.markdown(
    f"**Modèle** : `{bundle.get('model_name', '?')}`  \n"
    f"**Entraîné le** : {bundle.get('trained_at', '?')}  \n"
    f"**scikit-learn** : {bundle.get('sklearn_version', '?')}"
)
metrics = bundle.get("metrics") or {}
if metrics:
    st.sidebar.markdown("**Scores sur le jeu de test**")
    st.sidebar.write({
        "macro-F1": round(metrics.get("f1_macro", float("nan")), 3),
        "balanced accuracy": round(metrics.get("balanced_accuracy", float("nan")), 3),
        "rappel POTENTIEL": round(
            metrics.get("per_class", {}).get("POTENTIEL", {}).get("recall", float("nan")), 3
        ),
    })

columns = bundle["columns"]
tab_file, tab_form = st.tabs(["Fichier (Excel / CSV)", "Saisie d'un échantillon"])

# --- Prédiction sur fichier ---
with tab_file:
    uploaded = st.file_uploader("Fichier d'analyses ICP", type=["xlsx", "xls", "csv"])
    if uploaded is not None:
        try:
            raw = read_table(uploaded, name=uploaded.name)
        except (ValueError, OSError) as exc:
            st.error(f"Lecture impossible : {exc}")
            st.stop()
        result, missing, unexpected = predict_dataframe(raw, bundle)
        if missing:
            st.warning(f"Colonnes absentes, imputées par la médiane d'entraînement : {missing}")
        if unexpected:
            st.info(f"Colonnes non utilisées pour la prédiction : {unexpected}")

        counts = result["prediction"].value_counts().reindex(CLASSES, fill_value=0)
        cols = st.columns(len(counts))
        for col, (cls, n) in zip(cols, counts.items()):
            col.metric(cls, int(n))

        proba_cols = [c for c in result.columns if c.startswith("proba_")]
        id_cols = [c for c in result.columns if c not in FEATURE_COLUMNS + ["prediction"] + proba_cols]
        st.dataframe(
            result[id_cols + ["prediction"] + proba_cols],
            column_config={c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.2f")
                           for c in proba_cols},
            width="stretch",
        )
        st.download_button(
            "Télécharger les prédictions (CSV)",
            result.to_csv(index=False).encode("utf-8"),
            file_name=f"{Path(uploaded.name).stem}_predictions.csv",
            mime="text/csv",
        )

# --- Saisie d'un échantillon ---
with tab_form:
    st.write(
        "Saisir les valeurs brutes. Formats acceptés : `12,5`, `<0,5` "
        "(sous la limite de détection), `>10000`. Une case vide est imputée."
    )
    with st.form("sample"):
        grid = st.columns(4)
        values = {}
        for i, col in enumerate(columns):
            values[col] = grid[i % 4].text_input(col, value="")
        submitted = st.form_submit_button("Prédire")

    if submitted:
        sample = {k: v for k, v in values.items() if v.strip()}
        if not sample:
            st.warning("Saisir au moins une valeur.")
        else:
            res = predict_sample(sample, bundle=bundle)
            st.subheader(f"Prédiction : {res['prediction']}")
            proba = pd.Series(res["probabilities"], name="probabilité")
            st.bar_chart(proba)
            if res["missing_columns"]:
                st.caption(f"{len(res['missing_columns'])} colonne(s) vide(s) imputée(s) par la médiane.")
