"""Seuils de bascule vers MINERAI : dépendance partielle et courbes ICE.

Pour chaque élément clé (Ag, Pb, Zn, Cu, As, Sb, S...), la valeur BRUTE de
l'élément est balayée sur une plage réaliste (P1-P99 des données, échelle
log) pendant que les autres variables de chaque échantillon restent
inchangées. On trace la probabilité de MINERAI :
- courbes fines : un échantillon (ICE)
- courbe épaisse : moyenne (dépendance partielle)

Le pipeline sauvegardé est utilisé tel quel (imputation, log, normalisation
inclus), donc les valeurs de l'axe x sont directement les teneurs en g/t,
ppm ou %. Les colonnes sont retrouvées par leur nom, jamais par un indice.

Usage :
    python -m src.analyze_thresholds --data dataset/raw/BDD_ICP.xlsx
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
from sklearn.inspection import partial_dependence  # noqa: E402

from src.config import (  # noqa: E402
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    FEATURE_COLUMNS,
    KEY_ELEMENTS,
    POSITIVE_CLASS,
    RANDOM_STATE,
    RESULTS_DIR,
)
from src.infer import load_model  # noqa: E402
from src.preprocess import load_dataset, match_columns  # noqa: E402

logger = logging.getLogger(__name__)


def value_grid(series: pd.Series, n_points: int = 40, low_q=0.01, high_q=0.99) -> np.ndarray:
    """Grille log entre P1 et P99 des valeurs observées (strictement positives)."""
    values = series.dropna()
    values = values[values > 0]
    if values.empty:
        raise ValueError(f"Aucune valeur positive pour {series.name}")
    low, high = values.quantile(low_q), values.quantile(high_q)
    if high <= low:
        high = low * 10
    return np.geomspace(low, high, n_points)


def element_dependence(pipeline, X: pd.DataFrame, column: str, grid: np.ndarray, target: str):
    """Probabilité de ``target`` (moyenne et ICE) le long de ``grid``."""
    result = partial_dependence(
        pipeline, X, [column], kind="both", response_method="predict_proba",
        custom_values={column: grid}, method="brute",
    )
    classes = list(pipeline.classes_)
    if len(classes) == 2:
        # scikit-learn ne renvoie que la classe positive (classes_[1]) en binaire
        avg, ice = result["average"][0], result["individual"][0]
        if target != classes[1]:
            avg, ice = 1 - avg, 1 - ice
    else:
        k = classes.index(target)
        avg, ice = result["average"][k], result["individual"][k]
    return result["grid_values"][0], avg, ice


def first_crossing(grid: np.ndarray, curve: np.ndarray, level: float = 0.5):
    """Première valeur de la grille où la courbe atteint ``level`` (ou None)."""
    above = np.nonzero(curve >= level)[0]
    return float(grid[above[0]]) if above.size else None


def analyze(
    data=DEFAULT_DATA_PATH,
    model_path=DEFAULT_MODEL_PATH,
    elements=None,
    outdir=RESULTS_DIR / "thresholds",
    n_ice=60,
    n_points=40,
    target=POSITIVE_CLASS,
    random_state=RANDOM_STATE,
) -> pd.DataFrame:
    """Calculer et tracer les courbes pour chaque élément ; retourne le résumé."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    bundle = load_model(model_path)
    pipeline, columns = bundle["pipeline"], bundle["columns"]
    if target not in list(pipeline.classes_):
        raise ValueError(f"Classe {target!r} absente du modèle {list(pipeline.classes_)}")

    X, _ = load_dataset(data, drop_cols=[c for c in FEATURE_COLUMNS if c not in columns])
    X = X[columns]

    # Retrouver les colonnes par leur nom (tolérant : "Ag" -> "Ag (g/t)")
    requested = elements or KEY_ELEMENTS
    resolved = []
    for name in requested:
        found = match_columns(pd.DataFrame(columns=columns), [name]).get(name)
        if found is None:
            found = next((c for c in columns if c.split(" ")[0].lower() == name.lower()), None)
        if found is None:
            logger.warning("Élément %r introuvable parmi les variables du modèle : ignoré", name)
            continue
        resolved.append(found)
    if not resolved:
        raise ValueError("Aucun élément à analyser")

    rng = np.random.default_rng(random_state)
    ice_rows = rng.choice(len(X), size=min(n_ice, len(X)), replace=False)

    summary, curves = [], []
    n = len(resolved)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.8 * nrows), squeeze=False)

    for ax, col in zip(axes.flat, resolved):
        grid = value_grid(X[col], n_points)
        grid_values, avg, ice = element_dependence(pipeline, X, col, grid, target)
        threshold = first_crossing(grid_values, avg)

        for i in ice_rows:
            ax.plot(grid_values, ice[i], color="#4C72B0", alpha=0.12, lw=0.8)
        ax.plot(grid_values, avg, color="#C44E52", lw=2.5, label="moyenne (PD)")
        ax.axhline(0.5, color="grey", ls="--", lw=0.8)
        if threshold is not None:
            ax.axvline(threshold, color="#C44E52", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_ylim(0, 1)
        ax.set_xlabel(f"{col} (valeur brute)")
        ax.set_ylabel(f"P({target})")
        ax.set_title(col)
        ax.legend(loc="upper left", fontsize=8)

        observed = X[col].dropna()
        summary.append({
            "element": col,
            "p01": float(grid[0]),
            "p99": float(grid[-1]),
            "median_observee": float(observed.median()),
            f"P({target})_a_p01": float(avg[0]),
            f"P({target})_a_p99": float(avg[-1]),
            "amplitude": float(avg.max() - avg.min()),
            "seuil_P_moyenne_0.5": threshold,
        })
        curves.append(pd.DataFrame({"element": col, "valeur": grid_values, f"P({target})": avg}))

    for ax in list(axes.flat)[n:]:
        ax.set_visible(False)
    fig.suptitle(f"Dépendance partielle / ICE : P({target}) selon la teneur brute", y=1.0)
    fig.tight_layout()
    fig.savefig(outdir / "pdp_ice_elements.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary_df = pd.DataFrame(summary).sort_values("amplitude", ascending=False)
    summary_df.to_csv(outdir / "seuils_elements.csv", index=False)
    pd.concat(curves).to_csv(outdir / "courbes_dependance_partielle.csv", index=False)
    return summary_df


def main(argv=None):
    parser = argparse.ArgumentParser(description="Courbes de dépendance partielle / ICE par élément.")
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Fichier Excel/CSV brut")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Pipeline sauvegardé")
    parser.add_argument("--elements", nargs="*", default=None,
                        help="Éléments à analyser (ex. Ag Pb Zn), défaut : éléments clés")
    parser.add_argument("--target", default=POSITIVE_CLASS, help="Classe dont on trace la probabilité")
    parser.add_argument("--outdir", default=str(RESULTS_DIR / "thresholds"), help="Dossier de sortie")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    summary = analyze(args.data, args.model, args.elements, args.outdir, target=args.target)
    pd.set_option("display.width", 160)
    print(f"\nEffet de chaque élément sur P({args.target}) (trié par amplitude) :")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(
        "\nLecture : 'seuil_P_moyenne_0.5' est la teneur brute à partir de laquelle la "
        "probabilité moyenne dépasse 0,5, les autres variables restant inchangées. "
        "Vide si la courbe ne l'atteint pas. Ce n'est pas une teneur de coupure "
        "géologique : c'est le comportement du modèle."
    )
    print(f"\nFigures et tableaux dans : {args.outdir}")


if __name__ == "__main__":
    main()
