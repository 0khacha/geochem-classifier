"""Générer un faux fichier ICP (mêmes 36 colonnes) pour les tests.

Valeurs lognormales réalistes, Ag/Pb/Zn/S (et traceurs associés) enrichis
dans MINERAI, intermédiaires dans POTENTIEL. Le fichier contient aussi des
valeurs censurées (``"<0,5"``, ``">10000"``), des cellules vides, des
variantes de libellés, des doublons exacts et une colonne d'identifiant texte.

Usage :
    python -m tests.make_synthetic --out dataset/synthetic/BDD_ICP_synthetic.xlsx
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import FEATURE_COLUMNS, RANDOM_STATE, ROOT_DIR

DEFAULT_OUT = ROOT_DIR / "dataset" / "synthetic" / "BDD_ICP_synthetic.xlsx"

# Médianes "fond géochimique" (classe STERILE) et dispersion log
_BASE = {
    "SiO2 (%)": (58, 0.15), "Al2O3 (%)": (15, 0.2), "Fe2O3 (%)": (6, 0.35),
    "CaO (%)": (2.5, 0.8), "MgO (%)": (3, 0.5), "K2O (%)": (3, 0.4),
    "MnO (%)": (0.12, 0.5), "TiO2 (%)": (0.75, 0.3), "P2O5 (%)": (0.2, 0.4),
    "Na2O (%)": (1.8, 0.6), "Ag (g/t)": (0.8, 1.0), "As (ppm)": (40, 1.2),
    "B (g/t)": (60, 0.6), "Ba (g/t)": (700, 0.5), "Be (g/t)": (1.5, 0.6),
    "Bi (g/t)": (2, 1.0), "Cd (g/t)": (0.8, 1.0), "Co (ppm)": (20, 0.5),
    "Cr (g/t)": (90, 0.5), "Cu (g/t)": (40, 0.9), "Ge (g/t)": (8, 0.4),
    "Hg (ppm)": (2, 1.0), "Li (g/t)": (45, 0.5), "Mo (ppm)": (6, 0.7),
    "Nb (g/t)": (12, 0.4), "Ni (g/t)": (55, 0.5), "Pb (g/t)": (80, 1.0),
    "S (%)": (0.25, 1.0), "Sb (ppm)": (8, 1.0), "Se (g/t)": (20, 0.6),
    "Sn (g/t)": (10, 0.5), "Sr (g/t)": (150, 0.5), "W (g/t)": (12, 0.5),
    "Y (g/t)": (22, 0.4), "Zn (g/t)": (150, 0.9), "PF (%)": (5, 0.4),
}

# Facteurs d'enrichissement (multiplicatifs sur la médiane)
_ENRICH = {
    "MINERAI": {"Ag (g/t)": 40, "Pb (g/t)": 30, "Zn (g/t)": 15, "S (%)": 8,
                "Cu (g/t)": 6, "As (ppm)": 6, "Sb (ppm)": 10, "Cd (g/t)": 8,
                "Hg (ppm)": 4, "Bi (g/t)": 3},
    "POTENTIEL": {"Ag (g/t)": 5, "Pb (g/t)": 5, "Zn (g/t)": 3, "S (%)": 2.5,
                  "Cu (g/t)": 2, "As (ppm)": 2.5, "Sb (ppm)": 3, "Cd (g/t)": 2},
}

_LABEL_VARIANTS = {
    "STERILE": ["Sterile", "Stérile", "STERILE", "sterile "],
    "POTENTIEL": ["Potentiel", "POTENTIEL", "potentiel"],
    "MINERAI": ["Minerai", "MINERAI", "minerai "],
}


def make_synthetic(n_samples: int = 600, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Construire le DataFrame brut (avec ses imperfections volontaires)."""
    rng = np.random.default_rng(seed)
    classes = rng.choice(["STERILE", "POTENTIEL", "MINERAI"], size=n_samples, p=[0.7, 0.15, 0.15])

    data = {}
    for col in FEATURE_COLUMNS:
        median, sigma = _BASE[col]
        factor = np.array([_ENRICH.get(c, {}).get(col, 1.0) for c in classes])
        data[col] = median * factor * rng.lognormal(0.0, sigma, n_samples)
    df = pd.DataFrame(data).round(3)

    # Oxydes : silice diluée dans le minerai (sulfures)
    df.loc[classes == "MINERAI", "SiO2 (%)"] *= 0.85
    # Quelques pertes au feu négatives (gain de masse à la calcination)
    neg_pf = rng.choice(n_samples, size=max(3, n_samples // 100), replace=False)
    df.loc[neg_pf, "PF (%)"] = -rng.uniform(0.2, 1.5, size=len(neg_pf)).round(2)

    raw = df.astype(object)

    # Valeurs censurées sous la limite de détection
    for col, limit in [("Ag (g/t)", "0,5"), ("Bi (g/t)", "0,1"), ("W (g/t)", "20"),
                       ("Se (g/t)", "40"), ("Be (g/t)", "0,2")]:
        mask = df[col] < float(limit.replace(",", "."))
        raw.loc[mask, col] = f"<{limit}"
    # Valeurs au-dessus de la limite haute
    raw.loc[df["Pb (g/t)"] > 10000, "Pb (g/t)"] = ">10000"
    raw.loc[df["Zn (g/t)"] > 10000, "Zn (g/t)"] = ">10000"

    # Virgule décimale sur une partie des oxydes
    for col in ["SiO2 (%)", "Fe2O3 (%)"]:
        idx = rng.choice(n_samples, size=n_samples // 5, replace=False)
        raw.loc[idx, col] = [str(v).replace(".", ",") for v in df.loc[idx, col]]

    # Cellules vides, "nd", "-" et une valeur négative (convention "< |x|")
    for col in ["Nb (g/t)", "S (%)", "Ge (g/t)", "Hg (ppm)"]:
        idx = rng.choice(n_samples, size=n_samples // 10, replace=False)
        raw.loc[idx, col] = np.nan
    raw.loc[rng.choice(n_samples, 5, replace=False), "K2O (%)"] = "nd"
    raw.loc[rng.choice(n_samples, 5, replace=False), "Na2O (%)"] = "-"
    raw.loc[rng.choice(n_samples, 5, replace=False), "Mo (ppm)"] = -2.0

    labels = [rng.choice(_LABEL_VARIANTS[c]) for c in classes]

    out = pd.DataFrame({"Echantillon": [f"ECH-{i:05d}" for i in range(n_samples)]})
    out["Type"] = labels
    out = pd.concat([out, raw], axis=1)

    # Libellés inconnus (doivent être retirés) et doublons exacts
    out.loc[rng.choice(n_samples, 3, replace=False), "Type"] = "inconnu"
    dups = out.sample(8, random_state=seed)
    out = pd.concat([out, dups], ignore_index=True)
    return out


def write_synthetic(path=DEFAULT_OUT, n_samples: int = 600, seed: int = RANDOM_STATE) -> Path:
    """Écrire le fichier synthétique (Excel ou CSV selon l'extension)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = make_synthetic(n_samples, seed)
    if path.suffix.lower() == ".csv":
        df.to_csv(path, index=False, sep=";")
    else:
        df.to_excel(path, index=False)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Générer un fichier ICP synthétique.")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Fichier de sortie (.xlsx ou .csv)")
    parser.add_argument("--n", type=int, default=600, help="Nombre d'échantillons")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Graine aléatoire")
    args = parser.parse_args(argv)
    path = write_synthetic(args.out, args.n, args.seed)
    print(f"Fichier synthétique écrit : {path}")


if __name__ == "__main__":
    main()
