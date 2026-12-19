import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from src.train import train  # noqa: E402
from tests.make_synthetic import make_synthetic, write_synthetic  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_xlsx(tmp_path_factory):
    return write_synthetic(tmp_path_factory.mktemp("data") / "synthetic.xlsx", n_samples=400)


@pytest.fixture(scope="session")
def synthetic_csv(tmp_path_factory):
    return write_synthetic(tmp_path_factory.mktemp("data") / "synthetic.csv", n_samples=200)


@pytest.fixture(scope="session")
def grouped_xlsx(tmp_path_factory):
    """Fichier synthétique avec une colonne de sondage (8 échantillons par sondage)."""
    df = make_synthetic(400)
    rng = np.random.default_rng(0)
    # Les échantillons d'un même sondage partagent la même classe dominante
    df = df.sort_values("Type", key=lambda s: s.str.strip().str.upper().str[0]).reset_index(drop=True)
    df.insert(1, "Sondage", [f"S{i // 8:03d}" for i in range(len(df))])
    df = df.sample(frac=1, random_state=rng.integers(1_000)).reset_index(drop=True)
    path = tmp_path_factory.mktemp("data") / "grouped.xlsx"
    df.to_excel(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained(tmp_path_factory, synthetic_xlsx):
    """Modèle rapide entraîné une seule fois pour toute la session de tests."""
    out_dir = tmp_path_factory.mktemp("run")
    bundle = train(
        data=synthetic_xlsx, model="logreg",
        out=out_dir / "models" / "geochem_pipeline.joblib",
        results_dir=out_dir / "results",
    )
    return bundle, out_dir
