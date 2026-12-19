"""Les scripts d'analyse tournent sur les données synthétiques sans erreur."""
import pandas as pd

from src import analyze_ag, analyze_thresholds
from src.geochemical_analysis import GeochemicalAnalyzer
from src.silver_analysis import SilverMineralizationAnalyzer


def test_analyze_thresholds(trained, synthetic_xlsx, tmp_path):
    _, out_dir = trained
    summary = analyze_thresholds.analyze(
        synthetic_xlsx, out_dir / "models" / "geochem_pipeline.joblib",
        elements=["Ag", "Pb (g/t)", "Inexistant"], outdir=tmp_path, n_points=12, n_ice=10,
    )
    assert list(summary["element"]) and set(summary["element"]) <= {"Ag (g/t)", "Pb (g/t)"}
    assert len(summary) == 2
    # grille sur les valeurs BRUTES (P1-P99), pas sur des valeurs normalisées
    ag = summary.set_index("element").loc["Ag (g/t)"]
    assert ag["p01"] > 0 and ag["p99"] > 10
    assert (tmp_path / "pdp_ice_elements.png").exists()
    curves = pd.read_csv(tmp_path / "courbes_dependance_partielle.csv")
    assert curves["P(MINERAI)"].between(0, 1).all()


def test_analyze_ag(synthetic_xlsx, tmp_path):
    analyze_ag.main(["--data", str(synthetic_xlsx), "--outdir", str(tmp_path), "--with-lasso"])
    for name in ("SUMMARY.md", "correlations_spearman_Ag.csv", "rf_regression_metrics.txt",
                 "lasso_coefficients_for_Ag.csv", "minimums_by_type.csv"):
        assert (tmp_path / name).exists()


def test_geochemical_analysis(synthetic_xlsx, tmp_path):
    results = GeochemicalAnalyzer(synthetic_xlsx, tmp_path).run_complete_analysis()
    assert results["report"].exists()
    assert 0 <= results["holdout_f1_macro"] <= 1
    assert (tmp_path / "vue_ensemble.png").exists()


def test_silver_analysis(synthetic_xlsx, tmp_path):
    results = SilverMineralizationAnalyzer(synthetic_xlsx, tmp_path).run_complete_silver_analysis()
    assert results["report"].exists()
    assert "Pb (g/t)" in results["associated_elements"]
    assert results["advanced"]["clusters"] is not None
