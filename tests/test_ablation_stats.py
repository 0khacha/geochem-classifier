"""Tests rapides des outils statistiques de l'expérience d'ablation de Ag."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from experiments.ag_ablation.run_ablation import AG, ag_cluster, corrected_ci, corrected_ttest


def test_corrected_ttest_is_more_conservative_than_naive():
    rng = np.random.default_rng(0)
    diff = rng.normal(0.01, 0.02, size=50)
    mean, (lo, hi), p_corr, _ = corrected_ttest(diff, n_train=1800, n_test=450)
    p_naive = stats.ttest_1samp(diff, 0).pvalue
    assert mean == pytest.approx(diff.mean())
    assert lo < mean < hi
    assert p_corr > p_naive  # la correction de Nadeau & Bengio élargit l'intervalle


def test_corrected_ttest_matches_formula():
    diff = np.array([0.02, 0.01, 0.03, 0.00, 0.02, 0.01, 0.02, 0.04, 0.01, 0.02])
    n, ratio = len(diff), 0.25
    se = np.sqrt((1 / n + ratio) * diff.var(ddof=1))
    t_expected = diff.mean() / se
    _, _, p, t = corrected_ttest(diff, n_train=800, n_test=200)
    assert t == pytest.approx(t_expected)
    assert p == pytest.approx(2 * stats.t.sf(abs(t_expected), n - 1))


def test_corrected_ttest_zero_difference():
    mean, _, p, _ = corrected_ttest(np.zeros(20), 100, 25)
    assert mean == 0 and p == 1.0


def test_corrected_ci_contains_mean():
    v = np.linspace(0.8, 0.9, 50)
    lo, hi = corrected_ci(v, 1800, 450)
    assert lo < v.mean() < hi


def _corr(pairs, cols):
    m = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for (a, b), r in pairs.items():
        m.loc[a, b] = m.loc[b, a] = r
    return m


def test_ag_cluster_uses_threshold_when_possible():
    cols = [AG, "Pb (g/t)", "Zn (g/t)", "SiO2 (%)"]
    corr = _corr({(AG, "Pb (g/t)"): 0.8, (AG, "Zn (g/t)"): 0.7, ("Pb (g/t)", "Zn (g/t)"): 0.75,
                  (AG, "SiO2 (%)"): 0.05}, cols)
    _, members, cut, _ = ag_cluster(corr, threshold=0.5)
    assert set(members) == {AG, "Pb (g/t)", "Zn (g/t)"}
    assert cut == 0.5


def test_ag_cluster_falls_back_when_ag_is_alone():
    cols = [AG, "Pb (g/t)", "Zn (g/t)", "SiO2 (%)"]
    corr = _corr({(AG, "Pb (g/t)"): 0.40, (AG, "Zn (g/t)"): 0.35, ("Pb (g/t)", "Zn (g/t)"): 0.9,
                  (AG, "SiO2 (%)"): 0.05}, cols)
    _, members, cut, rule = ag_cluster(corr, threshold=0.5)
    assert AG in members and len(members) > 1
    assert "SiO2 (%)" not in members
    assert cut > 0.5 and "repli" in rule
