"""Testes do adapter de metricas financeiras."""

import numpy as np
import pytest

from src.adapters.evaluation.financial_metrics_evaluator import (
    FinancialMetricsEvaluator,
)
from src.domain.entities import APPROVAL_THRESHOLD


@pytest.fixture
def evaluator() -> FinancialMetricsEvaluator:
    return FinancialMetricsEvaluator()


def test_ranking_perfeito_produz_auc_gini_e_ks_maximos(evaluator: FinancialMetricsEvaluator) -> None:
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.01, 0.02, 0.30, 0.40])

    m = evaluator.evaluate(y_true, y_proba)

    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["gini"] == pytest.approx(1.0)
    assert m["ks"] == pytest.approx(1.0)


def test_metricas_de_vetor_conhecido_conferem_com_calculo_manual(
    evaluator: FinancialMetricsEvaluator,
) -> None:
    y_true = np.array([0, 1, 0, 1])
    y_proba = np.array([0.10, 0.20, 0.30, 0.40])

    m = evaluator.evaluate(y_true, y_proba)

    # 3 dos 4 pares (bom, mau) sao ordenados corretamente.
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["gini"] == pytest.approx(0.5)
    assert m["ks"] == pytest.approx(0.5)
    # Todos os PDs estao acima de 0.08: tudo e' reprovado.
    assert (m["true_positives"], m["false_positives"]) == (2.0, 2.0)
    assert (m["false_negatives"], m["true_negatives"]) == (0.0, 0.0)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["brier_score"] == pytest.approx((0.01 + 0.64 + 0.09 + 0.36) / 4)


def test_matriz_de_confusao_usa_threshold_do_dominio_e_nao_um_otimo(
    evaluator: FinancialMetricsEvaluator,
) -> None:
    # Ranking perfeito, mas todos os PDs abaixo de 0.08: a politica aprova todo mundo.
    y_true = np.array([0, 0, 1, 1])
    y_proba = np.array([0.01, 0.02, 0.03, 0.04])

    m = evaluator.evaluate(y_true, y_proba)

    assert m["threshold"] == APPROVAL_THRESHOLD
    assert m["roc_auc"] == pytest.approx(1.0)
    # Um threshold "otimo" (ex.: 0.025) daria F1 = 1.0; o threshold fixo da' 0.0.
    assert m["true_positives"] == 0.0
    assert m["false_negatives"] == 2.0
    assert m["true_negatives"] == 2.0
    assert m["f1"] == pytest.approx(0.0)
    assert m["recall"] == pytest.approx(0.0)


def test_calibracao_de_preditor_perfeitamente_calibrado_fica_na_diagonal(
    evaluator: FinancialMetricsEvaluator,
) -> None:
    rng = np.random.default_rng(42)
    y_proba = rng.uniform(0.0, 1.0, size=40_000)
    y_true = rng.binomial(1, y_proba)

    points = evaluator.calibration(y_true, y_proba)

    assert len(points) == 10
    for point in points:
        assert point.observed_rate == pytest.approx(point.mean_predicted, abs=0.02)


def test_calibracao_usa_bins_por_quantil_com_base_rate_baixa(
    evaluator: FinancialMetricsEvaluator,
) -> None:
    # Massa concentrada em PDs baixos: bins de largura igual colapsariam em poucos pontos.
    rng = np.random.default_rng(7)
    y_proba = rng.beta(1.5, 20.0, size=20_000)
    y_true = rng.binomial(1, y_proba)

    points = evaluator.calibration(y_true, y_proba)

    assert len(points) == 10
    means = [p.mean_predicted for p in points]
    assert means == sorted(means)


def test_relatorio_markdown_traz_gate_matriz_e_calibracao(
    evaluator: FinancialMetricsEvaluator,
) -> None:
    rng = np.random.default_rng(1)
    y_proba = rng.uniform(0.0, 1.0, size=500)
    y_true = rng.binomial(1, y_proba)

    report = evaluator.to_markdown(y_true, y_proba)

    assert "| ROC-AUC |" in report and "| gate |" in report
    assert "## Matriz de Confusao" in report
    assert "10 bins por quantil" in report
    assert report.count("\n| 1 |") == 1
