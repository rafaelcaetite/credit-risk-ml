"""Latencia e validacao de schema do ScoringService."""

from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pytest

from src.adapters.models.xgboost_credit_model import XGBoostCreditModel
from src.domain.entities import CreditDecision, RiskBand
from src.domain.exceptions import DataValidationError
from src.services.scoring_service import ScoringService
from tests.test_e2e_training import build_service

CALLS = 1000
P95_LIMIT_MS = 10.0

BORROWER: dict[str, Any] = {
    "borrower_id": "tomador-1",
    "RevolvingUtilizationOfUnsecuredLines": 0.3,
    "age": 35,
    "NumberOfTime30-59DaysPastDueNotWorse": 0,
    "DebtRatio": 0.25,
    "MonthlyIncome": 6000.0,
    "NumberOfOpenCreditLinesAndLoans": 8,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 0,
}


@pytest.fixture(scope="module")
def service(tmp_path_factory: pytest.TempPathFactory) -> ScoringService:
    """Treina, grava e carrega os artefatos uma unica vez."""
    output_dir = tmp_path_factory.mktemp("models")
    build_service().train(source_path=None, output_dir=output_dir)
    model = XGBoostCreditModel()
    model.load(str(output_dir / "model.joblib"))
    return ScoringService(model, joblib.load(output_dir / "pipeline.joblib"))


@pytest.mark.latency
def test_p95_de_mil_chamadas_abaixo_de_10ms(service: ScoringService) -> None:
    service.score_borrower(BORROWER)  # descarta o custo de aquecimento

    durations_ms = np.empty(CALLS)
    for index in range(CALLS):
        start = time.perf_counter()
        service.score_borrower(BORROWER)
        durations_ms[index] = (time.perf_counter() - start) * 1000.0

    p50, p95 = np.percentile(durations_ms, [50, 95])
    print(f"p50 = {p50:.2f}ms, p95 = {p95:.2f}ms")
    assert p95 < P95_LIMIT_MS, f"p95 = {p95:.2f}ms"


def test_devolve_credit_decision_coerente(service: ScoringService) -> None:
    decision = service.score_borrower(BORROWER)
    assert isinstance(decision, CreditDecision)
    assert decision.borrower_id == "tomador-1"
    assert 0.0 <= decision.probability_of_default <= 1.0
    assert isinstance(decision.risk_band, RiskBand)
    assert decision.approved == (decision.probability_of_default < 0.08)


def test_campo_faltante_levanta_data_validation_error(service: ScoringService) -> None:
    incomplete = {k: v for k, v in BORROWER.items() if k != "MonthlyIncome"}
    with pytest.raises(DataValidationError):
        service.score_borrower(incomplete)


@pytest.mark.parametrize("value", [-1, float("inf")])
def test_valor_fora_do_intervalo_levanta_erro(service: ScoringService, value: float) -> None:
    with pytest.raises(DataValidationError):
        service.score_borrower({**BORROWER, "MonthlyIncome": value})


def test_renda_nao_informada_usa_a_mediana(service: ScoringService) -> None:
    decision = service.score_borrower({**BORROWER, "MonthlyIncome": float("nan")})
    assert 0.0 <= decision.probability_of_default <= 1.0


def test_tipo_invalido_levanta_data_validation_error(service: ScoringService) -> None:
    with pytest.raises(DataValidationError):
        service.score_borrower({**BORROWER, "age": "trinta e cinco"})


def test_score_borrower_com_alto_risco_gera_adverse_factors(service: ScoringService) -> None:
    risky_borrower = {
        **BORROWER,
        "borrower_id": "tomador-risco",
        "RevolvingUtilizationOfUnsecuredLines": 0.95,
        "NumberOfTimes90DaysLate": 4,
        "NumberOfTime30-59DaysPastDueNotWorse": 2,
        "DebtRatio": 1.5,
    }
    decision = service.score_borrower(risky_borrower)
    assert not decision.approved or decision.risk_band != RiskBand.LOW
    assert len(decision.adverse_factors) > 0
    assert any(
        f in decision.adverse_factors
        for f in ("TotalDelinquencies", "RevolvingUtilizationOfUnsecuredLines", "DebtRatio")
    )
