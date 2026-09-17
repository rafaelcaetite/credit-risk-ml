"""Testes das entidades e regras de dominio."""

import pytest

from src.domain.entities import (
    APPROVAL_THRESHOLD,
    BorrowerProfile,
    CreditDecision,
    RiskBand,
    approve,
    risk_band_for,
)
from src.domain.exceptions import (
    CreditRiskException,
    DataLoadingException,
    DataValidationError,
    ModelNotFittedException,
)


def test_approval_threshold_e_o_corte_canonico() -> None:
    assert APPROVAL_THRESHOLD == 0.08


@pytest.mark.parametrize(
    "pd_value, banda",
    [
        (0.0, RiskBand.LOW),
        (0.029999, RiskBand.LOW),
        (0.03, RiskBand.MODERATE),
        (0.079999, RiskBand.MODERATE),
        (0.08, RiskBand.HIGH),
        (0.199999, RiskBand.HIGH),
        (0.20, RiskBand.CRITICAL),
        (1.0, RiskBand.CRITICAL),
    ],
)
def test_risk_band_for_fronteiras(pd_value: float, banda: RiskBand) -> None:
    assert risk_band_for(pd_value) is banda


@pytest.mark.parametrize("pd_value", [0.0, 0.03, 0.0799, 0.08, 0.20, 1.0])
def test_coerencia_entre_banda_e_approve(pd_value: float) -> None:
    aprovadas = {RiskBand.LOW, RiskBand.MODERATE}
    assert approve(pd_value) is (risk_band_for(pd_value) in aprovadas)


def test_risk_band_enum_sem_sufixo() -> None:
    assert [b.name for b in RiskBand] == ["LOW", "MODERATE", "HIGH", "CRITICAL"]


def test_borrower_profile_guarda_renda_como_float() -> None:
    perfil = BorrowerProfile(
        borrower_id="B-1",
        age=35,
        monthly_income=5400.0,
        number_of_dependents=2,
        open_credit_lines=6,
        revolving_utilization=0.42,
        debt_ratio=0.31,
        delinquency_30_59_days=1,
        delinquency_60_89_days=0,
        delinquency_history_90_plus=0,
    )
    assert isinstance(perfil.monthly_income, float)
    assert perfil.borrower_id == "B-1"


def test_credit_decision_composta_a_partir_do_pd() -> None:
    pd_value = 0.12
    decisao = CreditDecision(
        borrower_id="B-2",
        probability_of_default=pd_value,
        risk_band=risk_band_for(pd_value),
        approved=approve(pd_value),
    )
    assert decisao.risk_band is RiskBand.HIGH
    assert decisao.approved is False


def test_hierarquia_de_excecoes() -> None:
    for exc in (DataLoadingException, DataValidationError, ModelNotFittedException):
        assert issubclass(exc, CreditRiskException)


def test_credit_decision_adverse_factors_default_e_custom() -> None:
    decisao_default = CreditDecision(
        borrower_id="B-3",
        probability_of_default=0.02,
        risk_band=RiskBand.LOW,
        approved=True,
    )
    assert decisao_default.adverse_factors == ()

    decisao_reprovada = CreditDecision(
        borrower_id="B-4",
        probability_of_default=0.25,
        risk_band=RiskBand.CRITICAL,
        approved=False,
        adverse_factors=("TotalDelinquencies", "RevolvingUtilizationOfUnsecuredLines"),
    )
    assert decisao_reprovada.adverse_factors == (
        "TotalDelinquencies",
        "RevolvingUtilizationOfUnsecuredLines",
    )
