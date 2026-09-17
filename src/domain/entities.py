"""Entidades e regras de negocio puras do dominio de risco de credito."""

from dataclasses import dataclass
from enum import Enum

# Corte unico de aprovacao (PD >= 8% reprova). Nenhum outro modulo redefine isto.
APPROVAL_THRESHOLD = 0.08


class RiskBand(Enum):
    """Agrupamento categorico do PD por cortes absolutos."""

    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True)
class BorrowerProfile:
    """Variaveis brutas de um tomador de credito."""

    borrower_id: str
    age: int
    monthly_income: float
    number_of_dependents: int
    open_credit_lines: int
    revolving_utilization: float
    debt_ratio: float
    delinquency_30_59_days: int
    delinquency_60_89_days: int
    delinquency_history_90_plus: int


@dataclass(frozen=True)
class CreditDecision:
    """Resultado de uma avaliacao de credito."""

    borrower_id: str
    probability_of_default: float
    risk_band: RiskBand
    approved: bool
    adverse_factors: tuple[str, ...] = ()


def risk_band_for(pd: float) -> RiskBand:
    """Deriva a RiskBand do PD por cortes absolutos."""
    if pd < 0.03:
        return RiskBand.LOW
    if pd < APPROVAL_THRESHOLD:
        return RiskBand.MODERATE
    if pd < 0.20:
        return RiskBand.HIGH
    return RiskBand.CRITICAL


def approve(pd: float) -> bool:
    """Aprova LOW e MODERATE, isto e, PD abaixo do corte unico."""
    return pd < APPROVAL_THRESHOLD
