"""Adapter de carga do dataset GMSC com fallback sintetico."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.adapters.data.gmsc_schema import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    validate_schema,
)
from src.config import RANDOM_SEED
from src.domain.exceptions import DataLoadingException

__all__ = ["BASE_RATE", "FEATURE_COLUMNS", "TARGET_COLUMN", "KaggleCreditLoader"]

# Coeficientes do sinal declarado do gerador: a inclinacao faz um modelo correto
# alcancar ROC-AUC ~0.85; o intercepto e a raiz de mean(sigmoid(slope * risco + b))
# = 0.07, fixando a probabilidade a priori no valor do GMSC. Um prior deslocado
# ensina o modelo a superestimar risco de forma sistematica e nenhuma calibracao
# posterior desfaz isso, porque a distorcao esta nos rotulos, nao no booster.
_SIGNAL_SLOPE = 1.65
_SIGNAL_INTERCEPT = -3.5973
BASE_RATE = 0.07
"""Taxa de default alvo do gerador sintetico."""


class KaggleCreditLoader:
    """Carrega o CSV do GMSC ou, na ausencia dele, gera dados sinteticos."""

    def __init__(self) -> None:
        self.is_synthetic: bool = False

    def load_data(self, source_path: str | None = None) -> tuple[pd.DataFrame, pd.Series]:
        """Retorna (features, alvo). Usa o gerador sintetico se o CSV nao existir."""
        if source_path is not None and Path(source_path).exists():
            frame = self._read_csv(source_path)
            self.is_synthetic = False
        else:
            frame = self._generate_synthetic_credit_data()
            self.is_synthetic = True
        return frame.loc[:, list(FEATURE_COLUMNS)], frame[TARGET_COLUMN]

    def _read_csv(self, source_path: str) -> pd.DataFrame:
        """Le o CSV real e valida o schema antes de devolver."""
        try:
            frame = pd.read_csv(source_path)
        except Exception as error:  # pragma: no cover - falha de IO/parsing
            raise DataLoadingException(f"Falha ao ler {source_path}: {error}") from error
        validate_schema(frame)
        return frame

    def _generate_synthetic_credit_data(self, n_samples: int = 10_000) -> pd.DataFrame:
        """Gera dados de schema identico ao GMSC com sinal feature->alvo declarado.

        O rotulo sai de um sorteio de Bernoulli, entao a taxa observada oscila em
        torno de BASE_RATE. Com 10 mil linhas o desvio-padrao dessa oscilacao e de
        0.25 ponto percentual, pequeno o bastante para o prior aprendido bater com
        o do GMSC; com 2 mil linhas passava de meio ponto.
        """
        rng = np.random.default_rng(RANDOM_SEED)

        utilization = rng.beta(1.5, 4.0, n_samples)
        age = rng.integers(21, 90, n_samples)
        late_30_59 = rng.poisson(0.25, n_samples)
        debt_ratio = rng.gamma(2.0, 0.2, n_samples)
        monthly_income = rng.lognormal(8.6, 0.6, n_samples).round(2)
        open_lines = rng.poisson(8.0, n_samples)
        late_90 = rng.poisson(0.12, n_samples)
        real_estate = rng.poisson(1.0, n_samples)
        late_60_89 = rng.poisson(0.08, n_samples)
        dependents = rng.poisson(0.8, n_samples)

        risk = (
            1.0 * utilization
            + 0.7 * np.log1p(late_30_59)
            + 1.1 * np.log1p(late_90)
            + 0.8 * np.log1p(late_60_89)
            + 0.5 * debt_ratio
            - 0.4 * np.log(monthly_income)
            - 0.35 * (age / 10.0)
            + 0.15 * dependents
        )
        risk = (risk - risk.mean()) / risk.std()
        probability = 1.0 / (1.0 + np.exp(-(_SIGNAL_SLOPE * risk + _SIGNAL_INTERCEPT)))
        target = rng.binomial(1, probability)

        return pd.DataFrame(
            {
                "RevolvingUtilizationOfUnsecuredLines": utilization,
                "age": age,
                "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
                "DebtRatio": debt_ratio,
                "MonthlyIncome": monthly_income,
                "NumberOfOpenCreditLinesAndLoans": open_lines,
                "NumberOfTimes90DaysLate": late_90,
                "NumberRealEstateLoansOrLines": real_estate,
                "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
                "NumberOfDependents": dependents,
                TARGET_COLUMN: target,
            }
        )
