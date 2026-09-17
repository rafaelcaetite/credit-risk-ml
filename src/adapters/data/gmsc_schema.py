"""Schema do dataset GMSC, compartilhado por todos os adapters de carga.

Vive fora dos adapters porque descreve o *dataset*, nao a origem dele. CSV e
Postgres entregam o mesmo contrato; duplicar a validacao em cada um deixaria
os dois divergirem no primeiro ajuste.
"""

import pandas as pd

from src.domain.exceptions import DataValidationError

TARGET_COLUMN = "SeriousDlqin2yrs"

FEATURE_COLUMNS: tuple[str, ...] = (
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
)


def validate_schema(frame: pd.DataFrame) -> None:
    """Exige alvo, colunas esperadas e tipos numericos; falha alto em divergencia."""
    if TARGET_COLUMN not in frame.columns:
        raise DataValidationError(f"Coluna alvo ausente: {TARGET_COLUMN}")

    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise DataValidationError(f"Colunas ausentes ou renomeadas: {missing}")

    non_numeric = [
        column
        for column in (*FEATURE_COLUMNS, TARGET_COLUMN)
        if not pd.api.types.is_numeric_dtype(frame[column])
    ]
    if non_numeric:
        raise DataValidationError(f"Colunas com tipo nao numerico: {non_numeric}")
