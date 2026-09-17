"""Adapter de engenharia de atributos financeiros do GMSC.

As transformacoes rodam sobre ndarray, nao sobre DataFrame. Pandas cobra um
custo fixo por chamada que independe do numero de linhas, e o caminho de
inferencia processa uma linha por vez (RF-06): em numpy as mesmas operacoes
custam microssegundos. O DataFrame e montado uma unica vez, no retorno.
"""

from typing import Final

import numpy as np
import pandas as pd

from src.domain.exceptions import DataValidationError, ModelNotFittedException

DELINQUENCY_WEIGHTS: Final[dict[str, int]] = {
    "NumberOfTime30-59DaysPastDueNotWorse": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 2,
    "NumberOfTimes90DaysLate": 3,
}
"""Colunas brutas de atraso e seus pesos na soma ponderada."""

SENTINEL_CODES: Final[tuple[int, ...]] = (96, 98)
"""Codigos de erro do GMSC nas colunas de atraso; nao sao contagens."""

CAPPED_COLUMNS: Final[tuple[str, ...]] = (
    "RevolvingUtilizationOfUnsecuredLines",
    "DebtRatio",
)
"""Variaveis de taxa sujeitas a capping no percentil 99."""

MIN_AGE: Final[int] = 18

REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    *CAPPED_COLUMNS,
    *DELINQUENCY_WEIGHTS,
    "age",
    "MonthlyIncome",
    "NumberOfDependents",
)

DERIVED_COLUMNS: Final[tuple[str, ...]] = ("TotalDelinquencies", "HasDependents")


class CreditFeatureTransformer:
    """Implementa FeaturePipelinePort: imputa, faz capping e deriva features."""

    def __init__(self) -> None:
        self._medians: dict[str, float] = {}
        self._caps: dict[str, float] = {}
        self._input_columns: list[str] = []
        self._feature_names: list[str] = []
        self._positions: dict[str, int] = {}
        self._kept: list[int] = []

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aprende mediana e percentis no train e devolve o train transformado."""
        self._validate(X)
        self._input_columns = list(X.columns)
        self._positions = {name: i for i, name in enumerate(self._input_columns)}
        self._kept = [
            i for name, i in self._positions.items() if name not in DELINQUENCY_WEIGHTS
        ]
        self._feature_names = [self._input_columns[i] for i in self._kept] + list(
            DERIVED_COLUMNS
        )

        matrix = self._as_matrix(X)
        # Mediana do train para toda coluna sem regra propria. Sem isso o
        # nan_to_num final zerava o que sobrasse: um DebtRatio nulo virava
        # divida zero, o valor menos arriscado possivel, invertendo o sinal.
        self._medians = {
            name: float(np.nanmedian(matrix[:, position]))
            for name, position in self._positions.items()
            if name not in DELINQUENCY_WEIGHTS and name != "NumberOfDependents"
        }
        self._caps = {
            name: float(np.nanquantile(matrix[:, self._positions[name]], 0.99))
            for name in CAPPED_COLUMNS
        }
        return self._apply(matrix)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica os parametros aprendidos no train, sem recalcular nada."""
        if not self._medians:
            raise ModelNotFittedException(
                "fit_transform() precisa rodar antes de transform()."
            )
        self._validate(X)
        return self._apply(self._as_matrix(X))

    @property
    def feature_names_(self) -> list[str]:
        """Colunas produzidas, na ordem exata do DataFrame retornado."""
        if not self._feature_names:
            raise ModelNotFittedException(
                "feature_names_ so existe apos fit_transform()."
            )
        return list(self._feature_names)

    def _validate(self, X: pd.DataFrame) -> None:
        """Exige o schema do GMSC e, apos o fit, as mesmas colunas do train."""
        expected = self._input_columns or REQUIRED_COLUMNS
        missing = [column for column in expected if column not in X.columns]
        if missing:
            raise DataValidationError(f"Colunas ausentes no DataFrame: {missing}")

    def _as_matrix(self, X: pd.DataFrame) -> np.ndarray:
        """Extrai as colunas na ordem do train, com infinitos virando NaN."""
        columns = self._input_columns or list(X.columns)
        matrix = X[columns].to_numpy(dtype=np.float64, copy=True)
        matrix[~np.isfinite(matrix)] = np.nan
        return matrix

    def _apply(self, matrix: np.ndarray) -> pd.DataFrame:
        """Executa a sequencia de transformacoes com os parametros ja fixados."""
        assert self._medians  # garantido pelos chamadores

        # Sentinelas antes de qualquer derivacao: 96/98 sao erro, nao contagem.
        total = np.zeros(len(matrix))
        for name, weight in DELINQUENCY_WEIGHTS.items():
            column = matrix[:, self._positions[name]]
            column[np.isin(column, SENTINEL_CODES) | np.isnan(column)] = 0.0
            total += column * weight

        for name, median in self._medians.items():
            column = matrix[:, self._positions[name]]
            column[np.isnan(column)] = median

        dependents = matrix[:, self._positions["NumberOfDependents"]]
        dependents[np.isnan(dependents)] = 0.0

        for name, cap in self._caps.items():
            position = self._positions[name]
            matrix[:, position] = np.minimum(matrix[:, position], cap)

        age = self._positions["age"]
        # fmax e nao maximum: maximum(nan, 18) e nan. A imputacao acima ja cobre
        # o caso, e fmax mantem a rede se a ordem das etapas mudar.
        matrix[:, age] = np.fmax(matrix[:, age], MIN_AGE)

        result = np.column_stack(
            [matrix[:, self._kept], total, (dependents > 0).astype(np.float64)]
        )
        np.nan_to_num(result, copy=False)
        return pd.DataFrame(result, columns=self._feature_names)
