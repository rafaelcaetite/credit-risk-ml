"""Contrato de pre-processamento e engenharia de atributos."""

from typing import Protocol

import pandas as pd


class FeaturePipelinePort(Protocol):
    """Trata missing values, escalonamento e criacao de variaveis."""

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aprende as transformacoes no train e devolve o train transformado."""
        ...

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Aplica as transformacoes ja aprendidas."""
        ...

    @property
    def feature_names_(self) -> list[str]:
        """Colunas produzidas, na ordem exata do DataFrame retornado."""
        ...
