"""Contrato do modelo preditivo de risco."""

from typing import Protocol

import numpy as np
import pandas as pd


class RiskModelPort(Protocol):
    """Fit, inferencia, importancia global e persistencia do modelo."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Treina o modelo e registra os nomes de features recebidos."""
        ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Devolve o PD. Levanta DataValidationError se as colunas de X nao
        baterem por nome e ordem com as registradas no fit."""
        ...

    def explain(self) -> list[tuple[str, float]]:
        """ModelRiskDrivers: importancia global de features, ordenada."""
        ...

    def explain_local(
        self, X: pd.DataFrame, top_k: int = 3
    ) -> list[list[tuple[str, float]]]:
        """Explicabilidade local (Adverse Action Reasons): features com maior
        contribuicao positiva para o risco de cada tomador."""
        ...

    def hyperparameters(self) -> dict[str, object]:
        """Configuracao do modelo, para rastreio no metadata (RNF-03)."""
        ...

    def save(self, path: str) -> None:
        """Persiste o modelo e a lista ordenada de nomes de features."""
        ...

    def load(self, path: str) -> None:
        """Carrega modelo e nomes de features persistidos."""
        ...
