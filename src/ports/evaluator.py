"""Contrato de avaliacao por metricas financeiras."""

from typing import Protocol

import numpy as np


class MetricsEvaluatorPort(Protocol):
    """Calcula ROC-AUC, KS, Gini e demais metricas sobre o conjunto test."""

    def evaluate(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> dict[str, float]:
        """Devolve o dicionario de metricas nomeadas."""
        ...
