"""Caso de uso de inferencia: PD, RiskBand e decisao para um novo tomador."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from src.adapters.data.gmsc_schema import FEATURE_COLUMNS
from src.domain.entities import CreditDecision, RiskBand, approve, risk_band_for
from src.domain.exceptions import DataValidationError
from src.ports.feature_pipeline import FeaturePipelinePort
from src.ports.model_runner import RiskModelPort

UNKNOWN_BORROWER = "desconhecido"


class ScoringService:
    """Scoring de tomadores com modelo e pipeline ja carregados em memoria.

    Nao le disco nem recarrega artefatos por chamada, para caber no teto de latencia.
    """

    def __init__(self, model: RiskModelPort, pipeline: FeaturePipelinePort) -> None:
        self._model = model
        self._pipeline = pipeline

    def score_borrower(self, data: dict[str, Any]) -> CreditDecision:
        """Valida o dicionario contra o schema esperado e devolve a CreditDecision."""
        frame = pd.DataFrame([_validated_row(data)], columns=list(FEATURE_COLUMNS))
        transformed = self._pipeline.transform(frame)
        probability = float(self._model.predict_proba(transformed)[0])
        band = risk_band_for(probability)
        is_approved = approve(probability)

        adverse_factors: tuple[str, ...] = ()
        if (not is_approved or band != RiskBand.LOW) and hasattr(self._model, "explain_local"):
            local_drivers = self._model.explain_local(transformed, top_k=3)
            if local_drivers and local_drivers[0]:
                adverse_factors = tuple(name for name, _ in local_drivers[0])

        return CreditDecision(
            borrower_id=str(data.get("borrower_id", UNKNOWN_BORROWER)),
            probability_of_default=probability,
            risk_band=band,
            approved=is_approved,
            adverse_factors=adverse_factors,
        )


def _validated_row(data: dict[str, Any]) -> dict[str, float]:
    """Exige as colunas brutas com numeros nao negativos; NaN vale como nao informado."""
    if not isinstance(data, dict):
        raise DataValidationError(f"Esperado dict, recebido {type(data).__name__}.")

    row: dict[str, float] = {}
    for column in FEATURE_COLUMNS:
        if column not in data:
            raise DataValidationError(f"Campo ausente no dicionario: {column}")
        value = data[column]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise DataValidationError(
                f"Campo {column} deve ser numerico, recebido {type(value).__name__}."
            )
        if value < 0 or math.isinf(value):
            raise DataValidationError(f"Campo {column} fora do intervalo valido: {value}.")
        row[column] = float(value)
    return row
