"""Adapter de risco de credito: XGBoost com calibracao isotonica pos-hoc."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import train_test_split
import xgboost as xgb
from xgboost import XGBClassifier

from src.config import RANDOM_SEED
from src.domain.exceptions import DataValidationError, ModelNotFittedException


HYPERPARAMETERS: dict[str, object] = {
    "n_estimators": 100,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "eval_metric": "auc",
}
"""Hiperparametros fixos e defensaveis; o MVP nao faz busca (RF-04)."""

CALIBRATION_SIZE = 0.2
"""Fracao do train reservada para ajustar a isotonica, fora do fit do booster."""


class XGBoostCreditModel:
    """Implementa RiskModelPort. Sem reponderacao de classe (RF-07)."""

    def __init__(self) -> None:
        self._model: CalibratedClassifierCV | None = None
        self._booster: XGBClassifier | None = None
        self._feature_names: list[str] | None = None

    @staticmethod
    def _build_estimator() -> XGBClassifier:
        """Monta o XGBoost com hiperparametros fixos, sem reponderacao."""
        return XGBClassifier(**HYPERPARAMETERS, random_state=RANDOM_SEED)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Treina o booster e calibra sobre um holdout interno ao train.

        O train recebido e dividido em duas partes: o booster ajusta na maior,
        e a isotonica ajusta na menor, que o booster nunca viu. Nada disso toca
        o conjunto test. Um unico booster e treinado, e nao cinco, para manter
        o caminho de score dentro do orcamento de latencia do RF-06.
        """
        self._feature_names = list(X.columns)
        matrix = self._as_matrix(X)
        X_fit, X_calib, y_fit, y_calib = train_test_split(
            matrix,
            y,
            test_size=CALIBRATION_SIZE,
            stratify=y,
            random_state=RANDOM_SEED,
        )
        self._booster = self._build_estimator()
        self._booster.fit(X_fit, y_fit)
        self._model = CalibratedClassifierCV(
            FrozenEstimator(self._booster), method="isotonic"
        )
        self._model.fit(X_calib, y_calib)
        self._tune_for_inference()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Devolve o PD calibrado da classe positiva, em [0.0, 1.0]."""
        model = self._require_fitted()
        if list(X.columns) != self._feature_names:
            raise DataValidationError(
                "Colunas de X divergem das registradas no fit "
                f"(esperado {self._feature_names}, recebido {list(X.columns)})."
            )
        return model.predict_proba(self._as_matrix(X))[:, 1]

    def explain(self) -> list[tuple[str, float]]:
        """ModelRiskDrivers: importancia global de features, ordenada."""
        self._require_fitted()
        assert self._booster is not None and self._feature_names is not None
        pairs = zip(
            self._feature_names,
            (float(v) for v in self._booster.feature_importances_),
        )
        return sorted(pairs, key=lambda item: item[1], reverse=True)

    def explain_local(
        self, X: pd.DataFrame, top_k: int = 3
    ) -> list[list[tuple[str, float]]]:
        """ModelRiskDrivers locais (Adverse Action Reasons): features com maior
        contribuicao positiva para o risco de cada solicitante.

        Utiliza a projecao TreeSHAP nativa do XGBoost (pred_contribs=True)
        executada em C++, com custo de sub-milissegundo por instancia.
        """
        self._require_fitted()
        assert self._booster is not None and self._feature_names is not None

        if list(X.columns) != self._feature_names:
            raise DataValidationError(
                "Colunas de X divergem das registradas no fit "
                f"(esperado {self._feature_names}, recebido {list(X.columns)})."
            )

        matrix = self._as_matrix(X)
        booster = self._booster.get_booster()
        dmatrix = xgb.DMatrix(matrix, feature_names=self._feature_names)
        contribs = booster.predict(dmatrix, pred_contribs=True)[:, :-1]

        results: list[list[tuple[str, float]]] = []
        for row in contribs:
            positive_factors = [
                (self._feature_names[i], float(val))
                for i, val in enumerate(row)
                if val > 0.0
            ]
            positive_factors.sort(key=lambda item: item[1], reverse=True)
            results.append(positive_factors[:top_k])

        return results

    def hyperparameters(self) -> dict[str, object]:
        """Configuracao efetiva do modelo, incluindo a etapa de calibracao."""
        return {
            **HYPERPARAMETERS,
            "random_state": RANDOM_SEED,
            "calibration_method": "isotonic",
            "calibration_holdout_size": CALIBRATION_SIZE,
            "class_reweighting": None,
        }

    def save(self, path: str) -> None:
        """Persiste modelo calibrado e nomes de features no mesmo artefato."""
        model = self._require_fitted()
        joblib.dump(
            {
                "model": model,
                "booster": self._booster,
                "feature_names": self._feature_names,
            },
            path,
        )

    def load(self, path: str) -> None:
        """Carrega modelo calibrado e nomes de features persistidos."""
        artifact = joblib.load(path)
        self._model = artifact["model"]
        self._booster = artifact["booster"]
        self._feature_names = artifact["feature_names"]
        self._tune_for_inference()

    @staticmethod
    def _as_matrix(X: pd.DataFrame) -> np.ndarray:
        """Converte para float32 uma unica vez.

        O contrato de nomes de feature e validado por este adapter, nao pelo
        sklearn, entao treinar e predizer sobre ndarray evita a reconversao
        pandas -> DMatrix repetida a cada um dos folds calibrados.
        """
        return X.to_numpy(dtype=np.float32)

    def _tune_for_inference(self) -> None:
        """Fixa uma thread no booster para o caminho de score.

        Com uma unica linha, o overhead de sincronizacao entre threads domina
        o tempo de predicao. O treino ja aconteceu e manteve o paralelismo.
        """
        assert self._booster is not None
        self._booster.set_params(n_jobs=1)

    def _require_fitted(self) -> CalibratedClassifierCV:
        """Garante que o modelo ja foi treinado ou carregado."""
        if self._model is None:
            raise ModelNotFittedException("Modelo ainda nao treinado.")
        return self._model
