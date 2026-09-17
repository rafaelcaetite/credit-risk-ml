"""Testes do adapter XGBoost de risco de credito."""

import numpy as np
import pandas as pd
import pytest

from src.adapters.models.xgboost_credit_model import XGBoostCreditModel
from src.config import RANDOM_SEED
from src.domain.exceptions import DataValidationError, ModelNotFittedException

FEATURES = ["RevolvingUtilization", "DebtRatio", "DelinquencyHistory90Plus"]


def make_dataset(n: int = 4000) -> tuple[pd.DataFrame, pd.Series]:
    """Dataset sintetico com taxa de default ~12%.

    Dimensionado para que o holdout de calibracao (20%) ainda contenha
    positivos suficientes para a isotonica ser estavel; com poucas centenas
    de linhas o PD medio oscila alem da tolerancia por puro ruido amostral.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    X = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    logit = -2.2 + 1.1 * X["RevolvingUtilization"] + 0.6 * X["DelinquencyHistory90Plus"]
    y = pd.Series(rng.binomial(1, 1.0 / (1.0 + np.exp(-logit))), name="SeriousDelinquency")
    return X, y


@pytest.fixture(scope="module")
def fitted_model() -> tuple[XGBoostCreditModel, pd.DataFrame, pd.Series]:
    X, y = make_dataset()
    model = XGBoostCreditModel()
    model.fit(X, y)
    return model, X, y


def test_predict_proba_dentro_do_intervalo(fitted_model) -> None:
    model, X, _ = fitted_model
    pd_values = model.predict_proba(X)
    assert pd_values.shape == (len(X),)
    assert np.all((pd_values >= 0.0) & (pd_values <= 1.0))


def test_save_load_preserva_predicoes(fitted_model, tmp_path) -> None:
    model, X, _ = fitted_model
    path = str(tmp_path / "modelo.joblib")
    model.save(path)

    recarregado = XGBoostCreditModel()
    recarregado.load(path)

    np.testing.assert_array_equal(model.predict_proba(X), recarregado.predict_proba(X))
    assert recarregado.explain() == model.explain()


def test_pd_medio_proximo_da_taxa_de_default(fitted_model) -> None:
    model, X, y = fitted_model
    assert abs(model.predict_proba(X).mean() - y.mean()) < 0.03


def test_explain_antes_do_fit_levanta() -> None:
    with pytest.raises(ModelNotFittedException):
        XGBoostCreditModel().explain()


def test_explain_devolve_lista_ordenada(fitted_model) -> None:
    model, _, _ = fitted_model
    drivers = model.explain()
    assert sorted(nome for nome, _ in drivers) == sorted(FEATURES)
    importancias = [valor for _, valor in drivers]
    assert importancias == sorted(importancias, reverse=True)


def test_colunas_fora_de_ordem_levantam(fitted_model) -> None:
    model, X, _ = fitted_model
    with pytest.raises(DataValidationError):
        model.predict_proba(X[FEATURES[::-1]])


def test_colunas_renomeadas_levantam(fitted_model) -> None:
    model, X, _ = fitted_model
    with pytest.raises(DataValidationError):
        model.predict_proba(X.rename(columns={"DebtRatio": "Ratio"}))


def test_explain_local_antes_do_fit_levanta() -> None:
    with pytest.raises(ModelNotFittedException):
        XGBoostCreditModel().explain_local(pd.DataFrame([[1.0, 2.0, 3.0]], columns=FEATURES))


def test_explain_local_retorna_fatores_positivos_ordenados(fitted_model) -> None:
    model, _, _ = fitted_model
    high_risk = pd.DataFrame(
        [[3.0, 0.5, 5.0]],
        columns=FEATURES,
    )
    local_drivers = model.explain_local(high_risk, top_k=2)
    assert len(local_drivers) == 1
    sample_factors = local_drivers[0]
    assert len(sample_factors) <= 2
    for name, impact in sample_factors:
        assert name in FEATURES
        assert impact > 0.0
    impacts = [impact for _, impact in sample_factors]
    assert impacts == sorted(impacts, reverse=True)
