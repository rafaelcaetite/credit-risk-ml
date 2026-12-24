"""Testes do adapter de carga de dados de credito."""

import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.adapters.data.kaggle_credit_loader import (
    BASE_RATE,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    KaggleCreditLoader,
)
from src.config import RANDOM_SEED
from src.domain.exceptions import DataValidationError


@pytest.fixture()
def synthetic() -> tuple[pd.DataFrame, pd.Series]:
    return KaggleCreditLoader().load_data(None)


def test_synthetic_tem_colunas_esperadas_e_numericas(synthetic):
    features, _ = synthetic
    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert all(pd.api.types.is_numeric_dtype(features[c]) for c in features.columns)
    assert not features.isna().any().any()


def test_alvo_nunca_aparece_nas_features(synthetic):
    features, target = synthetic
    assert TARGET_COLUMN not in features.columns
    assert isinstance(features, pd.DataFrame)
    assert isinstance(target, pd.Series)
    assert len(features) == len(target) == 10_000


def test_alvo_binario_com_base_rate_do_rf01(synthetic):
    _, target = synthetic
    assert set(target.unique()) <= {0, 1}
    # +-1pp em torno da taxa do GMSC: o prior aprendido pelo modelo e a taxa observada
    # aqui, e um prior deslocado nega credito a bom pagador em producao.
    assert target.mean() == pytest.approx(BASE_RATE, abs=0.01)


def test_sinal_declarado_permite_auc_acima_de_070(synthetic):
    features, target = synthetic
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, stratify=target, random_state=RANDOM_SEED
    )
    model = GradientBoostingClassifier(random_state=RANDOM_SEED).fit(x_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
    assert auc > 0.70


def test_is_synthetic_reflete_o_caminho_tomado(tmp_path):
    loader = KaggleCreditLoader()
    loader.load_data(None)
    assert loader.is_synthetic is True

    loader.load_data(str(tmp_path / "inexistente.csv"))
    assert loader.is_synthetic is True

    csv = tmp_path / "gmsc.csv"
    _valid_frame().to_csv(csv, index=False)
    features, target = loader.load_data(str(csv))
    assert loader.is_synthetic is False
    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert target.tolist() == [0, 1]


def test_csv_com_coluna_faltante_levanta_erro(tmp_path):
    csv = tmp_path / "faltante.csv"
    _valid_frame().drop(columns=["DebtRatio"]).to_csv(csv, index=False)
    with pytest.raises(DataValidationError, match="DebtRatio"):
        KaggleCreditLoader().load_data(str(csv))


def test_csv_com_coluna_renomeada_levanta_erro(tmp_path):
    csv = tmp_path / "renomeada.csv"
    _valid_frame().rename(columns={"age": "idade"}).to_csv(csv, index=False)
    with pytest.raises(DataValidationError, match="age"):
        KaggleCreditLoader().load_data(str(csv))


def test_csv_sem_alvo_levanta_erro(tmp_path):
    csv = tmp_path / "sem_alvo.csv"
    _valid_frame().drop(columns=[TARGET_COLUMN]).to_csv(csv, index=False)
    with pytest.raises(DataValidationError, match=TARGET_COLUMN):
        KaggleCreditLoader().load_data(str(csv))


def test_csv_com_coluna_nao_numerica_levanta_erro(tmp_path):
    csv = tmp_path / "texto.csv"
    frame = _valid_frame()
    frame["MonthlyIncome"] = ["alta", "baixa"]
    frame.to_csv(csv, index=False)
    with pytest.raises(DataValidationError, match="MonthlyIncome"):
        KaggleCreditLoader().load_data(str(csv))


def _valid_frame() -> pd.DataFrame:
    """CSV minimo de duas linhas com o schema completo do GMSC."""
    return pd.DataFrame(
        {column: [0.5, 0.9] for column in FEATURE_COLUMNS} | {TARGET_COLUMN: [0, 1]}
    )
