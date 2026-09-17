"""Testes do adapter de engenharia de atributos."""

import numpy as np
import pandas as pd
import pytest

from src.adapters.features.credit_feature_transformer import CreditFeatureTransformer
from src.domain.exceptions import DataValidationError, ModelNotFittedException


def make_frame(**overrides: list) -> pd.DataFrame:
    """Monta um DataFrame no schema do GMSC com 5 linhas."""
    base = {
        "RevolvingUtilizationOfUnsecuredLines": [0.1, 0.2, 0.3, 0.4, 50.0],
        "age": [25, 40, 55, 70, 17],
        "NumberOfTime30-59DaysPastDueNotWorse": [0, 1, 2, 0, 0],
        "DebtRatio": [0.2, 0.4, 0.6, 0.8, 5000.0],
        "MonthlyIncome": [1000.0, 2000.0, 3000.0, 4000.0, None],
        "NumberOfOpenCreditLinesAndLoans": [1, 2, 3, 4, 5],
        "NumberOfTimes90DaysLate": [0, 0, 1, 0, 0],
        "NumberRealEstateLoansOrLines": [0, 1, 0, 2, 1],
        "NumberOfTime60-89DaysPastDueNotWorse": [0, 0, 0, 1, 0],
        "NumberOfDependents": [0.0, 2.0, None, 1.0, 0.0],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_fit_transform_nao_deixa_nan_nem_inf() -> None:
    frame = make_frame(DebtRatio=[0.2, np.inf, 0.6, 0.8, 5000.0])
    result = CreditFeatureTransformer().fit_transform(frame)

    assert not result.isna().any().any()
    assert np.isfinite(result.to_numpy(dtype=float)).all()


def test_transform_reaplica_mediana_e_percentil_do_train() -> None:
    transformer = CreditFeatureTransformer()
    train = make_frame()
    transformer.fit_transform(train)

    mediana_train = 2500.0  # mediana de [1000, 2000, 3000, 4000]
    cap_debt_train = float(train["DebtRatio"].quantile(0.99))

    test = make_frame(
        MonthlyIncome=[9000.0, 9000.0, 9000.0, 9000.0, None],
        DebtRatio=[1.0, 1.0, 1.0, 1.0, 99999.0],
    )
    result = transformer.transform(test)

    assert result["MonthlyIncome"].iloc[4] == mediana_train
    assert result["DebtRatio"].max() == pytest.approx(cap_debt_train)
    # o percentil 99 do proprio test seria muito maior; nao pode ser recalculado
    assert cap_debt_train < float(test["DebtRatio"].quantile(0.99))


def test_sentinelas_nao_inflam_total_delinquencies() -> None:
    frame = make_frame(
        **{
            "NumberOfTime30-59DaysPastDueNotWorse": [96, 98, 2, 0, 0],
            "NumberOfTimes90DaysLate": [98, 96, 0, 0, 0],
            "NumberOfTime60-89DaysPastDueNotWorse": [96, 98, 0, 0, 0],
        }
    )
    result = CreditFeatureTransformer().fit_transform(frame)

    assert result["TotalDelinquencies"].iloc[0] == 0
    assert result["TotalDelinquencies"].iloc[1] == 0
    assert result["TotalDelinquencies"].iloc[2] == 2  # 2 atrasos 30-59 * peso 1


def test_colunas_brutas_de_atraso_sao_descartadas() -> None:
    transformer = CreditFeatureTransformer()
    result = transformer.fit_transform(make_frame())
    saida_test = transformer.transform(make_frame())

    for column in (
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
    ):
        assert column not in result.columns
        assert column not in saida_test.columns


def test_feature_names_bate_com_o_dataframe_retornado() -> None:
    transformer = CreditFeatureTransformer()
    train = transformer.fit_transform(make_frame())
    test = transformer.transform(make_frame())

    assert transformer.feature_names_ == list(train.columns)
    assert transformer.feature_names_ == list(test.columns)
    assert "TotalDelinquencies" in transformer.feature_names_
    assert "HasDependents" in transformer.feature_names_
    assert "DebtToIncomeRatio" not in transformer.feature_names_


def test_piso_de_idade_e_flag_de_dependentes() -> None:
    result = CreditFeatureTransformer().fit_transform(make_frame())

    assert result["age"].min() == 18
    assert result["HasDependents"].tolist() == [0, 1, 0, 1, 0]


def test_transform_antes_do_fit_falha_explicitamente() -> None:
    transformer = CreditFeatureTransformer()

    with pytest.raises(ModelNotFittedException):
        transformer.transform(make_frame())
    with pytest.raises(ModelNotFittedException):
        _ = transformer.feature_names_


def test_schema_invalido_e_rejeitado() -> None:
    frame = make_frame().drop(columns=["MonthlyIncome"])

    with pytest.raises(DataValidationError):
        CreditFeatureTransformer().fit_transform(frame)


def test_idade_ausente_recebe_a_mediana_e_nao_zero() -> None:
    result = CreditFeatureTransformer().fit_transform(make_frame(age=[25, 40, 55, 17, None]))

    assert result["age"].iloc[4] == 32.5  # mediana do train, nunca 0
    assert result["age"].min() == 18  # piso continua valendo para 17


def test_taxas_ausentes_recebem_a_mediana_e_nao_zero() -> None:
    """Um DebtRatio nulo virando 0 seria divida zero: o perfil menos arriscado."""
    result = CreditFeatureTransformer().fit_transform(
        make_frame(DebtRatio=[0.2, 0.4, 0.6, 0.8, None])
    )

    assert result["DebtRatio"].iloc[4] == 0.5
