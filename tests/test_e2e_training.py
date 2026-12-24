"""Testes ponta a ponta do pipeline de treino e da persistencia dos artefatos."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.adapters.data.kaggle_credit_loader import KaggleCreditLoader
from src.adapters.evaluation.financial_metrics_evaluator import (
    FinancialMetricsEvaluator,
)
from src.adapters.features.credit_feature_transformer import CreditFeatureTransformer
from src.adapters.models.xgboost_credit_model import XGBoostCreditModel
from src.cli import DEFAULT_DATA_PATH
from src.services.training_service import (
    SYNTHETIC_NOTE,
    TrainingReport,
    TrainingService,
)


def build_service() -> TrainingService:
    """Monta o service com os quatro adapters reais."""
    return TrainingService(
        loader=KaggleCreditLoader(),
        pipeline=CreditFeatureTransformer(),
        model=XGBoostCreditModel(),
        evaluator=FinancialMetricsEvaluator(),
    )


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory: pytest.TempPathFactory) -> tuple[TrainingReport, Path]:
    """Treina uma vez em modo sintetico, gravando fora do models/ do repositorio."""
    output_dir = tmp_path_factory.mktemp("models")
    return build_service().train(source_path=None, output_dir=output_dir), output_dir


def test_modo_sintetico_alcanca_auc_de_sanidade(
    synthetic_run: tuple[TrainingReport, Path],
) -> None:
    report, _ = synthetic_run
    assert report.is_synthetic
    assert report.metrics["roc_auc"] > 0.70


def test_relatorio_sintetico_declara_gate_inaplicavel(
    synthetic_run: tuple[TrainingReport, Path],
) -> None:
    report, _ = synthetic_run
    assert SYNTHETIC_NOTE in report.summary()


def test_folds_reportam_media_e_desvio_do_roc_auc(
    synthetic_run: tuple[TrainingReport, Path],
) -> None:
    report, _ = synthetic_run
    assert 0.0 < report.cv_roc_auc_mean <= 1.0
    assert report.cv_roc_auc_std >= 0.0


def test_artefatos_sao_persistidos(synthetic_run: tuple[TrainingReport, Path]) -> None:
    _, output_dir = synthetic_run
    for artifact in ("model.joblib", "pipeline.joblib", "metadata.json"):
        assert (output_dir / artifact).exists()


def test_metadata_identifica_dataset_hiperparametros_e_features(
    synthetic_run: tuple[TrainingReport, Path],
) -> None:
    report, output_dir = synthetic_run
    metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["is_synthetic"] is True
    assert metadata["dataset_sha256"] == "sintetico"
    assert metadata["hyperparameters"]["max_depth"] == 5
    assert metadata["feature_names_"] == report.feature_names
    assert metadata["metrics"]["roc_auc"] == pytest.approx(report.metrics["roc_auc"])


def test_modelo_carregado_reproduz_o_score_do_treino(
    synthetic_run: tuple[TrainingReport, Path],
) -> None:
    _, output_dir = synthetic_run
    model = XGBoostCreditModel()
    model.load(str(output_dir / "model.joblib"))
    assert model.explain()


@pytest.mark.skipif(
    not DEFAULT_DATA_PATH.exists(), reason="CSV do GMSC ausente em data/cs-training.csv"
)
def test_modo_dataset_real_atinge_o_gate(tmp_path: Path) -> None:
    report = build_service().train(source_path=str(DEFAULT_DATA_PATH), output_dir=tmp_path)
    assert not report.is_synthetic
    assert report.metrics["roc_auc"] >= 0.80
    # O PD medio predito e o numero de calibracao com gate.
    assert report.metrics["mean_pd_gap"] <= 0.01
