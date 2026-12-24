"""Interface de linha de comando: treino e score de um tomador."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib

from src.adapters.data.kaggle_credit_loader import KaggleCreditLoader
from src.adapters.data.postgres_credit_loader import PostgresCreditLoader
from src.adapters.evaluation.financial_metrics_evaluator import (
    FinancialMetricsEvaluator,
)
from src.adapters.features.credit_feature_transformer import CreditFeatureTransformer
from src.adapters.models.xgboost_credit_model import XGBoostCreditModel
from src.domain.exceptions import (
    CreditRiskException,
    DataLoadingException,
    ModelNotFittedException,
)
from src.services.scoring_service import ScoringService
from src.services.training_service import TrainingService

DEFAULT_DATA_PATH = Path("data/cs-training.csv")
DEFAULT_MODELS_DIR = Path("models")


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada do `python -m src.cli`."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "train":
            print(_train(args.source, args.data, args.models_dir))
        else:
            print(_score(args))
    except CreditRiskException as error:
        print(f"Erro: {error}", file=sys.stderr)
        return 1
    return 0


def _build_parser() -> argparse.ArgumentParser:
    """Monta os subcomandos `train` e `score`."""
    parser = argparse.ArgumentParser(prog="python -m src.cli", description="CreditRisk ML")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Treina, avalia e persiste os artefatos.")
    train.add_argument(
        "--source",
        choices=("csv", "postgres"),
        default="csv",
        help="Origem dos dados. O resto do pipeline nao muda (DataLoaderPort).",
    )
    train.add_argument(
        "--data",
        default=None,
        help=f"CSV do GMSC (padrao: {DEFAULT_DATA_PATH}) ou, com --source postgres, o DSN.",
    )
    train.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))

    score = subparsers.add_parser("score", help="Score instantaneo de um tomador.")
    score.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    score.add_argument("--id", default="anonimo")
    score.add_argument("--age", type=int, required=True)
    score.add_argument("--income", type=float, required=True)
    score.add_argument("--debt-ratio", type=float, required=True)
    score.add_argument("--utilization", type=float, default=0.3)
    score.add_argument("--open-lines", type=int, default=8)
    score.add_argument("--real-estate", type=int, default=1)
    score.add_argument("--dependents", type=int, default=0)
    score.add_argument("--late-30-59", type=int, default=0)
    score.add_argument("--late-60-89", type=int, default=0)
    score.add_argument("--late-90", type=int, default=0)
    return parser


def _train(source: str, data_path: str | None, models_dir: str) -> str:
    """Roda o pipeline de treino; cai no gerador sintetico se o CSV padrao nao existir.

    A troca de origem para aqui: e o unico ponto que sabe qual adapter existe.
    Pipeline, modelo, avaliador e TrainingService nao mudam uma linha.
    """
    if source == "postgres":
        # Sem default de DSN: o loader resolve por CREDIT_DB_DSN quando None.
        loader = PostgresCreditLoader()
    else:
        # O gerador sintetico so substitui o caminho padrao. Um --data errado
        # treinaria com dado falso sem o usuario perceber.
        if data_path and not Path(data_path).exists():
            raise DataLoadingException(f"CSV nao encontrado: {data_path}")
        loader = KaggleCreditLoader()
        data_path = data_path or str(DEFAULT_DATA_PATH)

    service = TrainingService(
        loader=loader,
        pipeline=CreditFeatureTransformer(),
        model=XGBoostCreditModel(),
        evaluator=FinancialMetricsEvaluator(),
    )
    return service.train(source_path=data_path, output_dir=models_dir).summary()


def _score(args: argparse.Namespace) -> str:
    """Carrega os artefatos uma vez e devolve a decisao formatada."""
    models_dir = Path(args.models_dir)
    if not (models_dir / "model.joblib").exists():
        raise ModelNotFittedException(f"Sem modelo em {models_dir}/. Rode o comando train antes.")
    model = XGBoostCreditModel()
    model.load(str(models_dir / "model.joblib"))
    service = ScoringService(model, joblib.load(models_dir / "pipeline.joblib"))

    decision = service.score_borrower(
        {
            "borrower_id": args.id,
            "RevolvingUtilizationOfUnsecuredLines": args.utilization,
            "age": args.age,
            "NumberOfTime30-59DaysPastDueNotWorse": args.late_30_59,
            "DebtRatio": args.debt_ratio,
            "MonthlyIncome": args.income,
            "NumberOfOpenCreditLinesAndLoans": args.open_lines,
            "NumberOfTimes90DaysLate": args.late_90,
            "NumberRealEstateLoansOrLines": args.real_estate,
            "NumberOfTime60-89DaysPastDueNotWorse": args.late_60_89,
            "NumberOfDependents": args.dependents,
        }
    )
    lines = [
        f"Tomador: {decision.borrower_id}",
        f"ProbabilityOfDefault: {decision.probability_of_default:.4f}",
        f"RiskBand: {decision.risk_band.value}",
        f"Decisao: {'APPROVE' if decision.approved else 'REJECT'}",
    ]
    if decision.adverse_factors:
        lines.append(f"Fatores determinantes (Adverse Action): {', '.join(decision.adverse_factors)}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
