"""Caso de uso de treino: split, fit, avaliacao, estabilidade e persistencia."""

from __future__ import annotations

import hashlib
import json
import subprocess
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import RANDOM_SEED
from src.ports.data_loader import DataLoaderPort
from src.ports.evaluator import MetricsEvaluatorPort
from src.ports.feature_pipeline import FeaturePipelinePort
from src.ports.model_runner import RiskModelPort

TEST_SIZE = 0.2
CV_FOLDS = 5
SYNTHETIC_NOTE = "sintético: gate de AUC não aplicável"
SYNTHETIC_HASH = "sintetico"


@dataclass(frozen=True)
class TrainingReport:
    """Resultado de uma execucao de treino, pronto para exibicao."""

    metrics: dict[str, float]
    cv_roc_auc_mean: float
    cv_roc_auc_std: float
    is_synthetic: bool
    feature_names: list[str]
    risk_drivers: list[tuple[str, float]]
    artifacts_dir: Path

    def summary(self) -> str:
        """Tabela de metricas em texto; declara o modo sintetico quando for o caso."""
        gate = SYNTHETIC_NOTE if self.is_synthetic else "dataset real: gate ROC-AUC >= 0.80"
        lines = [
            f"Modo de execucao: {gate}",
            "",
            "| Metrica | Valor |",
            "| --- | --- |",
            f"| ROC-AUC (test) | {self.metrics['roc_auc']:.4f} |",
            f"| KS (test) | {self.metrics['ks']:.4f} |",
            f"| Gini (test) | {self.metrics['gini']:.4f} |",
            f"| ROC-AUC folds (train) | {self.cv_roc_auc_mean:.4f} +/- {self.cv_roc_auc_std:.4f} |",
            "",
            "ModelRiskDrivers (top 5):",
        ]
        lines += [f"  {name}: {value:.4f}" for name, value in self.risk_drivers[:5]]
        lines.append("")
        lines.append(f"Artefatos gravados em: {self.artifacts_dir}")
        return "\n".join(lines)


class TrainingService:
    """Conecta os quatro adapters no pipeline completo de treino (RNF-01)."""

    def __init__(
        self,
        loader: DataLoaderPort,
        pipeline: FeaturePipelinePort,
        model: RiskModelPort,
        evaluator: MetricsEvaluatorPort,
    ) -> None:
        self._loader = loader
        self._pipeline = pipeline
        self._model = model
        self._evaluator = evaluator

    def train(
        self, source_path: str | None = None, output_dir: str | Path = "models"
    ) -> TrainingReport:
        """Executa o fluxo completo e grava model, pipeline e metadata.json."""
        X, y = self._loader.load_data(source_path)
        is_synthetic = bool(getattr(self._loader, "is_synthetic", False))

        # Split antes de qualquer fit: o test nunca participa do aprendizado.
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED
        )

        X_train_features = self._pipeline.fit_transform(X_train)
        self._model.fit(X_train_features, y_train)
        X_test_features = self._pipeline.transform(X_test)  # nunca fit_transform

        metrics = self._evaluator.evaluate(
            y_test.to_numpy(), self._model.predict_proba(X_test_features)
        )
        cv_mean, cv_std = self._fold_roc_auc(X_train, y_train)

        report = TrainingReport(
            metrics=metrics,
            cv_roc_auc_mean=cv_mean,
            cv_roc_auc_std=cv_std,
            is_synthetic=is_synthetic,
            feature_names=self._pipeline.feature_names_,
            risk_drivers=self._model.explain(),
            artifacts_dir=Path(output_dir),
        )
        self._persist(report, source_path)
        return report

    def _fold_roc_auc(self, X: pd.DataFrame, y: pd.Series) -> tuple[float, float]:
        """Stratified K-Fold sobre o train: mede a variancia do ROC-AUC (RF-04).

        Nao seleciona hiperparametros e nao produz o numero oficial do gate.
        """
        folds = StratifiedKFold(
            n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED
        )
        scores: list[float] = []
        for fit_index, fold_index in folds.split(X, y):
            # Copias descartaveis: cada fold reaprende as transformacoes do zero.
            pipeline = deepcopy(self._pipeline)
            model = deepcopy(self._model)
            model.fit(pipeline.fit_transform(X.iloc[fit_index]), y.iloc[fit_index])
            proba = model.predict_proba(pipeline.transform(X.iloc[fold_index]))
            scores.append(
                self._evaluator.evaluate(y.iloc[fold_index].to_numpy(), proba)["roc_auc"]
            )
        return float(np.mean(scores)), float(np.std(scores))

    def _source_label(self, source_path: str | None, is_synthetic: bool) -> str | None:
        """Origem em texto seguro para disco, conforme o loader souber se nomear."""
        if is_synthetic:
            return None
        return getattr(self._loader, "source_label", None) or source_path

    def _persist(self, report: TrainingReport, source_path: str | None) -> None:
        """Grava model.joblib, pipeline.joblib e metadata.json (RNF-03)."""
        output_dir = report.artifacts_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        self._model.save(str(output_dir / "model.joblib"))
        joblib.dump(self._pipeline, output_dir / "pipeline.joblib")

        metadata = {
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "random_seed": RANDOM_SEED,
            "test_size": TEST_SIZE,
            "is_synthetic": report.is_synthetic,
            # Loader que sabe se identificar tem prioridade: um DSN carrega senha
            # e nao pode ir para metadata.json, e uma tabela nao tem hash de arquivo.
            "source_path": self._source_label(source_path, report.is_synthetic),
            "dataset_sha256": getattr(self._loader, "dataset_sha256", None)
            or _dataset_hash(source_path, report.is_synthetic),
            "hyperparameters": self._model.hyperparameters(),
            "metrics": report.metrics,
            "cv_roc_auc_mean": report.cv_roc_auc_mean,
            "cv_roc_auc_std": report.cv_roc_auc_std,
            "feature_names_": report.feature_names,
            "library_versions": _library_versions(),
            "git_commit": _git_commit(),
        }
        serialized = json.dumps(metadata, indent=2, ensure_ascii=False)
        (output_dir / "metadata.json").write_text(serialized, encoding="utf-8")
        # metadata.json e sobrescrito a cada treino; o append aqui preserva o
        # rastro. O treino e deterministico dado seed e dataset_sha256, entao
        # uma linha do historico basta para reconstruir qualquer modelo antigo.
        with (output_dir / "history.jsonl").open("a", encoding="utf-8") as history:
            history.write(json.dumps(metadata, ensure_ascii=False) + "\n")


def _library_versions() -> dict[str, str]:
    """Versoes que definem a semantica dos artefatos serializados."""
    import sklearn
    import xgboost

    return {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}


def _git_commit() -> str | None:
    """SHA do codigo que produziu os artefatos, quando ha repositorio."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _dataset_hash(source_path: str | None, is_synthetic: bool) -> str:
    """Hash do CSV de entrada, ou a marca de execucao sintetica."""
    if is_synthetic or source_path is None:
        return SYNTHETIC_HASH
    return hashlib.sha256(Path(source_path).read_bytes()).hexdigest()


