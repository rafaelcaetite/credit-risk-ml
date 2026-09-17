"""Adapter de metricas financeiras de credito (MetricsEvaluatorPort)."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import ks_2samp
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.domain.entities import APPROVAL_THRESHOLD

CALIBRATION_BINS = 10


@dataclass(frozen=True)
class CalibrationPoint:
    """Um bin por quantil: PD medio predito vs taxa observada."""

    mean_predicted: float
    observed_rate: float


class FinancialMetricsEvaluator:
    """Calcula ROC-AUC (gate), KS, Gini e diagnosticos sob o threshold do dominio."""

    def __init__(self, threshold: float = APPROVAL_THRESHOLD, n_bins: int = CALIBRATION_BINS) -> None:
        self.threshold = threshold
        self.n_bins = n_bins

    def evaluate(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> dict[str, float]:
        """Devolve as metricas nomeadas; a matriz de confusao usa o threshold fixo."""
        y_true = np.asarray(y_true)
        y_pred_proba = np.asarray(y_pred_proba, dtype=float)
        y_pred = (y_pred_proba >= self.threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        roc_auc = float(roc_auc_score(y_true, y_pred_proba))
        return {
            "roc_auc": roc_auc,
            "gini": 2.0 * roc_auc - 1.0,
            "ks": self._ks(y_true, y_pred_proba),
            "brier_score": float(brier_score_loss(y_true, y_pred_proba)),
            "mean_pd_gap": float(abs(y_pred_proba.mean() - y_true.mean())),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "threshold": float(self.threshold),
            "true_negatives": float(tn),
            "false_positives": float(fp),
            "false_negatives": float(fn),
            "true_positives": float(tp),
        }

    def calibration(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> list[CalibrationPoint]:
        """Curva de calibracao com bins por quantil, apenas reportada (sem gate)."""
        observed, predicted = calibration_curve(
            np.asarray(y_true),
            np.asarray(y_pred_proba, dtype=float),
            n_bins=self.n_bins,
            strategy="quantile",
        )
        return [CalibrationPoint(float(p), float(o)) for p, o in zip(predicted, observed)]

    def to_markdown(self, y_true: np.ndarray, y_pred_proba: np.ndarray) -> str:
        """Relatorio em Markdown: metricas, matriz de confusao e calibracao."""
        m = self.evaluate(y_true, y_pred_proba)
        lines = [
            f"# Relatorio de Avaliacao (threshold fixo = {m['threshold']:.2f})",
            "",
            "## Metricas",
            "",
            "| Metrica | Valor | Papel |",
            "| --- | --- | --- |",
            f"| ROC-AUC | {m['roc_auc']:.4f} | gate |",
            f"| Gini | {m['gini']:.4f} | diagnostico |",
            f"| KS | {m['ks']:.4f} | diagnostico |",
            f"| Brier Score | {m['brier_score']:.4f} | diagnostico |",
            f"| Gap PD medio vs observado | {m['mean_pd_gap']:.4f} | gate |",
            f"| F1 | {m['f1']:.4f} | diagnostico |",
            f"| Precisao | {m['precision']:.4f} | diagnostico |",
            f"| Recall | {m['recall']:.4f} | diagnostico |",
            "",
            "## Matriz de Confusao",
            "",
            "| | Previsto adimplente | Previsto inadimplente |",
            "| --- | --- | --- |",
            f"| Real adimplente | {int(m['true_negatives'])} | {int(m['false_positives'])} |",
            f"| Real inadimplente | {int(m['false_negatives'])} | {int(m['true_positives'])} |",
            "",
            f"## Calibracao ({self.n_bins} bins por quantil)",
            "",
            "| Bin | PD medio predito | Taxa observada |",
            "| --- | --- | --- |",
        ]
        for i, point in enumerate(self.calibration(y_true, y_pred_proba), start=1):
            lines.append(f"| {i} | {point.mean_predicted:.4f} | {point.observed_rate:.4f} |")
        return "\n".join(lines)

    @staticmethod
    def _ks(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
        """Maxima separacao cumulativa entre bons e maus pagadores."""
        return float(ks_2samp(y_pred_proba[y_true == 1], y_pred_proba[y_true == 0]).statistic)
