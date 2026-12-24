"""Erros de uso da CLI terminam com mensagem e codigo 1, sem traceback."""

from pathlib import Path

import pytest

from src.cli import main


def test_csv_informado_e_inexistente_nao_vira_treino_sintetico(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models_dir = tmp_path / "models"
    code = main(["train", "--data", str(tmp_path / "erro.csv"), "--models-dir", str(models_dir)])
    assert code == 1
    assert "CSV nao encontrado" in capsys.readouterr().err
    assert not models_dir.exists()


def test_score_sem_modelo_treinado(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["score", "--models-dir", str(tmp_path), "--age", "40", "--income", "5000"]
    assert main([*args, "--debt-ratio", "0.3"]) == 1
    assert "Rode o comando train" in capsys.readouterr().err
