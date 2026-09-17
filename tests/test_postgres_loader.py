"""Testes do adapter de carga a partir de Postgres.

A conexao e injetada por um stub. Nao e uma concessao a falta de banco: o que
importa aqui e o contrato do adapter -- a query emitida, a validacao de schema,
o mapeamento de erro e o rotulo sem credencial. Nada disso precisa de rede, e
testar contra um servidor real trocaria essas garantias por lentidao e flake.
O caminho real fica coberto pelo teste de integracao no fim do arquivo, que so
roda quando CREDIT_DB_DSN existe.
"""

import os
from decimal import Decimal

import pandas as pd
import pytest

from src.adapters.data.gmsc_schema import FEATURE_COLUMNS, TARGET_COLUMN
from src.adapters.data.postgres_credit_loader import DSN_ENV_VAR, PostgresCreditLoader
from src.domain.exceptions import DataLoadingException, DataValidationError

DSN = "postgresql://credito:senha-secreta@db.interno:5432/risco"


class _StubCursor:
    """Cursor minimo: guarda o SQL recebido e devolve as linhas configuradas."""

    def __init__(self, columns, rows, error=None):
        self._rows = rows
        self._error = error
        self.description = [(name,) for name in columns]
        self.executed: str | None = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql):
        if self._error is not None:
            raise self._error
        self.executed = sql

    def fetchall(self):
        return self._rows


class _StubConnection:
    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return self._cursor


def _connect_returning(columns, rows, error=None):
    """Fabrica um `connect` injetavel que sempre entrega o mesmo cursor."""
    cursor = _StubCursor(columns, rows, error)

    def connect(dsn: str):
        connect.dsn = dsn
        return _StubConnection(cursor)

    connect.cursor = cursor
    return connect


def _rows(n: int = 4):
    """Linhas com o schema completo, no formato que o driver devolve: tuplas."""
    columns = (*FEATURE_COLUMNS, TARGET_COLUMN)
    return list(columns), [
        tuple(Decimal(str(index + 1)) for _ in FEATURE_COLUMNS) + (index % 2,)
        for index in range(n)
    ]


def test_query_cita_colunas_e_ordena():
    query = PostgresCreditLoader(connect=lambda dsn: None).query()
    assert '"NumberOfTime30-59DaysPastDueNotWorse"' in query  # o hifen exige aspas
    assert f'"{TARGET_COLUMN}"' in query
    assert query.endswith("FROM gmsc_borrowers ORDER BY borrower_id")


def test_load_data_entrega_o_mesmo_contrato_do_csv():
    columns, rows = _rows()
    loader = PostgresCreditLoader(connect=_connect_returning(columns, rows))

    features, target = loader.load_data(DSN)

    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert TARGET_COLUMN not in features.columns
    assert len(features) == len(target) == len(rows)
    # Decimal chega do driver e precisa sair numerico, senao a validacao de
    # schema reprova colunas legitimas por dtype.
    assert all(pd.api.types.is_numeric_dtype(features[c]) for c in features.columns)
    assert loader.is_synthetic is False


def test_query_executada_e_a_publicada():
    columns, rows = _rows()
    connect = _connect_returning(columns, rows)
    loader = PostgresCreditLoader(connect=connect)

    loader.load_data(DSN)

    assert connect.cursor.executed == loader.query()


def test_fingerprint_e_do_conteudo_nao_do_caminho():
    columns, rows = _rows()
    primeiro = PostgresCreditLoader(connect=_connect_returning(columns, rows))
    primeiro.load_data(DSN)

    igual = PostgresCreditLoader(connect=_connect_returning(columns, rows))
    igual.load_data("postgresql://outro@outro-host/outro-banco")

    diferente = PostgresCreditLoader(connect=_connect_returning(columns, rows[:2]))
    diferente.load_data(DSN)

    assert primeiro.dataset_sha256 == igual.dataset_sha256
    assert primeiro.dataset_sha256 != diferente.dataset_sha256


def test_rotulo_de_origem_nao_carrega_credencial():
    columns, rows = _rows()
    loader = PostgresCreditLoader(connect=_connect_returning(columns, rows))

    loader.load_data(DSN)

    # metadata.json vai para o disco e para o git; a senha nao pode ir junto.
    assert "senha-secreta" not in loader.source_label
    assert "credito" not in loader.source_label
    assert loader.source_label == "postgresql://db.interno/risco#gmsc_borrowers"


def test_dsn_vem_da_variavel_de_ambiente_quando_nao_passado(monkeypatch):
    columns, rows = _rows()
    connect = _connect_returning(columns, rows)
    monkeypatch.setenv(DSN_ENV_VAR, DSN)

    PostgresCreditLoader(connect=connect).load_data(None)

    assert connect.dsn == DSN


def test_sem_dsn_falha_com_mensagem_acionavel(monkeypatch):
    monkeypatch.delenv(DSN_ENV_VAR, raising=False)
    with pytest.raises(DataLoadingException, match=DSN_ENV_VAR):
        PostgresCreditLoader(connect=lambda dsn: None).load_data(None)


def test_tabela_vazia_falha_alto():
    columns, _ = _rows()
    loader = PostgresCreditLoader(connect=_connect_returning(columns, []))
    # Zero linha treinaria um modelo sobre nada; o erro tem que vir aqui, e nao
    # como um traceback do sklearn tres camadas adiante.
    with pytest.raises(DataLoadingException, match="gmsc_borrowers"):
        loader.load_data(DSN)


def test_falha_do_driver_vira_erro_de_carga():
    columns, rows = _rows()
    connect = _connect_returning(columns, rows, error=RuntimeError("conexao recusada"))
    with pytest.raises(DataLoadingException, match="conexao recusada"):
        PostgresCreditLoader(connect=connect).load_data(DSN)


def test_tabela_sem_o_alvo_reprova_na_mesma_validacao_do_csv():
    columns, rows = _rows()
    alvo = columns.index(TARGET_COLUMN)
    sem_alvo = [column for column in columns if column != TARGET_COLUMN]
    truncadas = [row[:alvo] + row[alvo + 1 :] for row in rows]

    loader = PostgresCreditLoader(connect=_connect_returning(sem_alvo, truncadas))

    with pytest.raises(DataValidationError, match=TARGET_COLUMN):
        loader.load_data(DSN)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"table": "gmsc; DROP TABLE gmsc_borrowers"},
        {"table": 'gmsc" --'},
        {"order_by": "1; DELETE FROM gmsc_borrowers"},
        {"table": ""},
    ],
)
def test_identificador_fora_da_allowlist_e_rejeitado(kwargs):
    # Tabela e coluna entram na query por interpolacao (placeholder de driver so
    # liga valor). A allowlist e a unica barreira contra injecao aqui.
    with pytest.raises(DataLoadingException):
        PostgresCreditLoader(connect=lambda dsn: None, **kwargs)


@pytest.mark.skipif(
    not os.environ.get(DSN_ENV_VAR),
    reason=f"integracao: exige {DSN_ENV_VAR} apontando para um Postgres com gmsc_borrowers",
)
def test_integracao_carrega_do_postgres_real():
    features, target = PostgresCreditLoader().load_data()
    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert len(features) == len(target) > 0
    assert set(target.unique()) <= {0, 1}
