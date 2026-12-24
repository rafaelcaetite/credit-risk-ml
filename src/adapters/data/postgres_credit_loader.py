"""Adapter de carga do dataset GMSC a partir de Postgres.

Existe para provar o desacoplamento que o `DataLoaderPort` promete: trocar CSV
por banco nao toca feature pipeline, modelo, avaliador nem services. Entrega o
mesmo contrato (X, y) e passa pela mesma validacao de schema do CSV.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any, Callable
from urllib.parse import urlsplit

import pandas as pd

from src.adapters.data.gmsc_schema import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    validate_schema,
)
from src.domain.exceptions import DataLoadingException

DSN_ENV_VAR = "CREDIT_DB_DSN"
DEFAULT_TABLE = "gmsc_borrowers"
DEFAULT_ORDER_BY = "borrower_id"

# Identificadores entram na query por interpolacao: placeholder de driver vale
# para valor, nunca para nome de tabela ou coluna. A allowlist e o que impede
# que isso vire injecao.
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class PostgresCreditLoader:
    """Carrega features e alvo do GMSC de uma tabela Postgres."""

    def __init__(
        self,
        connect: Callable[[str], Any] | None = None,
        table: str = DEFAULT_TABLE,
        order_by: str = DEFAULT_ORDER_BY,
    ) -> None:
        self._connect = connect or _psycopg_connect
        self._table = _require_identifier(table, "tabela")
        self._order_by = _require_identifier(order_by, "coluna de ordenacao")
        self.is_synthetic: bool = False
        self.dataset_sha256: str | None = None
        self.source_label: str | None = None

    def load_data(self, source_path: str | None = None) -> tuple[pd.DataFrame, pd.Series]:
        """Retorna (features, alvo). `source_path` e o DSN, ou CREDIT_DB_DSN."""
        dsn = source_path or os.environ.get(DSN_ENV_VAR)
        if not dsn:
            raise DataLoadingException(
                f"DSN do Postgres ausente: passe --data ou defina {DSN_ENV_VAR}."
            )

        frame = self._fetch(dsn)
        if frame.empty:
            raise DataLoadingException(f"Tabela {self._table} nao retornou linhas.")

        validate_schema(frame)
        self.dataset_sha256 = _frame_fingerprint(frame)
        self.source_label = _safe_label(dsn, self._table)
        return frame.loc[:, list(FEATURE_COLUMNS)], frame[TARGET_COLUMN]

    def query(self) -> str:
        """SQL executado. Publico porque e o contrato observavel do adapter."""
        columns = ", ".join(f'"{column}"' for column in (*FEATURE_COLUMNS, TARGET_COLUMN))
        # ORDER BY nao e enfeite: sem ordem estavel o mesmo banco devolve linhas
        # em ordens diferentes, o split de seed fixa cai em outro lugar e o
        # treino deixa de ser reproduzivel sem nenhum erro.
        return f"SELECT {columns} FROM {self._table} ORDER BY {self._order_by}"

    def _fetch(self, dsn: str) -> pd.DataFrame:
        """Abre conexao, executa a query e materializa o resultado."""
        try:
            with self._connect(dsn) as connection, connection.cursor() as cursor:
                cursor.execute(self.query())
                rows = cursor.fetchall()
                names = [column[0] for column in cursor.description]
        except DataLoadingException:
            raise
        except Exception as error:  # driver, rede, SQL: tudo vira falha de carga
            raise DataLoadingException(f"Falha ao consultar o Postgres: {error}") from error

        # `object` deixaria Decimal e None passarem inteiros ate o validate_schema,
        # que entao reprovaria colunas legitimas por dtype.
        return pd.DataFrame(rows, columns=names).apply(pd.to_numeric, errors="coerce")


def _psycopg_connect(dsn: str) -> Any:
    """Conexao real. Import tardio: psycopg e extra, nao dependencia do projeto."""
    try:
        import psycopg
    except ImportError as error:
        raise DataLoadingException(
            'psycopg nao instalado. Rode: pip install -e ".[postgres]"'
        ) from error
    return psycopg.connect(dsn)


def _require_identifier(name: str, role: str) -> str:
    """Barra qualquer coisa que nao seja identificador simples."""
    if not _IDENTIFIER.match(name):
        raise DataLoadingException(f"Nome invalido para {role}: {name!r}")
    return name


def _frame_fingerprint(frame: pd.DataFrame) -> str:
    """Hash do conteudo carregado.

    O CSV tem hash de arquivo; uma tabela nao tem arquivo. Hashear as linhas
    lidas e mais fiel: identifica o dado que de fato treinou o modelo,
    e nao o caminho de onde ele veio.
    """
    digest = pd.util.hash_pandas_object(frame, index=False).values.tobytes()
    return hashlib.sha256(digest).hexdigest()


def _safe_label(dsn: str, table: str) -> str:
    """Rotulo de origem sem credencial: o DSN carrega senha e vai para disco."""
    try:
        parts = urlsplit(dsn)
        host = parts.hostname or "?"
        database = parts.path.lstrip("/") or "?"
    except ValueError:
        return f"postgres#{table}"
    return f"postgresql://{host}/{database}#{table}"
