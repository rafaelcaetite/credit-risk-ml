"""Contrato de carga do dataset bruto."""

from typing import Protocol

import pandas as pd


class DataLoaderPort(Protocol):
    """Fornece o dataset inicial bruto (features e alvo)."""

    def load_data(self, source_path: str | None = None) -> tuple[pd.DataFrame, pd.Series]:
        """Carrega X e y. Levanta DataLoadingException se a origem for invalida."""
        ...
