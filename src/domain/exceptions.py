"""Excecoes do dominio de risco de credito."""


class CreditRiskException(Exception):
    """Base de todas as excecoes do projeto."""


class DataLoadingException(CreditRiskException):
    """Falha ao carregar o dataset de origem."""


class DataValidationError(CreditRiskException):
    """Dados fora do contrato esperado (schema, ordem de colunas, valores)."""


class ModelNotFittedException(CreditRiskException):
    """Operacao que exige um modelo ja treinado."""
