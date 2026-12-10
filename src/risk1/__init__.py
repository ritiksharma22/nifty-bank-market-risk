"""Project 1: market-risk study of an Indian bank-stock portfolio (NIFTY Bank proxy)."""

__version__ = "0.1.0"


class DataError(RuntimeError):
    """Raised when input data fails a hard validation check. Pipelines exit non-zero on it."""
