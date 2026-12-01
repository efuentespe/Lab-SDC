"""Lee config.yaml una sola vez. Nada se escribe "a fuego" en el código."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data"
REPORTES = RAIZ / "reportes"

CONFIG = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))

# Base de datos de MLflow en un archivo local. Para la nube solo cambia esta variable.
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{RAIZ / 'mlflow.db'}")


def columnas(cfg: dict = CONFIG) -> tuple[list[str], list[str]]:
    """(numéricas, categóricas) que el modelo puede usar, según el contrato."""
    return list(cfg["contrato"]["rangos"]), list(cfg["contrato"]["categorias"])


def titulo(texto: str) -> None:
    print("\n" + "=" * 70 + f"\n  {texto}\n" + "=" * 70)
