"""Model Registry y quality gate: una regla, no una opinión, decide quién llega a producción."""

from __future__ import annotations

import time

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .config import CONFIG, TRACKING_URI, columnas
from .modelos import evaluar

NOMBRE = CONFIG["mlflow"]["modelo"]


def registrar(resultado: dict) -> int:
    """Registra un modelo entrenado como nueva versión @challenger."""
    cliente = MlflowClient(TRACKING_URI)
    version = mlflow.register_model(resultado["model_uri"], NOMBRE).version
    cliente.set_model_version_tag(NOMBRE, version, "umbral", f"{resultado['umbral']:.2f}")
    cliente.set_model_version_tag(NOMBRE, version, "run", resultado["nombre"])
    cliente.set_registered_model_alias(NOMBRE, "challenger", version)
    return int(version)


def cargar(alias: str = "champion"):
    """Producción SIEMPRE carga por alias, nunca por número de versión."""
    mlflow.set_tracking_uri(TRACKING_URI)
    cliente = MlflowClient(TRACKING_URI)
    try:
        mv = cliente.get_model_version_by_alias(NOMBRE, alias)
    except MlflowException:
        return None
    modelo = mlflow.sklearn.load_model(f"models:/{NOMBRE}@{alias}")
    return {"modelo": modelo, "version": int(mv.version), "umbral": float(mv.tags["umbral"]),
            "run": mv.tags.get("run", "")}


def _latencia_ms(modelo, df: pd.DataFrame) -> float:
    numericas, categoricas = columnas()
    fila = df[numericas + categoricas].head(1)
    tiempos = []
    for _ in range(50):
        t0 = time.perf_counter()
        modelo.predict_proba(fila)
        tiempos.append((time.perf_counter() - t0) * 1000)
    return round(sorted(tiempos)[int(0.95 * len(tiempos))], 1)


def quality_gate(test: pd.DataFrame) -> bool:
    """Compara @challenger contra @champion en los MISMOS datos y decide."""
    g = CONFIG["gate"]
    challenger, champion = cargar("challenger"), cargar("champion")
    ch = evaluar(challenger["modelo"], challenger["umbral"], test)
    latencia = _latencia_ms(challenger["modelo"], test)

    reglas = [
        (f"AUC ≥ {g['auc_min']}", ch["auc"] >= g["auc_min"], f"{ch['auc']:.4f}"),
        (f"KS ≥ {g['ks_min']}", ch["ks"] >= g["ks_min"], f"{ch['ks']:.3f}"),
        (f"Latencia ≤ {g['latencia_max_ms']} ms", latencia <= g["latencia_max_ms"], f"{latencia} ms"),
        ("Gana más que la regla actual", ch["utilidad"] > ch["utilidad_regla_actual"],
         f"S/ {ch['utilidad']:,} vs S/ {ch['utilidad_regla_actual']:,}"),
    ]
    if champion:
        cp = evaluar(champion["modelo"], champion["umbral"], test)
        mejora = ch["auc"] - cp["auc"]
        reglas.append(("Mejora al champion actual", mejora >= g["mejora_min_vs_champion"],
                       f"AUC {ch['auc']:.4f} vs {cp['auc']:.4f} (v{champion['version']})"))
    else:
        reglas.append(("Mejora al champion actual", True, "todavía no hay champion"))

    print(f"\n  QUALITY GATE · versión {challenger['version']} ({challenger['run']})")
    for regla, ok, detalle in reglas:
        print(f"    {'✅ PASA ' if ok else '❌ FALLA'}  {regla:<30} {detalle}")
    aprobado = all(ok for _, ok, _ in reglas)

    cliente = MlflowClient(TRACKING_URI)
    cliente.set_model_version_tag(NOMBRE, challenger["version"], "gate",
                                  "aprobado" if aprobado else "rechazado")
    cliente.delete_registered_model_alias(NOMBRE, "challenger")
    if aprobado:
        cliente.set_registered_model_alias(NOMBRE, "champion", challenger["version"])
        print(f"  🏆 PROMOVIDO: la versión {challenger['version']} es el nuevo @champion")
    else:
        actual = f"v{champion['version']}" if champion else "ninguno"
        print(f"  🚫 RECHAZADO: no llega a producción. Sigue el champion {actual}")
    return aprobado
