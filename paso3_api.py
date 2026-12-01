"""PASO 3 · El modelo como servicio: una API con FastAPI.

Ejecuta:  make paso3   y abre el puerto 8000 + /docs

- Carga el modelo @champion desde el Model Registry (nunca un archivo suelto).
- Valida cada solicitud con el MISMO contrato de datos del entrenamiento.
- Si el quality gate promueve otro modelo, la API lo toma sola en segundos: sin redeploy.
"""

import time
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, create_model

import mlops  # noqa: F401  (configura variables de entorno de MLflow)
from mlops.config import CONFIG, columnas
from mlops.gate import cargar

NUMERICAS, CATEGORICAS = columnas()

# El esquema de la API se genera desde el contrato de datos de config.yaml
campos = {col: (float, Field(ge=lo, le=hi)) for col, (lo, hi) in CONFIG["contrato"]["rangos"].items()}
campos |= {col: (Literal[tuple(vals)], ...) for col, vals in CONFIG["contrato"]["categorias"].items()}
Solicitud = create_model("Solicitud", **campos)
Solicitud.model_config["json_schema_extra"] = {"examples": [{
    "edad": 23, "ingreso_mensual": 1800, "antiguedad_laboral_meses": 6, "score_buro": 560,
    "atrasos_ult_12m": 2, "num_creditos_activos": 3, "monto_solicitado": 6000, "plazo_meses": 24,
    "ratio_deuda_ingreso": 0.92, "tipo_empleo": "informal", "canal": "app", "region": "lima"}]}
Solicitud.model_rebuild(force=True)


class Respuesta(BaseModel):
    probabilidad_default: float
    decision: Literal["APROBAR", "RECHAZAR"]
    modelo_version: int


app = FastAPI(title="CrediYa · API de riesgo de crédito",
              description="Sirve el modelo @champion del MLflow Model Registry.")
estado = {"champion": None, "revisado": 0.0}


def champion():
    """Revisa el registry cada 10 s: si cambió el @champion, lo carga (sin redeploy)."""
    if time.time() - estado["revisado"] > 10:
        estado["revisado"] = time.time()
        actual = estado["champion"]
        nuevo = cargar("champion")
        if nuevo and (actual is None or nuevo["version"] != actual["version"]):
            estado["champion"] = nuevo
            print(f"🔄 API usando el modelo versión {nuevo['version']} ({nuevo['run']})")
    if estado["champion"] is None:
        raise HTTPException(503, "Todavía no hay modelo @champion. Ejecuta make paso2.")
    return estado["champion"]


@app.get("/salud")
def salud():
    c = champion()
    return {"estado": "ok", "modelo_version": c["version"], "modelo": c["run"], "umbral": c["umbral"]}


@app.post("/evaluar", response_model=Respuesta)
def evaluar(solicitud: Solicitud):  # type: ignore[valid-type]
    c = champion()
    fila = pd.DataFrame([solicitud.model_dump()])[NUMERICAS + CATEGORICAS]
    p = float(c["modelo"].predict_proba(fila)[0, 1])
    return Respuesta(probabilidad_default=round(p, 4),
                     decision="APROBAR" if p < c["umbral"] else "RECHAZAR",
                     modelo_version=c["version"])
