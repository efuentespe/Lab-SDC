"""Pruebas automáticas: corren en cada push (GitHub Actions) y con `make test`."""

import copy

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mlops.config import CONFIG, columnas
from mlops.datos import ContratoRoto, ensuciar, generar_solicitudes, split_temporal, validar_contrato
from mlops.modelos import crear_modelo, utilidad

DATOS = generar_solicitudes(2000, "2024-01-01", "2025-12-31", seed=1)


def test_el_contrato_bloquea_columnas_prohibidas():
    limpio, reporte = validar_contrato(DATOS)
    assert "dias_mora_actual" not in limpio.columns
    assert "dias_mora_actual" in reporte["sospechosas_de_fuga"]


def test_los_datos_sucios_van_a_cuarentena():
    limpio, reporte = validar_contrato(ensuciar(DATOS, 0.03))
    assert reporte["cuarentena"] == 60
    assert limpio["edad"].max() <= 80


def test_si_la_fuga_entra_como_variable_el_pipeline_se_detiene():
    cfg = copy.deepcopy(CONFIG)
    cfg["contrato"]["rangos"]["dias_mora_actual"] = [0, 400]
    with pytest.raises(ContratoRoto, match="fuga"):
        validar_contrato(DATOS, cfg)


def test_nunca_se_entrena_con_el_futuro():
    train, test = split_temporal(validar_contrato(DATOS)[0])
    assert train["fecha_solicitud"].max() < test["fecha_solicitud"].min()


def test_utilidad_calculada_a_mano():
    n = CONFIG["negocio"]
    y, aprobados, monto = [0, 1, 0], [True, True, False], [1000, 1000, 1000]
    assert utilidad(y, aprobados, monto) == pytest.approx(1000 * n["margen"] - 1000 * n["perdida"])


def test_la_api_responde_y_valida_el_contrato(monkeypatch):
    import paso3_api

    numericas, categoricas = columnas()
    limpio = validar_contrato(DATOS)[0]
    modelo = crear_modelo("regresion_logistica", {"max_iter": 500})
    modelo.fit(limpio[numericas + categoricas], limpio["default_90d"])
    monkeypatch.setattr(paso3_api, "cargar",
                        lambda alias: {"modelo": modelo, "version": 7, "umbral": 0.3, "run": "test"})
    paso3_api.estado.update(champion=None, revisado=0.0)

    cliente = TestClient(paso3_api.app)
    ejemplo = paso3_api.Solicitud.model_config["json_schema_extra"]["examples"][0]
    r = cliente.post("/evaluar", json=ejemplo).json()
    assert r["decision"] in {"APROBAR", "RECHAZAR"} and r["modelo_version"] == 7
    assert 0 <= r["probabilidad_default"] <= 1
    assert cliente.post("/evaluar", json={**ejemplo, "edad": 150}).status_code == 422
    assert np.isclose(cliente.get("/salud").json()["umbral"], 0.3)
