"""PASO 4 · Producción: monitorear, detectar el cambio y reentrenar.

1. Trimestre estable    -> el modelo funciona bien
2. Trimestre con shock  -> la economía cambia: ¿lo detectamos?
3. Reentrenamiento      -> nuevo modelo, mismo quality gate, la API lo toma sola
"""

import mlflow
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from mlops.config import CONFIG, DATOS, REPORTES, columnas, titulo
from mlops.datos import historia, split_temporal, trimestre, validar_contrato
from mlops.gate import cargar, quality_gate, registrar
from mlops.modelos import conectar_mlflow, entrenar, evaluar

NUMERICAS, CATEGORICAS = columnas()
ALERTAS = CONFIG["monitoreo"]
referencia = pd.read_csv(DATOS / "train.csv")   # lo que el modelo vio al entrenar
auc_referencia = None


def monitorear(nombre: str) -> bool:
    """Revisa un trimestre de producción. Devuelve True si hay que reentrenar."""
    global auc_referencia
    titulo(f"PASO 4 · Monitoreo del trimestre '{nombre}'")
    nuevas = trimestre(nombre)
    champion = cargar("champion")

    # Señal 1 · Data drift (no necesita etiquetas: se mide desde el día 1)
    definicion = DataDefinition(numerical_columns=NUMERICAS, categorical_columns=CATEGORICAS)
    reporte = Report([DataDriftPreset()]).run(
        reference_data=Dataset.from_pandas(referencia[NUMERICAS + CATEGORICAS], data_definition=definicion),
        current_data=Dataset.from_pandas(nuevas[NUMERICAS + CATEGORICAS], data_definition=definicion))
    drift = next(m["value"]["share"] for m in reporte.dict()["metrics"]
                 if m["config"]["type"].endswith("DriftedColumnsCount"))
    REPORTES.mkdir(exist_ok=True)
    html = REPORTES / f"drift_{nombre}.html"
    reporte.save_html(str(html))

    # Señales 2 y 3 · Desempeño, calibración y negocio (cuando llegan los resultados reales)
    m = evaluar(champion["modelo"], champion["umbral"], nuevas)
    if auc_referencia is None:
        auc_referencia = evaluar(champion["modelo"], champion["umbral"], pd.read_csv(DATOS / "test.csv"))["auc"]

    print(f"  Modelo en producción: v{champion['version']} · {len(nuevas):,} solicitudes nuevas")
    print(f"  📊 Variables con drift:        {drift:.0%}")
    print(f"  🎯 AUC:                        {m['auc']:.3f}  (al entrenar: {auc_referencia:.3f})")
    print(f"  ⚖️  Default real vs predicho:   {m['default_real']:.1%} vs {m['default_predicho']:.1%}")
    print(f"  ✅ Tasa de aprobación:         {m['tasa_aprobacion']:.1%}")
    print(f"  💰 Utilidad del trimestre:     S/ {m['utilidad']:,}")

    motivos = []
    if drift > ALERTAS["alerta_drift"]:
        motivos.append(f"drift en {drift:.0%} de las variables")
    if auc_referencia - m["auc"] > ALERTAS["alerta_caida_auc"]:
        motivos.append(f"el AUC cayó {auc_referencia - m['auc']:.3f}")
    if abs(m["default_real"] - m["default_predicho"]) > ALERTAS["alerta_calibracion"]:
        motivos.append("el modelo está descalibrado")

    with mlflow.start_run(run_name=f"monitoreo-{nombre}"):
        mlflow.log_metrics({"drift": drift, **m})
        mlflow.log_artifact(str(html))
        mlflow.set_tag("decision", "REENTRENAR" if motivos else "OK")

    print(f"  📄 Reporte de Evidently: reportes/{html.name} (también en MLflow)")
    if motivos:
        print(f"  🚨 DECISIÓN: REENTRENAR · {' · '.join(motivos)}")
    else:
        print("  🟢 DECISIÓN: OK · el modelo sigue sano")
    return bool(motivos)


conectar_mlflow()
monitorear("estable")
if monitorear("shock"):
    titulo("PASO 4 · Reentrenamiento con los datos nuevos")
    datos, _ = validar_contrato(pd.concat([historia(), trimestre("estable"), trimestre("shock")]))
    train, test = split_temporal(datos)
    print(f"  Entrena hasta {train.fecha_solicitud.max()} · evalúa {test.fecha_solicitud.min()} a "
          f"{test.fecha_solicitud.max()} ({len(test):,} solicitudes)")
    resultados = [entrenar(f"{nombre}_reentrenado", nombre, params, train, test)
                  for nombre, params in CONFIG["modelos"].items()]
    for r in resultados:
        print(f"    {r['nombre']:<32} AUC {r['auc']:.4f} · utilidad S/ {r['utilidad']:,}")
    anterior = cargar("champion")
    antes = evaluar(anterior["modelo"], anterior["umbral"], test)
    registrar(max(resultados, key=lambda x: x["auc"]))
    if quality_gate(test):
        nuevo = cargar("champion")
        despues = evaluar(nuevo["modelo"], nuevo["umbral"], test)
        print(f"\n  {'':<22}{'ANTES (v' + str(anterior['version']) + ')':>14}{'DESPUÉS (v' + str(nuevo['version']) + ')':>16}")
        print(f"  {'AUC':<22}{antes['auc']:>14.3f}{despues['auc']:>16.3f}")
        print(f"  {'Tasa de aprobación':<22}{antes['tasa_aprobacion']:>14.1%}{despues['tasa_aprobacion']:>16.1%}")
        print(f"  {'Utilidad':<22}{'S/ ' + format(antes['utilidad'], ','):>14}{'S/ ' + format(despues['utilidad'], ','):>16}")
        print("\n  👉 La API (make paso3) tomará el nuevo modelo en ~10 segundos. Revisa /salud.\n")
