"""PASO 2 · Del notebook a un modelo que SÍ puede llegar a producción.

1. Contrato de datos   -> frena datos sucios y la fuga de información
2. Split fuera de tiempo -> entrena con el pasado, evalúa con el futuro
3. Entrenamiento       -> 3 modelos, todo registrado en MLflow, medido en soles
4. Quality gate        -> el mejor pasa a @champion solo si cumple las reglas
5. Prueba del gate     -> un modelo "apurado" intenta pasar... y es rechazado
"""

import sys

from mlops.config import CONFIG, DATOS, titulo
from mlops.datos import historia, split_temporal, validar_contrato
from mlops.gate import quality_gate, registrar
from mlops.modelos import conectar_mlflow, entrenar

# 1. Contrato de datos -----------------------------------------------------------------
titulo("PASO 2.1 · Contrato de datos")
limpio, reporte = validar_contrato(historia())
print(f"  Filas recibidas: {reporte['filas']:,}")
print(f"  🧹 A cuarentena (nulos, edades imposibles, ingresos negativos): {reporte['cuarentena']}")
for col in reporte["bloqueadas"]:
    fuga = reporte["sospechosas_de_fuga"].get(col)
    extra = f"  <- ¡FUGA! predice sola con AUC {fuga}" if fuga else ""
    print(f"  🚫 Columna bloqueada: {col}{extra}")

# 2. Split fuera de tiempo -------------------------------------------------------------
titulo("PASO 2.2 · Validación fuera de tiempo")
train, test = split_temporal(limpio)
DATOS.mkdir(exist_ok=True)
train.to_csv(DATOS / "train.csv", index=False)
test.to_csv(DATOS / "test.csv", index=False)
for nombre, parte in (("Entrena", train), ("Evalúa", test)):
    print(f"  {nombre}: {len(parte):>6,} solicitudes · {parte.fecha_solicitud.min()} a {parte.fecha_solicitud.max()}")

# 3. Entrenamiento con MLflow ----------------------------------------------------------
titulo("PASO 2.3 · Entrenamiento (todo queda en MLflow)")
conectar_mlflow()
resultados = [entrenar(nombre, nombre, params, train, test)
              for nombre, params in CONFIG["modelos"].items()]
print(f"  {'Modelo':<22}{'AUC':>8}{'Umbral':>8}{'Utilidad':>15}")
for r in resultados:
    print(f"  {r['nombre']:<22}{r['auc']:>8.4f}{r['umbral']:>8.2f}{'S/ ' + format(r['utilidad'], ','):>15}")
r = resultados[0]
print(f"  {'Regla actual (score≥600)':<38}{'S/ ' + format(r['utilidad_regla_actual'], ','):>15}")
print(f"  {'Aprobar a todos':<38}{'S/ ' + format(r['utilidad_aprobar_todos'], ','):>15}")

# 4. Registry + quality gate -----------------------------------------------------------
titulo("PASO 2.4 · Model Registry + quality gate")
mejor = max(resultados, key=lambda x: x["auc"])
registrar(mejor)
aprobado = quality_gate(test)

# 5. ¿Y si alguien sube un modelo apurado? ---------------------------------------------
titulo("PASO 2.5 · Un modelo 'apurado' intenta llegar a producción")
apurado = entrenar("modelo_apurado", "random_forest", {"n_estimators": 5, "max_depth": 1},
                   train, test, candidato=False)
registrar(apurado)
quality_gate(test)

print("\n  👉 Mira todo en MLflow: make ui (puerto 5000). Siguiente: make paso3\n")
sys.exit(0 if aprobado else 1)  # en CI, si el mejor modelo no pasa el gate, el pipeline falla
