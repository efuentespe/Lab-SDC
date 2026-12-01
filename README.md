# 🏦 CrediYa: el modelo que SÍ llega a producción

Laboratorio del webinar **"El 80 % de los modelos de ML nunca llegan a producción: por qué y cómo evitarlo"**.

Un modelo de crédito con **AUC 0.997** en el notebook... que en producción **perdería S/ 1.26 millones**.
En 4 pasos lo convertimos en un modelo que se valida, se sirve como API, se vigila y se reentrena solo.

**No necesitas instalar nada.** Todo corre en GitHub Codespaces.

---

## ▶️ Empieza aquí

1. En este repositorio: **Code → Codespaces → Create codespace on main**.
2. Espera 2-3 minutos mientras se instala todo.
3. En la terminal:

```bash
make ui       # abre MLflow (puerto 5000) y déjalo corriendo
make paso1
make paso2
make paso3    # en una segunda terminal
make paso4
```

> Los puertos se abren desde la pestaña **PORTS** (al lado de la terminal).

---

## Los 4 pasos

### Paso 1 · El problema: `make paso1`

El notebook `notebooks/el_modelo_que_nunca_llego.ipynb` entrena un modelo con resultados de ensueño.
Este paso lo enfrenta a 3,000 solicitudes nuevas:

|  | Notebook | Producción |
|---|---:|---:|
| AUC | 0.997 | 0.726 |
| Tasa de aprobación | – | 100 % |
| Utilidad del trimestre | – | **S/ −1,257,930** |

**¿Por qué?** Su variable más importante, `dias_mora_actual`, se conoce *después* de dar el crédito.
Al decidir siempre vale cero. Es **fuga de información**.

### Paso 2 · Hacerlo bien: `make paso2`

1. **Contrato de datos**: 160 filas con errores van a cuarentena y `dias_mora_actual` queda **bloqueada**.
2. **Validación fuera de tiempo**: entrena con el pasado y evalúa con los últimos 2 meses.
3. **MLflow**: 3 modelos, cada uno con sus datos, parámetros, métricas y gráfico de utilidad.
4. **Quality gate**: el mejor solo pasa a producción (`@champion`) si cumple las reglas de `config.yaml`.
5. **Prueba del gate**: un modelo "apurado" intenta pasar... y es **rechazado**.

| Política | Utilidad (nov-dic 2025) |
|---|---:|
| Aprobar a todos | S/ −649,905 |
| Regla actual (score ≥ 600) | S/ 249,675 |
| **Modelo champion** | **S/ 433,185** |

👀 En MLflow (puerto 5000): cambia el selector de arriba a la izquierda a **Model training**, entra al
experimento `credito-riesgo` y luego a **Models → credito-riesgo-pd**: verás la v1 como `@champion` y la v2 rechazada.

### Paso 3 · El modelo como servicio: `make paso3`

Abre el puerto **8000** y agrega `/docs` a la dirección. Prueba `POST /evaluar` → *Try it out* → *Execute*.

- Cliente de 23 años, informal, score 560 → **RECHAZAR**.
- Cambia `edad` a `150` → error **422**: la API valida con el mismo contrato de datos.
- `GET /salud` dice qué versión del modelo está respondiendo.

### Paso 4 · Producción: `make paso4`

Llegan dos trimestres de solicitudes nuevas:

|  | Trimestre estable | Trimestre con shock económico |
|---|---:|---:|
| Variables con drift (Evidently) | 0 % | **67 %** |
| AUC | 0.786 | 0.741 |
| Default real vs. predicho | 24.3 % vs 24.7 % | 33.2 % vs 39.9 % |
| Decisión | 🟢 OK | 🚨 **REENTRENAR** |

El modelo se reentrena con los datos nuevos, pasa el mismo quality gate y **duplica la utilidad**
(S/ 395,445 → S/ 813,885). La API del paso 3 lo toma sola en segundos, **sin volver a desplegar**: mira `/salud`.

📄 El reporte de drift está en `reportes/drift_shock.html` y en MLflow (run `monitoreo-shock` → *Artifacts*).

---

## Qué hay en el repositorio

```
├── paso1_autopsia.py        # el problema
├── paso2_entrenar.py        # contrato + MLflow + quality gate
├── paso3_api.py             # API con FastAPI
├── paso4_monitorear.py      # Evidently + reentrenamiento
├── mlops/
│   ├── datos.py             # simulador del negocio + contrato de datos
│   ├── modelos.py           # entrenar, medir en soles, registrar en MLflow
│   └── gate.py              # Model Registry + quality gate
├── config.yaml              # TODOS los parámetros y reglas en un solo lugar
├── tests/                   # pruebas automáticas (make test)
├── notebooks/               # el notebook "que nunca llegó"
├── .github/workflows/ci.yml # en cada push: pruebas + entrenamiento + quality gate
└── .devcontainer/           # por eso Codespaces queda listo con un clic
```

🧪 **Experimenta**: cambia algo en `config.yaml` y vuelve a ejecutar. Por ejemplo, sube `gate.auc_min` a `0.80`
o pon `negocio.perdida` en `0.5`, y mira qué decide el quality gate.

---

## Esto es solo el comienzo

Este laboratorio muestra el ciclo completo en su versión más simple. En la **especialización MLOps: Del Modelo
al Entorno Productivo** construyes cada pieza a nivel profesional:

| Aquí lo viste así | En el curso lo llevas a |
|---|---|
| Datos generados por un script | Versionamiento de datos y pipelines con **DVC** |
| 3 modelos con parámetros fijos | Ajuste de hiperparámetros con **Optuna** y runs comparables |
| API con uvicorn | **Docker** y **Docker Compose** (API + MLflow con un comando) |
| CI con pruebas y gate | **CI/CD** completo con build de imágenes |
| Monitoreo con un comando | Reportes automáticos de drift y **proyecto final** de punta a punta |

Además: ingeniería de software para ciencia de datos, buenas prácticas para pasar de notebook a proyecto y un
checklist de producción (`CHECKLIST.md`).

---

## ¿Algo no funciona?

- **El puerto no abre**: pestaña PORTS → clic derecho en el puerto → *Open in Browser*.
- **La API dice 503**: todavía no hay `@champion`; ejecuta `make paso2`.
- **Quiero empezar de cero**: `make limpiar`.

*Datos 100 % sintéticos (fintech ficticia). Supuestos de negocio ilustrativos, editables en `config.yaml`.*
