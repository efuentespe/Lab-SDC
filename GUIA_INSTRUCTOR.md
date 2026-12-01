# Guion del caso práctico (25 minutos)

## Antes del webinar
1. Abre el Codespace con 30 minutos de anticipación y ejecuta `make limpiar` y luego `make ui`.
2. Abre el puerto 5000 (MLflow) en una pestaña y cambia el selector a **Model training**.
3. Ten dos terminales abiertas y sube el tamaño de letra (Ctrl + `+`).
4. Plan B: un segundo Codespace donde ya ejecutaste `make todo`.

## Minuto a minuto

| Minuto | Qué haces | Qué dices |
|---|---|---|
| 0-2 | Muestra el árbol de archivos y `config.yaml` | "Cuatro pasos, cuatro comandos. Todo lo que decide el sistema está escrito en este archivo." |
| 2-6 | Abre el notebook (AUC 0.997) y luego `make paso1` | "Aprueba al 100 % y pierde S/ 1.26 millones. La culpa es de una sola columna: dias_mora_actual." |
| 6-13 | `make paso2` y recorre la salida | Contrato (160 filas a cuarentena, columna con fuga bloqueada), validación fuera de tiempo, tabla de utilidad, gate que promueve la v1 y rechaza al modelo apurado. |
| 13-16 | MLflow: experimento → un run → *Artifacts* → `utilidad.png`; luego *Models* | "Cada entrenamiento deja evidencia. El registry dice qué modelo está en producción y por qué." |
| 16-19 | Terminal 2: `make paso3`. Puerto 8000 + `/docs` → `/evaluar` con el ejemplo; luego edad = 150 | "El modelo ya es un servicio. Y valida con el mismo contrato: edad 150 se rechaza." |
| 19-24 | Terminal 1: `make paso4` | Trimestre estable: OK. Shock: 67 % de drift → REENTRENAR. Reentrenamiento, gate y tabla ANTES/DESPUÉS: la utilidad se duplica. |
| 24-25 | Refresca `/salud` en la API (ahora versión 3) y muestra `.github/workflows/ci.yml` | "Cambió de modelo sin volver a desplegar. Y en cada push, GitHub repite pruebas, entrenamiento y gate." |

## Si algo falla
- Usa el Codespace del plan B: los resultados ya están en MLflow y en `reportes/`.
- Los números son siempre los mismos (datos simulados con semilla fija), así que puedes narrarlos desde el README.
