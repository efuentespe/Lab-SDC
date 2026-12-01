# Checklist: ¿tu modelo llegará a producción?

Si respondes "no" a más de tres, tu modelo probablemente será parte del 80 %.

**Negocio**
- [ ] El modelo cambia una decisión concreta y tiene un dueño en el negocio.
- [ ] Se mide en dinero (soles, horas, clientes), no solo en AUC.
- [ ] Se compara contra lo que el negocio hace hoy sin modelo.

**Datos**
- [ ] Cada variable existe al momento de tomar la decisión (sin fuga de información).
- [ ] Hay un contrato de datos que se valida en cada ejecución.
- [ ] Se valida fuera de tiempo: entrenar con el pasado, evaluar con el futuro.

**Modelo**
- [ ] El código vive en un repositorio, no solo en un notebook, y tiene pruebas automáticas.
- [ ] Cada entrenamiento queda registrado: datos, parámetros, métricas y modelo.
- [ ] El preprocesamiento viaja dentro del modelo.
- [ ] Un quality gate con reglas escritas decide la promoción.

**Producción**
- [ ] El modelo se sirve desde un registro (por alias), no desde un archivo suelto.
- [ ] Se puede cambiar o revertir el modelo sin volver a desplegar la aplicación.
- [ ] Se monitorea drift, calibración y la métrica de negocio.
- [ ] Hay un proceso definido para reentrenar y un responsable del modelo.
