# ==============================================================
#  Laboratorio: el 80 % de los modelos nunca llega a producción
#  Cuatro pasos, cuatro comandos.
# ==============================================================
.DEFAULT_GOAL := ayuda
.PHONY: ayuda setup ui paso1 paso2 paso3 paso4 todo test limpiar

ayuda: ## Muestra los comandos
	@echo ""
	@echo "  make ui      Abre MLflow en el puerto 5000 (déjalo corriendo)"
	@echo "  make paso1   El modelo del notebook: AUC 0.997 que pierde dinero"
	@echo "  make paso2   Contrato de datos + MLflow + quality gate"
	@echo "  make paso3   La API del modelo (puerto 8000, abre /docs)"
	@echo "  make paso4   Producción: drift, alerta y reentrenamiento"
	@echo ""
	@echo "  make todo    Pasos 1, 2 y 4 seguidos   ·   make test   Pruebas automáticas"
	@echo "  make limpiar Borra todo y empieza de cero"
	@echo ""

setup: ## Instala dependencias (Codespaces lo hace solo)
	pip install -r requirements.txt

ui: ## MLflow en segundo plano, puerto 5000
	@if curl -sf localhost:5000/health >/dev/null; then echo "MLflow ya está abierto en el puerto 5000"; else \
	  MLFLOW_DISABLE_AGENT_HINT=1 nohup mlflow server --backend-store-uri sqlite:///mlflow.db \
	    --host 0.0.0.0 --port 5000 --allowed-hosts "*" > /tmp/mlflow.log 2>&1 & \
	  echo -n "Abriendo MLflow"; for i in $$(seq 1 40); do curl -sf localhost:5000/health >/dev/null && break; echo -n "."; sleep 1; done; \
	  echo " listo. Pestaña PORTS -> 5000"; fi

paso1: ## El problema
	python paso1_autopsia.py

paso2: ## Entrenar con buenas prácticas
	python paso2_entrenar.py

paso3: ## Servir el modelo
	uvicorn paso3_api:app --host 0.0.0.0 --port 8000

paso4: ## Monitorear y reentrenar
	python paso4_monitorear.py

todo: paso1 paso2 paso4 ## Todo seguido (sin la API)

test: ## Pruebas automáticas
	python -m pytest -q

limpiar: ## Empezar de cero
	-pkill -f "mlflow server" || true
	rm -rf mlflow.db mlruns data reportes
	@echo "Listo, todo limpio."
