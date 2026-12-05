# Atajos del proyecto. Todo corre en Docker: solo hacen falta Docker, Docker Compose y make.
# `make` (sin argumentos) lista los comandos.

COMPOSE := docker compose
# Misma imagen base (fijada por su huella) que dash, mlflow y notebooks.
PYTHON_IMAGEN := python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
PIP_TOOLS := pip-tools==7.7.0
# make dependencias ACTUALIZAR=--upgrade sube todo a la última versión compatible con los .in.
COMPILAR := pip-compile --quiet --generate-hashes --allow-unsafe --strip-extras --no-emit-index-url $(ACTUALIZAR)
MOTIVO ?= promoción manual (make promover)

.DEFAULT_GOAL := ayuda
.PHONY: ayuda up down ps logs pruebas humo ci entrenar reentrenar monitorear promover eda \
	    dependencias verificar-copia borrar-todo

ayuda: ## Muestra esta lista
	@echo "Uso: make <comando>"
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-16s %s\n", $$1, $$2}'

.env:
	cp .env.example .env
	@echo "Se creó .env a partir de .env.example"

# --- Pila -----------------------------------------------------------------------------------------

up: .env ## Construye y levanta la pila (db, mlflow, entrenamiento, api, dash)
	$(COMPOSE) up -d --build
	@echo "API http://localhost:8000/docs | Dashboard http://localhost:8050 | MLflow http://localhost:5001"

down: ## Detiene la pila (los datos se conservan en los volúmenes)
	$(COMPOSE) down

ps: ## Estado de los servicios
	$(COMPOSE) ps -a

logs: ## Bitácoras en vivo (SERVICIO=api para ver solo uno)
	$(COMPOSE) logs -f --tail=100 $(SERVICIO)

eda: .env ## Abre Jupyter con el análisis exploratorio en http://localhost:8888
	$(COMPOSE) --profile eda up --build notebook

# --- Pruebas (lo mismo que corre GitHub Actions) -------------------------------------------------------

pruebas: .env ## Pruebas automáticas (pytest) en su contenedor, sin red
	$(COMPOSE) --profile test run --rm --build pruebas

humo: ## Prueba de punta a punta en una pila aislada (CONSTRUIR=0 usa las imágenes ya hechas)
	scripts/humo.sh

ci: pruebas humo ## Pruebas y prueba de humo, como GitHub Actions

# --- Modelo (sobre la pila levantada) ------------------------------------------------------------

entrenar: ## Entrena con la copia fija y registra en MLflow (ARGS=--sin-registro para solo ver)
	$(COMPOSE) exec -e GIT_COMMIT="$$(git rev-parse --short HEAD)" api python -m scripts.entrenar $(ARGS)

reentrenar: ## Challenger contra champion con los datos de la base (ARGS=--sin-promover, ...)
	$(COMPOSE) exec api python -m scripts.reentrenar $(ARGS)

monitorear: ## Reporte de monitoreo del modelo en producción (ARGS=--registrar lo guarda en MLflow)
	$(COMPOSE) exec api python -m scripts.monitorear $(ARGS)

promover: ## Mueve el alias champion: make promover VERSION=1 MOTIVO="reversión"
	@test -n "$(VERSION)" || { echo "Falta VERSION, por ejemplo: make promover VERSION=1"; exit 2; }
	$(COMPOSE) exec api python -m scripts.promover $(VERSION) --motivo "$(MOTIVO)"

# --- Mantenimiento -----------------------------------------------------------------------------------

dependencias: ## Regenera los requirements.txt (versiones y huellas) desde los requirements.in
	docker run --rm -e CUSTOM_COMPILE_COMMAND="make dependencias" -v "$(CURDIR):/repo" -w /repo \
	    $(PYTHON_IMAGEN) sh -ec '\
	    pip install --quiet --root-user-action=ignore $(PIP_TOOLS); \
	    for d in api dash mlflow notebooks; do (cd $$d && $(COMPILAR) requirements.in); done; \
	    (cd api && $(COMPILAR) requirements-dev.in); \
	    chown $(shell id -u):$(shell id -g) */requirements*.txt'
	@git status --short -- '*requirements*.txt'

verificar-copia: ## Verifica las huellas SHA-256 y las filas de la copia fija data/snapshot
	$(COMPOSE) run --rm --no-deps -v "$(CURDIR)/data/snapshot:/entrada:ro" api \
	    python -m scripts.snapshot verificar

borrar-todo: ## Detiene la pila y BORRA la base de datos y MLflow (se recrean de la copia fija)
	$(COMPOSE) down -v
