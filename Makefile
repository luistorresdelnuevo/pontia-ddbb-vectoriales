# Recorrido principal: make setup up all   (all = validate ingest eval events dups)
SHELL := /bin/bash
CONFIG ?= config/final.yaml
COMPOSE := docker compose --env-file .env -f deploy/qdrant/compose.yaml
RUN := uv run aurum --config $(CONFIG)

.PHONY: setup up down validate ingest reingest-check rebuild status eval events dups all experiments fidelity errors informe summary test clean clean-experiments

setup:            ## Instala dependencias y crea .env
	@test -f .env || cp .env.example .env
	uv sync --extra dev

up:               ## Levanta Qdrant y espera al healthcheck
	$(COMPOSE) up -d --wait

down:             ## Para Qdrant conservando el volumen
	$(COMPOSE) down

validate:         ## Checksums y recuentos del manifest
	$(RUN) validate

ingest:           ## Ingesta idempotente del catálogo completo
	$(RUN) ingest

reingest-check:   ## Repite la ingesta completa 3 veces en aurum_exp_reingesta -> reingesta_informe.json
	$(RUN) reingest-check

rebuild:          ## Reconstruye la colección desde cero (requiere AURUM_ALLOW_CLEANUP=true)
	$(RUN) ingest --rebuild

status:
	$(RUN) status

eval:             ## metricas_desarrollo.json + resultados_busqueda.csv + filtros.json
	$(RUN) eval

events:           ## Aplica los 24 eventos (idempotente)
	$(RUN) events

dups:             ## resultados_duplicados.csv
	$(RUN) dups

all: validate ingest eval events dups

experiments:      ## Experimentos de representación + tabla comparativa
	@for f in config/experiments/*.yaml; do echo "== $$f"; uv run aurum --config $$f experiment || exit 1; done
	uv run aurum summary

fidelity:         ## Barrido HNSW (m, hnsw_ef) frente al oráculo exacto
	$(RUN) fidelity

errors:           ## Atribución de errores -> outputs/atribucion_errores.json (tras all y fidelity)
	$(RUN) errors

informe:          ## informe/informe.pdf a partir de informe/informe.html (requiere Google Chrome o Chromium)
	dot -Tsvg informe/arquitectura.dot -o informe/arquitectura.svg
	$${CHROME:-google-chrome} --headless=new --disable-gpu --no-pdf-header-footer \
		--user-data-dir="$(CURDIR)/.cache/chrome-informe" \
		--print-to-pdf="$(CURDIR)/informe/informe.pdf" "file://$(CURDIR)/informe/informe.html"

summary:
	uv run aurum summary

test:             ## Tests rápidos (sin modelo); los de Qdrant usan solo aurum_test_* y se saltan si no hay servidor
	PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q

clean-experiments: ## Borra colecciones aurum_exp_* (requiere AURUM_ALLOW_CLEANUP=true)
	$(RUN) cleanup --only-experiments

clean:            ## Borra colecciones aurum_* y el volumen (requiere AURUM_ALLOW_CLEANUP=true)
	@if [ "$${AURUM_ALLOW_CLEANUP:-$$(grep -E '^AURUM_ALLOW_CLEANUP=' .env | cut -d= -f2)}" != "true" ]; then \
		echo "Limpieza desactivada: AURUM_ALLOW_CLEANUP=true make clean"; exit 2; fi
	-$(RUN) cleanup
	$(COMPOSE) down --volumes
