# Aurum Market · búsqueda semántica y control de altas sobre Qdrant

Motor de descubrimiento para un catálogo de 15.000 productos en español: búsqueda semántica con
top-k configurable, filtro de marca ejecutado **dentro** de la consulta en la base vectorial,
aplicación idempotente de altas/actualizaciones/bajas y detección de altas duplicadas.

- Motor: **Qdrant v1.18.2** en Docker local, con el SDK nativo `qdrant-client` (sin LangChain).
- Embeddings: `intfloat/multilingual-e5-*` en CPU, prefijos `query:`/`passage:`, vectores L2-normalizados,
  `Distance.COSINE` ⇒ el score es una **similitud** (mayor = mejor).
- Sin LLM en tiempo de ejecución, sin servicios de pago y sin credenciales.

Las decisiones de diseño y su evidencia están en el informe ([`informe/informe.pdf`](informe/informe.pdf)).

## Requisitos

| Recurso | Detalle |
|---|---|
| Docker + Docker Compose v2 | Para levantar Qdrant (`deploy/qdrant/compose.yaml`). |
| [uv](https://docs.astral.sh/uv/) | Gestiona Python 3.12 y las dependencias (`uv.lock`). |
| Python 3.12 | uv lo descarga si no está instalado. |
| Disco | ≈ 1,5 GB (torch CPU + modelos e5) + el volumen de Qdrant (< 200 MB). |
| Máquina | Recomendado 4 CPU y 8 GB de RAM. No hace falta GPU. |
| Red | Solo la primera vez (paquetes, imagen de Qdrant y modelo de Hugging Face). |

## Instalación

```bash
make setup   # uv sync --extra dev y copia .env.example -> .env si no existe
make up      # docker compose up -d --wait (Qdrant en localhost:6333)
```

### Variables (`.env`)

| Variable | Por defecto | Uso |
|---|---|---|
| `QDRANT_URL` | `http://localhost:6333` | Dirección del servidor Qdrant. |
| `QDRANT_PORT` / `QDRANT_GRPC_PORT` | `6333` / `6334` | Puertos publicados por Docker (cámbialos si están ocupados y ajusta `QDRANT_URL`). |
| `QDRANT_API_KEY` | vacío | Qdrant local no usa clave. No guardes claves en el repositorio. |
| `AURUM_CONFIG` | `config/final.yaml` | Configuración de la ejecución final. |
| `AURUM_ALLOW_CLEANUP` | `false` | Interruptor de borrado. Solo con `true` se borran colecciones `aurum_*` y el volumen. |
| `OMP_NUM_THREADS` | `4` | Hilos de CPU para el modelo. |
| `HF_HUB_OFFLINE` | (comentada) | `1` para no tocar la red tras la primera descarga del modelo. |

## Recorrido principal

```bash
make all     # = validate ingest eval events dups
make down    # para Qdrant conservando el volumen
```

| Paso | Comando | Qué hace | Salida |
|---|---|---|---|
| 1 | `make validate` | Checksums SHA-256 y recuentos frente a `datos/manifest.json`. | por pantalla |
| 2 | `make ingest` | Texto → embeddings (caché en `cache/`) → upsert por lotes con ID = `record_id`. Espera a recuento exacto y estado `green`. Repetirlo no cambia el recuento. | `outputs/ingesta_informe.json` |
| 3 | `make eval` | nDCG@10 / Recall@10 / MRR@10 en desarrollo, latencia p50/p95, top-10 de las 12 consultas ciegas y las 4 consultas filtradas. | `metricas_desarrollo.json`, `resultados_busqueda.csv`, `filtros.json` |
| 4 | `make events` | Aplica los 24 eventos en orden de `sequence` **dos veces** y compara el hash del estado; verifica cada evento por ID y por búsqueda. | `eventos_informe.json` |
| 5 | `make dups` | Calibra la regla de duplicados con `altas_desarrollo.csv` y la aplica, sin reajustar, a `altas_evaluacion.csv`. | `resultados_duplicados.csv`, `duplicados_desarrollo.json` |

Comandos sueltos:

```bash
make status                                   # estado de la colección (puntos, indexados, HNSW, índices de payload)
make reingest-check                           # repite la ingesta completa 3 veces en aurum_exp_reingesta -> reingesta_informe.json
uv run aurum search "taladro inalámbrico" --top-k 10
uv run aurum search "auriculares" --brand SAMSUNG     # filtro dentro de la consulta
uv run aurum search "auriculares" --exact             # búsqueda exacta (oráculo) en lugar de HNSW
AURUM_ALLOW_CLEANUP=true make rebuild         # borra y reconstruye la colección final
```

Los códigos de salida de la CLI distinguen errores: `3` = Qdrant no disponible, `4` = colección
inexistente, vacía o con esquema incompatible.

## Experimentos

```bash
make experiments   # cada config/experiments/*.yaml en su colección aurum_exp_* + tabla comparativa
make fidelity      # barrido HNSW (m, hnsw_ef) frente a un oráculo exacto NumPy -> fidelidad_ann.{json,csv}
make summary       # regenera outputs/tabla_experimentos.csv
make errors        # atribución de errores -> atribucion_errores.json (tras make all y make fidelity)
```

Cada experimento guarda `config.yaml`, `metrics.json` y `retrieved_ids.jsonl` en
`outputs/experiments/<run_id>/`. El contrato de relevancia (E=3, S=2, C=1, I=0; relevante para
Recall/MRR = E o S) es el mismo en todos.

## Tests

```bash
make test          # PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q
```

No cargan el modelo (usan un encoder falso por hashing de tokens) y tardan ≈ 15 s. Cubren IDs
(UUIDv5 del manifest), nulos, batching, idempotencia, filtros frente a un oráculo NumPy filtrado,
los 24 eventos sobre un mini-catálogo, formato de resultados, métricas calculadas a mano, seguridad
del borrado y errores de proveedor/colección. Los marcados `qdrant` crean y borran colecciones
`aurum_test_*` (nunca tocan `aurum_products` ni `aurum_exp_*`) y se saltan si Qdrant no responde.
Los de `outputs/` se saltan si los artefactos aún no existen.

### Prueba desde entorno limpio

```bash
scripts/prueba_entorno_limpio.sh /tmp/aurum-limpio    # directorio nuevo y vacío; ≈ 9 min
```

Simula un clon nuevo: copia solo lo que versionaría git (sin `.env`, `.venv`, `cache/` ni `outputs/`), sigue este README
(`make setup up all test reingest-check`) contra un Qdrant aparte (contenedor `aurum-qdrant-limpio`, puertos 6353/6354 y
volumen propios) y compara los artefactos regenerados con los de `outputs/`. No borra nada: al terminar indica cómo limpiar
sus recursos. Reutiliza la caché de uv, la imagen de Qdrant y el modelo ya descargado, si existen. Las métricas se comparan
con tolerancia 0,01 y los rankings ciegos por solapamiento del top-10 (≥ 0,95): el grafo HNSW no es idéntico entre
construcciones y, en el modo híbrido, puede mover alguna posición baja (ver la sección 3.3 del informe).

## Limpieza segura

El borrado está desactivado por defecto y solo afecta a recursos de esta actividad (prefijo `aurum_`):

```bash
AURUM_ALLOW_CLEANUP=true make clean-experiments   # solo colecciones aurum_exp_*
AURUM_ALLOW_CLEANUP=true make clean               # colecciones aurum_* + volumen aurum-qdrant-data
```

Sin la variable, `make clean` termina con un aviso y no borra nada.

## Estructura

```
actividad_evaluable/
├── Makefile · pyproject.toml · uv.lock · .env.example
├── config/final.yaml            # configuración de la ejecución final (entregable)
├── config/experiments/*.yaml    # una configuración por experimento
├── deploy/qdrant/compose.yaml   # Qdrant v1.18.2 con volumen nombrado y healthcheck
├── datos/                       # datos del caso (solo lectura)
├── src/aurum/
│   ├── config.py      # contratos (ExperimentConfig, SearchResult) y reglas de seguridad
│   ├── data.py        # DATOS: carga, checksums, contrato de IDs, política de nulos
│   ├── text.py        # TEXTO: modos de representación (title_meta, full_clean, …)
│   ├── embeddings.py  # EMBEDDINGS: modelo local, prefijos, normalización, caché .npy
│   ├── lexical.py     # BM25: baseline en memoria y vectores sparse del modo híbrido
│   ├── store.py       # ALMACENAMIENTO: esquema Qdrant, HNSW, índices de payload, ingesta, estado
│   ├── search.py      # BÚSQUEDA: interfaz común, filtro de marca, errores explícitos
│   ├── metrics.py · evaluation.py   # EVALUACIÓN: métricas, experimentos, fidelidad ANN, latencia
│   ├── events.py      # EVENTOS: mutaciones idempotentes y visibilidad
│   ├── dedup.py       # DEDUP: candidatos en Qdrant + regla calibrada en desarrollo
│   ├── analysis.py    # atribución de errores por capa
│   ├── pipeline.py    # recorrido de ingesta
│   └── cli.py         # `uv run aurum <comando>`
├── tests/             # pytest
├── outputs/           # artefactos generados
└── informe/           # informe PDF y diagrama de arquitectura
```

### Artefactos en `outputs/`

| Fichero | Contenido |
|---|---|
| `resultados_busqueda.csv` | `evaluation_id,rank,product_id,score` · 12 consultas × 10 IDs únicos. |
| `resultados_duplicados.csv` | `incoming_id,predicted_duplicate,matched_product_id,score` · 14 altas. |
| `metricas_desarrollo.json` | `ndcg_at_10`, `recall_at_10`, `mrr_at_10`, `latency_p50_ms`, `latency_p95_ms` + entorno y configuración. |
| `filtros.json` | Las 4 consultas filtradas: resultados, marca correcta y comparación con el oráculo exacto filtrado. |
| `eventos_informe.json` | Recuentos, hash de estado tras 1.ª y 2.ª pasada, visibilidad por ID y búsqueda, sonda de consistencia. |
| `duplicados_desarrollo.json` | Umbrales, P/R/F1 en desarrollo, leave-one-out y casos FP/FN. |
| `ingesta_informe.json` | Recuento antes/después, tiempos de codificación e ingesta, estado de la colección. |
| `tabla_experimentos.csv`, `fidelidad_ann.{json,csv}`, `experiments/<run_id>/` | Experimentos y barrido HNSW. |
| `reingesta_informe.json` | Tres ingestas completas (lotes de 256, 256 y 100) en `aurum_exp_reingesta`: recuento y huella del estado tras cada una. |
| `atribucion_errores.json` | Casos de error por capa (representación, índice, datos, consistencia) con su evidencia. |

## Tiempos aproximados (4 CPU, sin GPU)

| Paso | Tiempo |
|---|---|
| `make setup` (primera vez, descarga torch CPU) | ≈ 3 min |
| `make up` | ≈ 10 s |
| Descarga del modelo e5-small (primera vez) | ≈ 1 min |
| Codificar el catálogo con e5-small `title_meta` (~36 títulos/s) | ≈ 7 min (después, caché: segundos) |
| Ingesta en Qdrant (15.000 puntos, vector denso + sparse BM25) | < 30 s |
| `AURUM_ALLOW_CLEANUP=true make rebuild` (con caché) | ≈ 30 s |
| `make eval` | ≈ 20 s |
| `make events` | ≈ 20 s |
| `make dups` | ≈ 15 s |
| `make all` completo (sin caché) | ≈ 8-9 min (con caché de embeddings: ≈ 1,5 min) |
| `make experiments` (7 experimentos; C, D y F recodifican el catálogo) | ≈ 51 min |
| `make reingest-check` (reutiliza la caché) | ≈ 1,5 min |
| `make fidelity` (reutiliza la caché de embeddings) | ≈ 2 min |
| `make errors` | ≈ 1 min |
| `make test` | ≈ 15 s |

## Resultados

Ejecución final con `config/final.yaml` sobre el catálogo completo (15.000 productos), 4 CPU sin GPU. El análisis completo
y las decisiones están en el informe ([`informe/informe.pdf`](informe/informe.pdf)).

**Búsqueda (8 consultas de desarrollo)** · `metricas_desarrollo.json`

Configuración final: búsqueda híbrida en Qdrant (e5-small sobre título + marca + color, y BM25 sparse, fusionados con RRF).

| nDCG@10 | Recall@10 | MRR@10 | judged@10 | ANN = exacto (top-10) | Latencia p50 / p95 |
|---|---|---|---|---|---|
| 0,601 | 0,231 | 0,891 | 0,60 | 100 % | 20,8 / 25,8 ms |

Relevantes para Recall y MRR: E y S. La latencia es de punta a punta (codificar la consulta: 16,2 / 21,1 ms; búsqueda
híbrida en Qdrant: 4,5 / 5,0 ms), con 10 consultas de calentamiento y 20 repeticiones por consulta.

**Experimentos** · `tabla_experimentos.csv`

| Exp. | Configuración | nDCG@10 | Recall@10 | MRR@10 | Codificar catálogo | p50 consulta |
|---|---|---|---|---|---|---|
| A | BM25, título + marca + color | 0,529 | 0,177 | 0,813 | – | – |
| B | e5-small, título + marca + color | 0,556 | 0,223 | 0,795 | 7 min | 18,8 ms |
| C | e5-small, texto completo limpio | 0,554 | 0,227 | 0,703 | 22 min | 18,8 ms |
| D | e5-small, título + marca + color + descripción | 0,584 | 0,215 | 0,813 | 19 min | 19,6 ms |
| E | e5-small sin prefijos `query:` / `passage:` | 0,373 | 0,166 | 0,591 | 6 min | 18,0 ms |
| F | e5-base, título + marca + color | 0,563 | 0,248 | 0,917 | 22 min | 57,9 ms |
| **G** | **híbrido RRF: B + BM25 sparse en Qdrant (final)** | **0,600** | **0,231** | **0,891** | **7 min (vectores de B)** | **20,0 ms** |

G es la configuración final (secciones 2 y 8 del informe): mejor nDCG@10, mejora 5 de las 8 consultas frente a B y no añade
tiempo de codificación. Los prefijos E5 son imprescindibles (E), y ni el texto largo (C, D) ni e5-base (F) compensan su
coste. Con 8 consultas ninguna diferencia es significativa. La ejecución final da 0,601 en lugar de 0,600 porque ordena
los empates de RRF por `product_id`.

**Fidelidad del índice** · `fidelidad_ann.csv`: con m = 16 y `hnsw_ef` = 128, el HNSW recupera de media el 99,2 % del top-10
exacto en 208 consultas (mínimo 70 %). Con `hnsw_ef` = 64 la media es 96,9 %, pero hay consultas con 0 %. El barrido mide la
rama densa, la única aproximada: la rama BM25 sparse se resuelve con un índice invertido exacto.

**Filtros** · `filtros.json`: las 4 consultas filtradas devuelven 10 resultados, todos de la marca pedida e idénticos a la
búsqueda exacta filtrada. El filtro se aplica en las dos ramas del híbrido antes de fusionar. En Apple y Samsung ninguno de los 10 primeros resultados sin filtro es de esa marca, lo que demuestra que el filtro va
dentro de la consulta y no se aplica después.

**Ingesta y eventos** · `reingesta_informe.json`, `eventos_informe.json`: tres ingestas completas seguidas dejan 15.000 puntos
y el mismo hash de estado. Los 24 eventos (8 altas, 8 actualizaciones, 8 bajas) dejan el estado esperado, una segunda pasada
no lo cambia y todos son visibles por ID y por búsqueda al primer intento.

**Duplicados** · `duplicados_desarrollo.json`, `resultados_duplicados.csv`: con 5 candidatos de Qdrant (solo vector denso), coseno ≥ 0,955 y
selección léxica, la regla acierta los 14 casos de desarrollo (precisión, recall y F1 = 1,0; también en leave-one-out). En
evaluación, aplicada sin reajustes, predice 1 duplicado de 14. Los duplicados de desarrollo son todos fáciles (coseno ≥ 0,978),
así que el recall en duplicados más alejados no se puede estimar con estos datos (ver la sección 5.2 del informe).

**Atribución de errores** · `atribucion_errores.json`: 5 casos, al menos uno por capa (representación, índice, datos y
consistencia), descritos en la sección 6 del informe.

## Solución de problemas

| Síntoma | Causa probable | Solución |
|---|---|---|
| `Bind for 0.0.0.0:6333 failed: port is already allocated` | Otro Qdrant u otro servicio usa el puerto. | Cambia `QDRANT_PORT` (y `QDRANT_URL`) en `.env`, p. ej. `QDRANT_PORT=6343`, `QDRANT_URL=http://localhost:6343`, y repite `make up`. |
| `ERROR proveedor: Qdrant no responde…` (código 3) o `Cannot connect to the Docker daemon` | Docker parado o Qdrant sin levantar. | Arranca Docker y ejecuta `make up`; comprueba con `docker ps` que `aurum-qdrant` está `healthy`. |
| Error descargando el modelo / sin red | Hugging Face no accesible. | Descárgalo una vez con red; después exporta `HF_HUB_OFFLINE=1` (o descoméntalo en `.env`). |
| `ERROR colección: … tiene dim=…; la configuración pide dim=…` (código 4) | La colección se creó con otro modelo o métrica. | `AURUM_ALLOW_CLEANUP=true make rebuild`. |
| `ERROR colección: … no existe / está vacía` | Falta la ingesta. | `make ingest`. |
| `warning: VIRTUAL_ENV=… does not match the project environment` | Hay activado un entorno virtual de otro proyecto. | `unset VIRTUAL_ENV` (o `deactivate`) y repite el comando. |
| `uv sync` intenta instalar torch con CUDA (descarga de GB) | Índice por defecto de PyPI. | No hace falta hacer nada: `pyproject.toml` fija el índice `pytorch-cpu` para torch; usa `uv sync` desde esta carpeta. |
| `pytest` falla al arrancar con `ModuleNotFoundError` de plugins ajenos (p. ej. ROS en `PYTHONPATH`) | pytest autocarga plugins de otros entornos. | Usa `make test` (desactiva la autocarga) o `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q`. |
| `Limpieza desactivada` | Protección por defecto. | Es intencionado: antepón `AURUM_ALLOW_CLEANUP=true` solo si quieres borrar. |
