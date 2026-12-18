#!/usr/bin/env bash
# Prueba desde entorno limpio: simula un clon nuevo del repositorio y sigue el README.
#
#   scripts/prueba_entorno_limpio.sh <directorio-destino-vacío>
#
# - Copia solo lo que git versionaría (respeta .gitignore) y deja fuera outputs/, para comprobar que
#   todos los artefactos se regeneran desde cero (sin caché de embeddings, sin .venv, sin colecciones).
# - Levanta un Qdrant APARTE (contenedor, volumen y puertos propios), así no toca la instalación de trabajo.
# - Compara los artefactos regenerados con los del proyecto original.
# - No borra nada. Al terminar para el contenedor de prueba y explica cómo limpiarlo.
#
# Lo que sí reutiliza de la máquina: la caché de paquetes de uv, la imagen de Qdrant y el modelo de
# Hugging Face ya descargado (sin ellos la prueba es igual, pero necesita red y tarda más).
set -euo pipefail

SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:?Uso: scripts/prueba_entorno_limpio.sh <directorio-destino-vacío>}"
PORT="${PRUEBA_QDRANT_PORT:-6353}"
GRPC_PORT="${PRUEBA_QDRANT_GRPC_PORT:-6354}"
NAME="aurum-qdrant-limpio"

if [ -e "$DEST" ] && [ -n "$(ls -A "$DEST" 2>/dev/null)" ]; then
  echo "El destino $DEST no está vacío; usa un directorio nuevo." >&2
  exit 2
fi
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  echo "Ya existe un contenedor $NAME de una prueba anterior. Límpialo antes (ver el final de este script)." >&2
  exit 2
fi
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"
LOG="$DEST/prueba_entorno_limpio.log"
exec > >(tee -a "$LOG") 2>&1
unset VIRTUAL_ENV

paso() { echo; echo "=== $(date +%T) · $*"; }
cronometra() { local t0=$SECONDS; "$@"; echo "--- '$*' terminó en $((SECONDS - t0)) s"; }

paso "1. Copia como un clon (git ls-files respetando .gitignore, sin outputs/)"
git init -q "$DEST"
git --git-dir="$DEST/.git" --work-tree="$SRC" ls-files --others --exclude-standard -z \
  | grep -zv '^outputs/' \
  | (cd "$SRC" && tar --null -T - -cf -) | tar -xf - -C "$DEST"
echo "Ficheros copiados: $(git --git-dir="$DEST/.git" --work-tree="$DEST" ls-files --others --exclude-standard | wc -l)"
for f in .env .venv cache .cache outputs; do
  [ -e "$DEST/$f" ] && { echo "ERROR: $f no debería estar en un clon limpio" >&2; exit 1; }
done
echo "Sin .env, .venv, cache/, .cache/ ni outputs/: correcto."

cd "$DEST"
paso "2. make setup (README · Instalación)"
cronometra make setup

paso "3. .env: Qdrant aparte en el puerto $PORT (README · Solución de problemas, puerto ocupado)"
sed -i "s#^QDRANT_URL=.*#QDRANT_URL=http://localhost:$PORT#; s#^QDRANT_PORT=.*#QDRANT_PORT=$PORT#; s#^QDRANT_GRPC_PORT=.*#QDRANT_GRPC_PORT=$GRPC_PORT#" .env
cat >> .env <<EOF
# Solo para esta prueba: contenedor y volumen propios
AURUM_COMPOSE_PROJECT=$NAME
AURUM_QDRANT_CONTAINER=$NAME
AURUM_QDRANT_VOLUME=$NAME-data
EOF
grep -q "^QDRANT_URL=http://localhost:$PORT$" .env || { echo "ERROR: QDRANT_URL no apunta al Qdrant de prueba" >&2; exit 1; }
grep -E '^(QDRANT_|AURUM_)' .env

paso "4. make up"
cronometra make up
curl -sf "http://localhost:$PORT/collections"; echo

paso "5. make all (validate ingest eval events dups), sin caché de embeddings"
cronometra make all

paso "6. make test"
cronometra make test

paso "7. make reingest-check"
cronometra make reingest-check

paso "8. Comparación con los artefactos del proyecto ($SRC/outputs)"
resultado=0
python3 - "$SRC/outputs" "$DEST/outputs" <<'PY' || resultado=$?
import csv, json, sys
from pathlib import Path
ref, new = Path(sys.argv[1]), Path(sys.argv[2])
ok = True
def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"  [{'OK' if cond else 'DISTINTO'}] {name} {detail}")
def rows(p): return list(csv.DictReader(open(p, encoding="utf-8")))

for f in ["metricas_desarrollo.json", "resultados_busqueda.csv", "filtros.json", "eventos_informe.json",
          "resultados_duplicados.csv", "duplicados_desarrollo.json", "ingesta_informe.json", "reingesta_informe.json"]:
    check(f"{f} regenerado", (new / f).exists())

m_ref, m_new = json.loads((ref / "metricas_desarrollo.json").read_text()), json.loads((new / "metricas_desarrollo.json").read_text())
# El grafo HNSW no es idéntico entre construcciones. En el modo híbrido la rama densa trae 50 candidatos
# por HNSW y, a esa profundidad, algún vecino puede cambiar y mover una posición baja del top-10 fusionado.
# Por eso se tolera una diferencia pequeña en métricas y rankings, y se informa de cuánto cambia.
for k in ("ndcg_at_10", "recall_at_10", "mrr_at_10", "ann_overlap_at_10_vs_exact"):
    check(f"métrica {k}", abs(m_ref[k] - m_new[k]) <= 0.01, f"({m_ref[k]} / {m_new[k]})")

b_ref, b_new = rows(ref / "resultados_busqueda.csv"), rows(new / "resultados_busqueda.csv")
key = lambda r: (r["evaluation_id"], int(r["rank"]))
pos_ref = {key(r): r["product_id"] for r in b_ref}
pos_new = {key(r): r["product_id"] for r in b_new}
same_pos = sum(pos_ref[k] == pos_new.get(k) for k in pos_ref)
sets_ref, sets_new = {}, {}
for r in b_ref: sets_ref.setdefault(r["evaluation_id"], set()).add(r["product_id"])
for r in b_new: sets_new.setdefault(r["evaluation_id"], set()).add(r["product_id"])
overlap = [len(sets_ref[q] & sets_new.get(q, set())) / len(sets_ref[q]) for q in sets_ref]
mean_overlap = sum(overlap) / len(overlap)
check("resultados_busqueda.csv: mismos rankings ciegos", set(sets_ref) == set(sets_new) and mean_overlap >= 0.95,
      f"(posiciones idénticas {same_pos}/{len(pos_ref)}; solapamiento medio del top-10 {mean_overlap:.3f}, mínimo {min(overlap):.1f})")

d_ref, d_new = rows(ref / "resultados_duplicados.csv"), rows(new / "resultados_duplicados.csv")
dk = lambda r: (r["incoming_id"], r["predicted_duplicate"], r["matched_product_id"])
check("resultados_duplicados.csv: mismas decisiones y candidatos", sorted(map(dk, d_ref)) == sorted(map(dk, d_new)))

e = json.loads((new / "eventos_informe.json").read_text())
check("eventos: idempotentes y estado esperado", e["idempotent"] and e["state_matches_expected"] and e["all_visibility_checks_ok"])
check("filtros: siempre la marca pedida", all(x["all_brand_ok"] for x in json.loads((new / "filtros.json").read_text())))
check("reingesta: idempotente", json.loads((new / "reingesta_informe.json").read_text())["idempotent"])
print("\nRESULTADO:", "la entrega se reproduce desde cero" if ok else "hay diferencias (revisar arriba)")
sys.exit(0 if ok else 1)
PY

paso "9. make down (conserva el volumen de prueba)"
make down
cat <<EOF

Prueba terminada. Log completo: $LOG
Para borrar los recursos de la prueba (solo los suyos: contenedor y volumen $NAME, colecciones aurum_* del puerto $PORT):
  cd "$DEST" && make up && AURUM_ALLOW_CLEANUP=true make clean
Después puedes borrar el directorio $DEST.
EOF
exit $resultado
