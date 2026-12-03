#!/bin/bash
# =====================================================================
# Carga la copia fija de los datos (data/snapshot) en una base recién creada.
# PostgreSQL ejecuta este script SOLO en el primer arranque (volumen vacío),
# después de 01-esquema.sql y 02-vistas.sql.
#
# 1. Verifica la huella SHA-256 de cada archivo contra SHA256SUMS. Si algo no
#    coincide, la inicialización se detiene: no se cargan datos alterados.
# 2. Carga todas las tablas en una sola transacción.
# 3. Registra la carga en la bitácora "ingestas" (tipo 'snapshot').
#
# Todo corre en un subshell: funciona igual si el entrypoint de PostgreSQL
# ejecuta el archivo o si lo carga con "source" (cuando pierde el permiso +x).
# =====================================================================
(
set -euo pipefail

DIR=/snapshot
if [ ! -f "$DIR/SHA256SUMS" ]; then
    echo "03-snapshot: no hay copia fija en $DIR; la base inicia vacía."
    exit 0
fi

echo "03-snapshot: verificando huellas SHA-256..."
(cd "$DIR" && sha256sum --check --strict SHA256SUMS)

CORTE=$(grep -o '"corte": *"[0-9-]*"' "$DIR/MANIFEST.json" | grep -o '[0-9]\{4\}-[0-9]\{2\}-[0-9]\{2\}')
echo "03-snapshot: cargando la copia fija con corte $CORTE..."

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
     -v corte="$CORTE" <<'SQL'
BEGIN;
SET TimeZone TO 'UTC';

-- tipos_temporada ya trae filas del esquema: se agregan solo las que falten.
CREATE TEMP TABLE tmp_tipos (LIKE tipos_temporada);
\copy tmp_tipos FROM PROGRAM 'gunzip -c /snapshot/tipos_temporada.csv.gz' WITH (FORMAT csv, HEADER MATCH)
INSERT INTO tipos_temporada SELECT * FROM tmp_tipos ON CONFLICT (tipo_id) DO NOTHING;

\copy conferencias FROM PROGRAM 'gunzip -c /snapshot/conferencias.csv.gz' WITH (FORMAT csv, HEADER MATCH)
\copy divisiones FROM PROGRAM 'gunzip -c /snapshot/divisiones.csv.gz' WITH (FORMAT csv, HEADER MATCH)
\copy equipos FROM PROGRAM 'gunzip -c /snapshot/equipos.csv.gz' WITH (FORMAT csv, HEADER MATCH)
\copy partidos FROM PROGRAM 'gunzip -c /snapshot/partidos.csv.gz' WITH (FORMAT csv, HEADER MATCH)
\copy estadisticas_equipo_partido FROM PROGRAM 'gunzip -c /snapshot/estadisticas_equipo_partido.csv.gz' WITH (FORMAT csv, HEADER MATCH)
\copy puntos_periodo FROM PROGRAM 'gunzip -c /snapshot/puntos_periodo.csv.gz' WITH (FORMAT csv, HEADER MATCH)

INSERT INTO ingestas (tipo, parametros, estado, registros_guardados, mensaje, finalizada_en)
SELECT 'snapshot', jsonb_build_object('corte', :'corte'), 'completada', COUNT(*),
       format('Copia fija con corte %s: %s partidos', :'corte', COUNT(*)), now()
FROM partidos;
COMMIT;

SELECT temporada, COUNT(*) AS partidos FROM partidos GROUP BY temporada ORDER BY temporada;
SQL
)
