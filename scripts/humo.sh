#!/usr/bin/env bash
# Prueba de humo de punta a punta (make humo; también la corre GitHub Actions).
#
# Levanta la pila completa (db, mlflow, entrenamiento, api, dash) en un proyecto aparte con
# compose.humo.yaml: contenedores y volúmenes propios, sin puertos publicados y sin ESPN, así que
# todo sale de la copia fija data/snapshot. Después:
#   1. espera a que el servicio "entrenamiento" registre el champion en MLflow,
#   2. espera a que la API lo cargue y calcule las predicciones,
#   3. compara modelo, predicciones y monitoreo con los resultados documentados (docs/03 y 06),
#   4. lanza un reentrenamiento, revisa la decisión documentada y que la API sirva al ganador,
#   5. revisa que el dashboard responda.
# Al final borra los contenedores y volúmenes del proyecto de humo (con CONSERVAR=1 los deja).
#
#   scripts/humo.sh                 construye las imágenes y corre la prueba
#   CONSTRUIR=0 scripts/humo.sh     usa las imágenes ya construidas
set -euo pipefail
cd "$(dirname "$0")/.."

PROYECTO=${PROYECTO:-nba-humo}
LIMITE=${LIMITE:-1200}   # segundos máximos para toda la prueba (sin contar la construcción)
export GIT_COMMIT=${GIT_COMMIT:-$(git rev-parse --short HEAD 2>/dev/null || echo desconocido)}

# Claves de .env.example: el proyecto de humo tiene su propia base, así que no hace falta un .env.
dc() { docker compose -p "$PROYECTO" --env-file .env.example -f compose.yaml -f compose.humo.yaml "$@"; }
paso() { printf '\n== %s (%s s)\n' "$*" "$((SECONDS - INICIO))"; }

terminar() {
    local estado=$?
    if [ "$estado" -ne 0 ]; then
        paso "Falló: estado de los contenedores y últimas líneas de sus bitácoras"
        dc ps -a || true
        dc logs --no-color --tail=60 || true
    fi
    if [ "${CONSERVAR:-0}" = 1 ]; then
        echo "Proyecto $PROYECTO conservado. Para borrarlo: docker compose -p $PROYECTO down -v"
    else
        dc down -v --remove-orphans >/dev/null 2>&1 || true
    fi
    if [ "$estado" -eq 0 ]; then paso "Prueba de humo superada"; else paso "Prueba de humo fallida"; fi
    exit "$estado"
}

if [ "${CONSTRUIR:-1}" != 0 ]; then
    INICIO=$SECONDS
    paso "Construyendo las imágenes"
    dc build
fi

INICIO=$SECONDS
trap terminar EXIT
paso "Levantando la pila (proyecto $PROYECTO, commit $GIT_COMMIT)"
dc down -v --remove-orphans >/dev/null 2>&1 || true   # restos de una corrida anterior
dc up -d

paso "Esperando al servicio entrenamiento"
contenedor=$(dc ps -a -q entrenamiento)
until [ "$(docker inspect -f '{{.State.Status}}' "$contenedor")" = exited ]; do
    if [ "$((SECONDS - INICIO))" -ge "$LIMITE" ]; then echo "No terminó en $LIMITE s"; exit 1; fi
    sleep 5
done
dc logs --no-color --no-log-prefix entrenamiento | tail -n 12
codigo=$(docker inspect -f '{{.State.ExitCode}}' "$contenedor")
if [ "$codigo" -ne 0 ]; then echo "entrenamiento terminó con código $codigo"; exit 1; fi

paso "Revisando la API, MLflow y el dashboard desde dentro de la red de la pila"
dc exec -T -e LIMITE="$((LIMITE - SECONDS + INICIO))" api python - <<'PY'
import json
import os
import time
import urllib.error
import urllib.request

API, MLFLOW, DASH = "http://localhost:8000", "http://mlflow:5000", "http://dash:8050"
MODELO = "nba-gana-local"
fin = time.monotonic() + int(os.environ["LIMITE"])
fallas = []


def pedir(url, metodo="GET"):
    with urllib.request.urlopen(urllib.request.Request(url, method=metodo), timeout=60) as r:
        cuerpo = r.read()
        es_json = "json" in r.headers.get("Content-Type", "")
        return r.status, json.loads(cuerpo) if es_json else cuerpo


def esperar(que, condicion, cada=5):
    print(f"  ... esperando {que}", flush=True)
    while True:
        try:
            valor = condicion()
            if valor:
                return valor
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        if time.monotonic() > fin:
            raise SystemExit(f"Tiempo agotado esperando {que}")
        time.sleep(cada)


def revisar(que, cumple, valor=""):
    print(f"  {'ok   ' if cumple else 'FALLA'} {que}" + (f": {valor}" if valor != "" else ""),
          flush=True)
    if not cumple:
        fallas.append(que)


def cerca(valor, esperado, tolerancia=5e-4):
    return valor is not None and abs(valor - esperado) <= tolerancia


def modelo_cargado():
    estado = pedir(f"{API}/modelo")[1]
    return estado["modelo"] if estado["estado"] == "cargado" else None


def total(temporada):
    filas = pedir(f"{API}/predicciones/rendimiento?temporada={temporada}")[1]["por_origen"]
    return next((f for f in filas if f["origen"] == "total" and f["partidos"]), None)


def reentrenamiento_terminado():
    r = pedir(f"{API}/reentrenamiento")[1]
    return r if r["en_curso"] is None and (r["ultimo"] or r["error"]) else None


revisar("GET /salud", pedir(f"{API}/salud")[0] == 200)

# Champion entrenado con la copia fija (docs/03, sección 3.5).
modelo = esperar("a que la API cargue el champion", modelo_cargado)
revisar("champion: versión 1 del registro", modelo["version"] == 1, modelo["version"])
revisar("datos: copia fija 2026-12-01", modelo["datos_version"] == "2026-12-01",
        modelo["datos_version"])
revisar("modelo elegido en validación",
        modelo["elegido"] == "regresion_logistica[diferencias](C=1.0)", modelo["elegido"])
log_loss = modelo["metricas_prueba"]["log_loss"]
revisar("log loss en prueba ≈ 0.6000", cerca(log_loss, 0.6000), f"{log_loss:.4f}")
alias = pedir(f"{MLFLOW}/api/2.0/mlflow/registered-models/alias?name={MODELO}&alias=champion")[1]
revisar("alias champion en MLflow", alias["model_version"]["version"] == "1",
        alias["model_version"]["version"])

# Predicciones de la temporada en producción (docs/06, "Con la copia fija").
produccion = esperar("las predicciones de 2026-27", lambda: total(2027))
revisar("partidos terminados de 2026-27 con predicción", produccion["partidos"] == 311,
        produccion["partidos"])
revisar("log loss en producción ≈ 0.6266", cerca(produccion["log_loss"], 0.6266),
        f"{produccion['log_loss']:.4f}")

monitoreo = pedir(f"{API}/monitoreo")[1]
revisar("reporte de monitoreo", monitoreo["estado"] in ("ok", "advertencia", "alerta")
        and len(monitoreo["chequeos"]) > 0, monitoreo["estado"])

# Reentrenamiento champion/challenger con los datos de la base (docs/06, "Con la copia fija"). La
# temporada en curso sale de los datos, no del reloj: con la copia fija el resultado es siempre este.
revisar("POST /reentrenamiento", pedir(f"{API}/reentrenamiento", "POST")[0] == 202)
r = esperar("el reentrenamiento", reentrenamiento_terminado)
revisar("reentrenamiento sin errores", r["error"] is None, r["error"] or "")
ultimo = r["ultimo"] or {}
comparacion = ultimo.get("comparacion") or {}
print(f"        {ultimo.get('motivo')}")
revisar("challenger promovido", ultimo.get("decision") == "promovido", ultimo.get("decision"))
revisar("comparados en los mismos partidos de 2026-27", comparacion.get("partidos") == 311,
        comparacion.get("partidos"))
retador = (comparacion.get("challenger") or {}).get("log_loss")
revisar("log loss del challenger ≈ 0.6253", cerca(retador, 0.6253),
        f"{retador:.4f}" if retador is not None else None)
revisar("intento en el historial de MLflow", bool(r["historial"])
        and r["historial"][0]["decision"] == ultimo.get("decision"))
servido = modelo_cargado()
revisar("la API sirve al nuevo champion (versión 2)", servido is not None
        and servido["version"] == ultimo.get("challenger_version") == 2,
        servido and servido["version"])

revisar("dashboard: página", pedir(f"{DASH}/")[0] == 200)
revisar("dashboard: layout", pedir(f"{DASH}/_dash-layout")[0] == 200)

if fallas:
    raise SystemExit(f"{len(fallas)} revisiones fallaron: {', '.join(fallas)}")
PY
