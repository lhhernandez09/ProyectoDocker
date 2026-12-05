"""Predicciones del modelo en producción y su bitácora en PostgreSQL.

Al arrancar la API y después de cada ingesta se recalculan las características desde la base (con
el mismo código del entrenamiento) y se guardan las predicciones del modelo champion:

- previa: partido que todavía no empieza y que es el PRÓXIMO partido de ambos equipos. Se
  actualiza hasta el inicio y después queda congelada. Si un equipo tiene antes otro partido
  pendiente, aún no se conoce su descanso, su Elo ni sus promedios para este partido, así que no se
  predice: así el modelo recibe lo mismo que vio al entrenar.
- retroactiva: partido de la temporada en producción que ya había empezado cuando el modelo lo vio
  por primera vez (por ejemplo, los que trae la copia fija). Sus características también usan solo
  partidos anteriores, pero la predicción no quedó guardada antes del inicio.

La tabla guarda las entradas exactas del modelo: el monitoreo (etapa 5) las compara con las de
entrenamiento.
"""
import logging
import threading
import time
from datetime import datetime, timezone

import pandas as pd
from psycopg.types.json import Jsonb

from .db import consultar, pool
from .ml import datos, preparacion
from .ml.registro import campeon_actual
from .ml.servicio import ModeloEnProduccion, SinModelo, cargar_campeon, predecir

log = logging.getLogger("predicciones")

DDL = """
CREATE TABLE IF NOT EXISTS predicciones (
    partido_id      BIGINT NOT NULL REFERENCES partidos (partido_id) ON DELETE CASCADE,
    modelo_nombre   VARCHAR(60) NOT NULL,
    modelo_version  INTEGER NOT NULL,
    prob_local      DOUBLE PRECISION NOT NULL CHECK (prob_local BETWEEN 0 AND 1),
    origen          VARCHAR(12) NOT NULL CHECK (origen IN ('previa', 'retroactiva')),
    entradas        JSONB NOT NULL,              -- características que recibió el modelo
    creada_en       TIMESTAMPTZ NOT NULL DEFAULT now(),
    actualizada_en  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (partido_id, modelo_nombre, modelo_version)
);
CREATE INDEX IF NOT EXISTS predicciones_modelo_idx ON predicciones (modelo_nombre, modelo_version);
"""

# Partidos que son el próximo partido pendiente de sus dos equipos y que aún no empiezan.
# Un partido empezado hace menos de 12 horas y sin terminar sigue pendiente (en juego).
PROXIMOS = """
WITH pendientes AS (
    SELECT partido_id, inicio, equipo_local_id, equipo_visitante_id
    FROM partidos
    WHERE NOT completado
      AND estado NOT IN ('STATUS_POSTPONED', 'STATUS_CANCELED')
      AND inicio > now() - interval '12 hours'
),
primero AS (
    SELECT DISTINCT ON (equipo) equipo, partido_id
    FROM (SELECT partido_id, inicio, equipo_local_id AS equipo FROM pendientes
          UNION ALL
          SELECT partido_id, inicio, equipo_visitante_id FROM pendientes) AS por_equipo
    ORDER BY equipo, inicio, partido_id
)
SELECT p.partido_id
FROM pendientes p
JOIN primero l ON l.equipo = p.equipo_local_id AND l.partido_id = p.partido_id
JOIN primero v ON v.equipo = p.equipo_visitante_id AND v.partido_id = p.partido_id
WHERE p.inicio > now()
"""

GUARDAR_PREVIA = """
INSERT INTO predicciones (partido_id, modelo_nombre, modelo_version, prob_local, origen, entradas)
VALUES (%s, %s, %s, %s, 'previa', %s)
ON CONFLICT (partido_id, modelo_nombre, modelo_version) DO UPDATE
SET prob_local = EXCLUDED.prob_local, entradas = EXCLUDED.entradas, actualizada_en = now()
WHERE predicciones.origen = 'previa'
  AND (SELECT inicio FROM partidos WHERE partido_id = EXCLUDED.partido_id) > now()
"""

GUARDAR_RETROACTIVA = """
INSERT INTO predicciones (partido_id, modelo_nombre, modelo_version, prob_local, origen, entradas)
VALUES (%s, %s, %s, %s, 'retroactiva', %s)
ON CONFLICT (partido_id, modelo_nombre, modelo_version) DO NOTHING
"""

_candado = threading.Lock()
_estado: dict = {"modelo": None, "error": None, "actualizacion": None}


def asegurar_tabla() -> None:
    with pool.connection() as conexion:
        conexion.execute(DDL)


def modelo_actual() -> ModeloEnProduccion | None:
    return _estado["modelo"]


def estado() -> dict:
    modelo = _estado["modelo"]
    return {
        "estado": "cargado" if modelo else "sin_modelo",
        "modelo": modelo.resumen() if modelo else None,
        "error": _estado["error"],
        "ultima_actualizacion": _estado["actualizacion"],
    }


def cargar_modelo() -> ModeloEnProduccion:
    """Descarga el champion de MLflow y lo deja en memoria."""
    nombre = datos.cargar_parametros()["entrenamiento"]["modelo_registrado"]
    try:
        modelo = cargar_campeon(nombre)
    except SinModelo as error:
        _estado["error"] = str(error)
        raise
    anterior = _estado["modelo"]
    _estado.update(modelo=modelo, error=None)
    if anterior is None or anterior.version != modelo.version:
        log.info("Modelo en producción: %s versión %s", modelo.nombre, modelo.version)
    return modelo


def seguir_alias() -> bool:
    """Si el alias champion apunta a otra versión (reentrenamiento, reversión manual o cambio
    desde la interfaz de MLflow), carga esa versión. Devuelve True si cambió el modelo."""
    modelo = _estado["modelo"]
    if modelo is None:
        return False
    actual = campeon_actual(modelo.nombre)
    if actual is None or int(actual.version) == modelo.version:
        return False
    log.info("El alias champion cambió de la versión %s a la %s", modelo.version, actual.version)
    cargar_modelo()
    return True


def seguir_alias_sin_fallar() -> None:
    try:
        seguir_alias()
    except Exception as error:
        _estado["error"] = f"No se pudo consultar el alias champion: {error}"
        log.exception("No se pudo consultar el alias champion")


def actualizar() -> dict:
    """Recalcula y guarda las predicciones del modelo cargado."""
    modelo = _estado["modelo"]
    if modelo is None:
        raise SinModelo("No hay modelo cargado")
    with _candado:
        inicio = time.perf_counter()
        prep = preparacion.desde_bd(datos.cargar_parametros())
        prediccion = predecir(modelo, prep.caracteristicas)

        proximos = {fila["partido_id"] for fila in consultar(PROXIMOS)}
        ahora = pd.Timestamp.now(tz="UTC")
        previas = prediccion[prediccion["partido_id"].isin(proximos)]
        retroactivas = prediccion[(prediccion["inicio"] <= ahora)
                                  & (prediccion["conjunto"] == "produccion")]

        def filas(df):
            return [(int(p.partido_id), modelo.nombre, modelo.version, float(p.prob_local),
                     Jsonb(p.entradas)) for p in df.itertuples(index=False)]

        with pool.connection() as conexion, conexion.cursor() as cursor:
            cursor.executemany(GUARDAR_PREVIA, filas(previas))
            cursor.executemany(GUARDAR_RETROACTIVA, filas(retroactivas))

        resultado = {
            "en": datetime.now(timezone.utc),
            "modelo_version": modelo.version,
            "partidos_evaluados": len(prediccion),
            "previas": len(previas),
            "retroactivas_revisadas": len(retroactivas),
            "advertencias_datos": prep.reporte.advertencias,
            "segundos": round(time.perf_counter() - inicio, 2),
        }
        _estado.update(actualizacion=resultado, error=None)
        log.info("Predicciones actualizadas: %s próximas, %s retroactivas revisadas (%.1f s)",
                 resultado["previas"], resultado["retroactivas_revisadas"], resultado["segundos"])
        return resultado


def actualizar_sin_fallar() -> None:
    """Para después de una ingesta: un error de predicción no debe afectar al ETL."""
    if _estado["modelo"] is None:
        return
    try:
        actualizar()
    except Exception as error:
        _estado["error"] = f"Falló la actualización de predicciones: {error}"
        log.exception("Falló la actualización de predicciones")
