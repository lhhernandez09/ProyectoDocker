"""Carga de datos para el modelo.

Las dos fuentes producen la MISMA tabla canónica (un renglón por partido), para que el
entrenamiento (copia fija) y las predicciones en vivo (PostgreSQL) usen exactamente el mismo
código de validación y de características:

  - cargar_snapshot(): data/snapshot, después de verificar sus huellas SHA-256.
  - cargar_bd():       la base de datos de la API.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml

# Estadísticas del box score: columna en la base -> nombre corto en la tabla canónica.
ESTADISTICAS = {
    "rebotes": "rebotes",
    "asistencias": "asistencias",
    "tiros_campo_anotados": "tc_anotados",
    "tiros_campo_intentados": "tc_intentados",
    "triples_anotados": "t3_anotados",
    "triples_intentados": "t3_intentados",
    "tiros_libres_anotados": "tl_anotados",
    "tiros_libres_intentados": "tl_intentados",
}

COLUMNAS_PARTIDO = [
    "partido_id", "temporada", "tipo_temporada", "fecha", "inicio", "tipo_partido",
    "completado", "sitio_neutral", "equipo_local_id", "equipo_visitante_id",
    "puntos_local", "puntos_visitante",
]

COLUMNAS_ESTADISTICAS = [f"{corto}_{lado}" for lado in ("local", "visitante")
                         for corto in ESTADISTICAS.values()]

COLUMNAS = COLUMNAS_PARTIDO + ["es_nba_local", "es_nba_visitante"] + COLUMNAS_ESTADISTICAS

PARAMETROS = Path(__file__).resolve().parents[2] / "params.yaml"


class CopiaAlterada(Exception):
    """Algún archivo de la copia fija no coincide con su huella SHA-256."""


def cargar_parametros(ruta: Path | str = PARAMETROS) -> dict:
    return yaml.safe_load(Path(ruta).read_text())


def sha256(ruta: Path) -> str:
    huella = hashlib.sha256()
    with Path(ruta).open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1 << 20), b""):
            huella.update(bloque)
    return huella.hexdigest()


def verificar_huellas(directorio: Path | str) -> dict:
    """Comprueba SHA256SUMS y devuelve el manifiesto de la copia."""
    directorio = Path(directorio)
    for linea in (directorio / "SHA256SUMS").read_text().splitlines():
        huella, archivo = linea.split("  ", 1)
        if sha256(directorio / archivo) != huella:
            raise CopiaAlterada(f"{archivo} no coincide con su huella en SHA256SUMS")
    return json.loads((directorio / "MANIFEST.json").read_text())


def tabla_canonica(partidos: pd.DataFrame, equipos: pd.DataFrame,
                   estadisticas: pd.DataFrame) -> pd.DataFrame:
    """Un renglón por partido con el box score de cada lado y si cada equipo es de la NBA."""
    es_nba = equipos.set_index("equipo_id")["es_nba"].astype(bool)
    stats = estadisticas.rename(columns=ESTADISTICAS).set_index(["partido_id", "equipo_id"])
    stats = stats[list(ESTADISTICAS.values())]

    tabla = partidos[COLUMNAS_PARTIDO].copy()
    for lado, columna in (("local", "equipo_local_id"), ("visitante", "equipo_visitante_id")):
        tabla[f"es_nba_{lado}"] = tabla[columna].map(es_nba).fillna(False).astype(bool)
        claves = pd.MultiIndex.from_arrays([tabla["partido_id"], tabla[columna]])
        lado_stats = stats.reindex(claves).add_suffix(f"_{lado}")
        tabla = pd.concat([tabla.reset_index(drop=True), lado_stats.reset_index(drop=True)], axis=1)

    tabla["fecha"] = pd.to_datetime(tabla["fecha"])
    tabla["inicio"] = pd.to_datetime(tabla["inicio"], utc=True)
    tabla["completado"] = tabla["completado"].astype(bool)
    tabla["sitio_neutral"] = tabla["sitio_neutral"].astype(bool)
    # Marcadores y box score como float: NaN = dato faltante (partido no jugado o sin box score).
    for columna in ["puntos_local", "puntos_visitante"] + COLUMNAS_ESTADISTICAS:
        tabla[columna] = pd.to_numeric(tabla[columna], errors="coerce").astype("float64")
    return tabla[COLUMNAS].sort_values(["inicio", "partido_id"]).reset_index(drop=True)


def filtrar_poblacion(tabla: pd.DataFrame, parametros: dict) -> pd.DataFrame:
    """Partidos que entran al modelo: fases de params.yaml y ambos equipos de la NBA.

    No filtra por "completado": los partidos programados también se necesitan para predecirlos.
    """
    seleccion = (tabla["tipo_temporada"].isin(parametros["datos"]["tipos_temporada"])
                 & tabla["es_nba_local"] & tabla["es_nba_visitante"])
    return tabla[seleccion].reset_index(drop=True)


def cargar_snapshot(directorio: Path | str) -> tuple[pd.DataFrame, dict]:
    """Tabla canónica desde la copia fija. Falla si la copia fue alterada."""
    directorio = Path(directorio)
    manifiesto = verificar_huellas(directorio)

    def leer(tabla):
        return pd.read_csv(directorio / f"{tabla}.csv.gz", true_values=["t"], false_values=["f"])

    tabla = tabla_canonica(leer("partidos"), leer("equipos"), leer("estadisticas_equipo_partido"))
    return tabla, manifiesto


def cargar_bd() -> pd.DataFrame:
    """Tabla canónica desde PostgreSQL (los mismos datos que ve la API)."""
    from ..db import consultar  # import diferido: el entrenamiento con la copia no necesita la base

    partidos = pd.DataFrame(consultar(f"SELECT {', '.join(COLUMNAS_PARTIDO)} FROM partidos"))
    equipos = pd.DataFrame(consultar("SELECT equipo_id, es_nba FROM equipos"))
    estadisticas = pd.DataFrame(consultar(
        f"SELECT partido_id, equipo_id, {', '.join(ESTADISTICAS)} FROM estadisticas_equipo_partido"))
    return tabla_canonica(partidos, equipos, estadisticas)
