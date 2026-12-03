"""Datos de prueba compartidos: partidos sintéticos y la copia fija real (si está montada)."""
from pathlib import Path

import pandas as pd
import pytest

from app.ml import datos

COLUMNAS_STATS = ["partido_id", "equipo_id", *datos.ESTADISTICAS]


@pytest.fixture(scope="session")
def parametros() -> dict:
    return datos.cargar_parametros()


@pytest.fixture(scope="session")
def snapshot(parametros):
    """Tabla canónica de la copia fija (data/snapshot montada en /datos/snapshot)."""
    directorio = Path(parametros["datos"]["snapshot"])
    if not (directorio / "SHA256SUMS").exists():
        pytest.skip(f"No hay copia fija en {directorio}")
    return datos.cargar_snapshot(directorio)


def hacer_tabla(partidos: list[dict]) -> pd.DataFrame:
    """Tabla canónica a partir de partidos escritos a mano.

    Cada partido: fecha, local, visita y, si se jugó, pl/pv (puntos). Opcionales: id, temporada,
    tipo, completado, neutral, hora.
    """
    filas, stats = [], []
    for numero, p in enumerate(partidos, start=1):
        completado = p.get("completado", True)
        fila = {
            "partido_id": p.get("id", numero), "temporada": p.get("temporada", 2024),
            "tipo_temporada": p.get("tipo", 2), "fecha": p["fecha"],
            "inicio": pd.Timestamp(f"{p['fecha']} {p.get('hora', '23:00')}", tz="UTC"),
            "tipo_partido": "STD", "completado": completado,
            "sitio_neutral": p.get("neutral", False),
            "equipo_local_id": p["local"], "equipo_visitante_id": p["visita"],
            "puntos_local": p.get("pl"), "puntos_visitante": p.get("pv"),
        }
        filas.append(fila)
        if completado:
            for equipo in (p["local"], p["visita"]):
                stats.append({"partido_id": fila["partido_id"], "equipo_id": equipo,
                              "rebotes": 45, "asistencias": 25,
                              "tiros_campo_anotados": 40, "tiros_campo_intentados": 88,
                              "triples_anotados": 12, "triples_intentados": 34,
                              "tiros_libres_anotados": 15, "tiros_libres_intentados": 20})
    equipos = {p["local"] for p in partidos} | {p["visita"] for p in partidos}
    return datos.tabla_canonica(
        pd.DataFrame(filas),
        pd.DataFrame({"equipo_id": sorted(equipos), "es_nba": True}),
        pd.DataFrame(stats, columns=COLUMNAS_STATS),
    )
