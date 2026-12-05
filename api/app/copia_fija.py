"""Exportación determinista de la copia fija de los datos desde PostgreSQL.

Los mismos datos producen exactamente los mismos bytes: filas ordenadas por llave primaria, fechas
en UTC y gzip sin fecha ni nombre de archivo. La usan scripts/snapshot.py (copia versionada en
data/snapshot) y el reentrenamiento (copia archivada en MLflow con cada challenger).
"""
import gzip
import json
from datetime import date
from pathlib import Path

import psycopg

from . import config
from .ml.datos import sha256

FUENTE = "ESPN, API pública no oficial (site.web.api.espn.com)"

# (tabla, consulta). Solo partidos con fecha <= corte y sus tablas hijas.
TABLAS = [
    ("tipos_temporada", "SELECT * FROM tipos_temporada ORDER BY tipo_id"),
    ("conferencias", "SELECT * FROM conferencias ORDER BY conferencia_id"),
    ("divisiones", "SELECT * FROM divisiones ORDER BY division_id"),
    ("equipos", "SELECT * FROM equipos ORDER BY equipo_id"),
    ("partidos",
     "SELECT * FROM partidos WHERE fecha <= %(corte)s ORDER BY partido_id"),
    ("estadisticas_equipo_partido",
     """SELECT s.* FROM estadisticas_equipo_partido s
        JOIN partidos p USING (partido_id)
        WHERE p.fecha <= %(corte)s
        ORDER BY s.partido_id, s.equipo_id"""),
    ("puntos_periodo",
     """SELECT t.* FROM puntos_periodo t
        JOIN partidos p USING (partido_id)
        WHERE p.fecha <= %(corte)s
        ORDER BY t.partido_id, t.equipo_id, t.periodo"""),
]


def conectar() -> psycopg.Connection:
    conexion = psycopg.connect(config.dsn())
    conexion.execute("SET TimeZone TO 'UTC'")
    conexion.execute("SET DateStyle TO 'ISO, YMD'")
    return conexion


def exportar(corte: date, salida: Path, informar=print) -> dict:
    """Exporta los partidos con fecha <= corte y devuelve el manifiesto."""
    salida.mkdir(parents=True, exist_ok=True)
    tablas = {}
    with conectar() as conexion:
        for tabla, consulta in TABLAS:
            archivo = salida / f"{tabla}.csv.gz"
            parametros = {"corte": corte} if "%(corte)s" in consulta else None
            with archivo.open("wb") as destino, \
                    gzip.GzipFile(filename="", mode="wb", fileobj=destino, mtime=0) as gz, \
                    conexion.cursor() as cursor:
                with cursor.copy(f"COPY ({consulta}) TO STDOUT WITH (FORMAT csv, HEADER)",
                                 parametros) as copia:
                    for bloque in copia:
                        gz.write(bloque)
            filas = conexion.execute(f"SELECT COUNT(*) FROM ({consulta}) q",
                                     parametros).fetchone()[0]
            tablas[tabla] = {"archivo": archivo.name, "filas": filas, "sha256": sha256(archivo)}
            informar(f"  {archivo.name:<36} {filas:>7} filas")

        temporadas = {
            str(t): {"partidos": n, "completados": c, "desde": str(d), "hasta": str(h)}
            for t, n, c, d, h in conexion.execute(
                """SELECT temporada, COUNT(*), COUNT(*) FILTER (WHERE completado),
                          MIN(fecha), MAX(fecha)
                   FROM partidos WHERE fecha <= %(corte)s
                   GROUP BY temporada ORDER BY temporada""",
                {"corte": corte},
            )
        }

    sumas = "".join(f"{datos['sha256']}  {datos['archivo']}\n"
                    for datos in sorted(tablas.values(), key=lambda d: d["archivo"]))
    (salida / "SHA256SUMS").write_text(sumas)
    manifiesto = {
        "version": corte.isoformat(),
        "corte": corte.isoformat(),
        "fuente": FUENTE,
        "descripcion": "Partidos de la NBA con fecha (calendario de EE. UU.) menor o igual "
                       "al corte, con box score por equipo y puntos por periodo.",
        "temporadas": temporadas,
        "tablas": tablas,
    }
    (salida / "MANIFEST.json").write_text(
        json.dumps(manifiesto, ensure_ascii=False, indent=2) + "\n")
    informar(f"Copia fija {corte} exportada en {salida}")
    return manifiesto


def corte_por_omision() -> date:
    """Ayer en la hora del Este de EE. UU.: los partidos de ese día ya terminaron."""
    from datetime import datetime, timedelta
    from zoneinfo import ZoneInfo

    return (datetime.now(ZoneInfo("America/New_York")) - timedelta(days=1)).date()
