"""Copia fija (snapshot) de los datos, para reproducir el proyecto sin depender de ESPN.

Exporta las tablas de datos a CSV comprimidos con gzip, junto con:
  - SHA256SUMS:    huella SHA-256 de cada archivo (formato estándar de sha256sum).
  - MANIFEST.json: fecha de corte, filas por tabla y resumen por temporada.

La exportación es determinista: los mismos datos producen exactamente los mismos bytes
(filas ordenadas por llave primaria, fechas en UTC y gzip sin fecha ni nombre de archivo).
Una base nueva carga la copia al iniciar (db/init/03-snapshot.sh) tras verificar SHA256SUMS.

Ejemplos (desde la carpeta del proyecto):
  docker compose run --rm --no-deps --user "$(id -u):$(id -g)" \\
      -v "$PWD/data/snapshot:/salida" api \\
      python -m scripts.snapshot exportar --corte 2026-12-01 --salida /salida

  docker compose run --rm --no-deps -v "$PWD/data/snapshot:/entrada:ro" api \\
      python -m scripts.snapshot verificar --entrada /entrada
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
from datetime import date
from pathlib import Path

import psycopg

from app import config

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


def sha256(ruta: Path) -> str:
    huella = hashlib.sha256()
    with ruta.open("rb") as archivo:
        for bloque in iter(lambda: archivo.read(1 << 20), b""):
            huella.update(bloque)
    return huella.hexdigest()


def conectar() -> psycopg.Connection:
    conexion = psycopg.connect(config.dsn())
    conexion.execute("SET TimeZone TO 'UTC'")
    conexion.execute("SET DateStyle TO 'ISO, YMD'")
    return conexion


def exportar(corte: date, salida: Path) -> int:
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
            print(f"  {archivo.name:<36} {filas:>7} filas")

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
    print(f"Copia fija {corte} exportada en {salida}")
    return 0


def verificar(entrada: Path) -> int:
    """Comprueba huellas SHA-256 y número de filas contra SHA256SUMS y MANIFEST.json."""
    manifiesto = json.loads((entrada / "MANIFEST.json").read_text())
    sumas = dict(reversed(linea.split("  ", 1))
                 for linea in (entrada / "SHA256SUMS").read_text().splitlines())
    errores = 0
    for tabla, datos in manifiesto["tablas"].items():
        archivo = entrada / datos["archivo"]
        huella = sha256(archivo)
        with gzip.open(archivo, "rt", newline="") as texto:
            filas = sum(1 for _ in csv.reader(texto)) - 1  # sin el encabezado
        correcto = huella == datos["sha256"] == sumas.get(datos["archivo"]) \
            and filas == datos["filas"]
        errores += not correcto
        print(f"  {'OK   ' if correcto else 'ERROR'} {datos['archivo']:<36} {filas:>7} filas")
    print("Copia fija íntegra" if not errores else f"{errores} archivo(s) no coinciden")
    return 1 if errores else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Exporta o verifica la copia fija de los datos")
    comandos = parser.add_subparsers(dest="comando", required=True)
    exp = comandos.add_parser("exportar", help="Exporta las tablas a CSV comprimidos")
    exp.add_argument("--corte", type=date.fromisoformat, required=True,
                     help="Última fecha incluida (AAAA-MM-DD)")
    exp.add_argument("--salida", type=Path, default=Path("/salida"))
    ver = comandos.add_parser("verificar", help="Verifica huellas y filas de una copia")
    ver.add_argument("--entrada", type=Path, default=Path("/entrada"))
    argumentos = parser.parse_args()

    if argumentos.comando == "exportar":
        return exportar(argumentos.corte, argumentos.salida)
    return verificar(argumentos.entrada)


if __name__ == "__main__":
    sys.exit(main())
