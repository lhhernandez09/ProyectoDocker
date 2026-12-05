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
import json
import sys
from datetime import date
from pathlib import Path

from app.copia_fija import exportar
from app.ml.datos import sha256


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
        exportar(argumentos.corte, argumentos.salida)
        return 0
    return verificar(argumentos.entrada)


if __name__ == "__main__":
    sys.exit(main())
