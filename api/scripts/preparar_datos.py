"""Prepara los datos para el modelo y muestra el reporte de validación y de características.

Ejemplos (desde la carpeta del proyecto):
  docker compose exec api python -m scripts.preparar_datos
  docker compose exec api python -m scripts.preparar_datos --origen bd
  docker compose exec api python -m scripts.preparar_datos --paridad

--paridad calcula las características desde la copia fija y desde la base de datos y comprueba
que coincidan en todos los partidos hasta la fecha de corte: el modelo verá en producción
exactamente lo mismo que vio al entrenar.
"""
import argparse
import sys

import numpy as np
import pandas as pd

from app.ml import datos, preparacion
from app.ml.caracteristicas import columnas_modelo
from app.ml.validacion import DatosInvalidos


def reporte(prep: preparacion.Preparacion) -> None:
    c = prep.caracteristicas
    print(f"Datos: {prep.version_datos}")
    print(prep.reporte.resumen())
    print("\nPartidos por conjunto:")
    print(c.groupby("conjunto").agg(partidos=("partido_id", "size"),
                                    completados=("completado", "sum"),
                                    desde=("fecha", "min"), hasta=("fecha", "max")).to_string())

    print("\nValores faltantes en las características (% de partidos):")
    faltantes = (c[columnas_modelo()].isna().mean() * 100).round(2)
    print(faltantes[faltantes > 0].to_string() if (faltantes > 0).any() else "  ninguno")

    jugados = c[c["completado"]]
    p = jugados["elo_prob_local"].clip(1e-6, 1 - 1e-6)
    y = jugados["gana_local"]
    chequeo = pd.DataFrame({
        "acierto": ((p >= 0.5) == (y == 1)),
        "log_loss": -(y * np.log(p) + (1 - y) * np.log(1 - p)),
    }).groupby(jugados["conjunto"]).mean().round(3)
    print("\nChequeo rápido: solo el rating Elo (el modelo debe mejorarlo):")
    print(chequeo.to_string())


def paridad(parametros: dict) -> int:
    desde_copia = preparacion.desde_snapshot(parametros)
    desde_bd = preparacion.desde_bd(parametros)
    _, manifiesto = datos.cargar_snapshot(parametros["datos"]["snapshot"])
    corte = pd.Timestamp(manifiesto["corte"])

    a = desde_copia.caracteristicas.set_index("partido_id")
    b = desde_bd.caracteristicas.set_index("partido_id")
    comunes = a.index[a["fecha"] <= corte].intersection(b.index)
    faltan = a.index[a["fecha"] <= corte].difference(b.index)
    distintas = ~np.isclose(a.loc[comunes, columnas_modelo()].astype(float),
                            b.loc[comunes, columnas_modelo()].astype(float), equal_nan=True)
    partidos_distintos = int(distintas.any(axis=1).sum())
    print(f"Copia fija {manifiesto['version']} vs base de datos, partidos hasta {corte.date()}:")
    print(f"  comparados: {len(comunes):,} | sin equivalente en la base: {len(faltan)}"
          f" | con alguna característica distinta: {partidos_distintos}")
    correcto = partidos_distintos == 0 and len(faltan) == 0
    print("  PARIDAD OK" if correcto else "  HAY DIFERENCIAS")
    return 0 if correcto else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Valida los datos y construye las características")
    parser.add_argument("--origen", choices=["snapshot", "bd"], default="snapshot")
    parser.add_argument("--paridad", action="store_true",
                        help="Compara las características de la copia fija y de la base")
    parser.add_argument("--salida", help="Ruta de un CSV donde guardar las características")
    argumentos = parser.parse_args()
    parametros = datos.cargar_parametros()

    if argumentos.paridad or argumentos.origen == "bd":
        from app.db import pool
        pool.open(wait=True, timeout=30)
    try:
        if argumentos.paridad:
            return paridad(parametros)
        prep = (preparacion.desde_snapshot(parametros) if argumentos.origen == "snapshot"
                else preparacion.desde_bd(parametros))
    except DatosInvalidos as error:
        print(error, file=sys.stderr)
        return 1
    reporte(prep)
    if argumentos.salida:
        prep.caracteristicas.to_csv(argumentos.salida, index=False)
        print(f"\nCaracterísticas guardadas en {argumentos.salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
