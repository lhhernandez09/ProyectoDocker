"""Reporte de monitoreo del modelo en producción.

Ejemplos (desde la carpeta del proyecto):
  docker compose exec api python -m scripts.monitorear
  docker compose exec api python -m scripts.monitorear --registrar

Compara las predicciones guardadas de la temporada en producción con la evaluación del modelo
(rendimiento y calibración) y sus entradas con las del entrenamiento (deriva). Con --registrar,
el reporte queda como corrida en MLflow (experimento nba-gana-local-monitoreo).
Sale con código 0 si el estado es "ok", 1 si es "advertencia" y 2 si es "alerta".
"""
import argparse
import sys

import pandas as pd

from app import monitoreo, predicciones
from app.db import pool

MARCAS = {"ok": "OK         ", "advertencia": "ADVERTENCIA", "alerta": "ALERTA     "}
URL_MLFLOW = "http://localhost:5001"


def main() -> int:
    parser = argparse.ArgumentParser(description="Reporte de monitoreo del modelo")
    parser.add_argument("--registrar", action="store_true", help="Guarda el reporte en MLflow")
    argumentos = parser.parse_args()

    pool.open(wait=True, timeout=30)
    modelo = predicciones.cargar_modelo()
    rep = monitoreo.calcular()

    tramo = rep["tramo"]
    print(f"Modelo {modelo.nombre} versión {modelo.version} | estado general: "
          f"{rep['estado'].upper()}")
    print(f"Producción: {tramo['partidos_produccion']} predicciones desde la temporada "
          f"{tramo['temporada_produccion_desde']} | referencia: {tramo['partidos_referencia']} "
          f"partidos de {tramo['temporadas_referencia'][0]}-{tramo['temporadas_referencia'][1]}, "
          f"días {tramo['dias_desde']} a {tramo['dias_hasta']} de la temporada\n")
    for chequeo in rep["chequeos"]:
        print(f"  [{MARCAS[chequeo['nivel']]}] {chequeo['chequeo']:<12} {chequeo['detalle']}")

    pd.set_option("display.width", 140)
    print("\nDeriva por columna (PSI):")
    columnas = ["columna", "psi", "nivel", "media_referencia", "media_produccion",
                "desviacion_referencia", "desviacion_produccion", "faltantes_produccion"]
    print(rep["deriva"][columnas].round(3).to_string(index=False))
    if not rep["semanas"].empty:
        print("\nRendimiento por semana:")
        print(rep["semanas"].round(3).to_string(index=False))

    if argumentos.registrar:
        import mlflow
        run_id = monitoreo.registrar(rep, "manual")
        experimento = mlflow.get_run(run_id).info.experiment_id
        print(f"\nRegistrado en MLflow: {URL_MLFLOW}/#/experiments/{experimento}/runs/{run_id}")
    return {"ok": 0, "advertencia": 1, "alerta": 2}[rep["estado"]]


if __name__ == "__main__":
    sys.exit(main())
