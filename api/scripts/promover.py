"""Mueve el alias champion a una versión del modelo: promoción manual o reversión (rollback).

Ejemplos (desde la carpeta del proyecto):
  docker compose exec api python -m scripts.promover 1 --motivo "reversión: la versión 2 falla"
  docker compose exec api python -m scripts.promover 2

La versión anterior y la nueva quedan marcadas en MLflow (etiquetas champion.hasta,
champion.desde y champion.motivo) y la API carga la versión nueva.
"""
import argparse
import sys

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from app.ml import datos
from app.ml.reentrenamiento import promover
from scripts.reentrenar import recargar_api


def main() -> int:
    parser = argparse.ArgumentParser(description="Mueve el alias champion a otra versión")
    parser.add_argument("version", type=int, help="Versión del modelo registrado")
    parser.add_argument("--motivo", default="promoción manual",
                        help="Por qué se cambia (queda en la etiqueta champion.motivo)")
    argumentos = parser.parse_args()
    nombre = datos.cargar_parametros()["entrenamiento"]["modelo_registrado"]
    try:
        MlflowClient().get_model_version(nombre, str(argumentos.version))
    except MlflowException:
        print(f"{nombre} no tiene una versión {argumentos.version}", file=sys.stderr)
        return 1
    anterior = promover(nombre, argumentos.version, argumentos.motivo)
    print(f"{nombre}: champion pasa de la versión {anterior or '—'} a la {argumentos.version} "
          f"({argumentos.motivo}).")
    recargar_api()
    return 0


if __name__ == "__main__":
    sys.exit(main())
