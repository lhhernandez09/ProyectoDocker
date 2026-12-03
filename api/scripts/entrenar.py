"""Entrena, evalúa y registra el modelo en MLflow a partir de la copia fija de los datos.

Ejemplos (desde la carpeta del proyecto):
  docker compose exec api python -m scripts.entrenar
  docker compose exec api python -m scripts.entrenar --sin-registro
  docker compose exec api python -m scripts.entrenar --promover
  python -m scripts.entrenar --si-falta-campeon   (servicio "entrenamiento" de compose.yaml)

Mismos datos (data/snapshot) + mismos parámetros (api/params.yaml) + mismo código = mismo modelo
y mismas métricas. Los resultados quedan en MLflow: http://localhost:5001
"""
import argparse
import sys

import pandas as pd

from app.ml import datos, preparacion
from app.ml.entrenamiento import Resultado, entrenar
from app.ml.validacion import DatosInvalidos

# Dirección de MLflow desde tu computadora (dentro de Docker es http://mlflow:5000).
URL_MLFLOW = "http://localhost:5001"
METRICAS = ["log_loss", "brier", "accuracy", "roc_auc", "calibracion_max_desviacion"]


def reporte(resultado: Resultado, version_datos: str) -> None:
    pd.set_option("display.width", 140)
    n = resultado.partidos
    print(f"Datos: copia fija {version_datos} | partidos jugados: entrenamiento "
          f"{n['entrenamiento']:,} | validación {n['validacion']:,} | prueba {n['prueba']:,}")

    print("\nCandidatos, medidos en validación (ordenados por log loss):")
    tabla = resultado.seleccion.set_index("candidato")[METRICAS].round(4)
    print(tabla.to_string())

    print(f"\nElegido: {resultado.elegido.nombre} ({len(resultado.columnas)} columnas)")
    print("Reentrenado con entrenamiento + validación y evaluado una vez en prueba:")
    comparacion = pd.DataFrame({"modelo": resultado.metricas_prueba,
                                "solo Elo": resultado.referencia_prueba,
                                "ajuste (ent+val)": resultado.metricas_ajuste}).loc[METRICAS]
    print(comparacion.round(4).to_string())

    print("\nCriterios de éxito en prueba (docs/01, sección 1.5):")
    for c in resultado.criterios:
        marca = "OK  " if c["cumple"] else "FALLA"
        print(f"  [{marca}] {c['descripcion']}: {c['valor']:.4f} (umbral {c['umbral']})")

    print("\nColumnas más importantes (aumento del log loss en prueba al revolverlas):")
    print(resultado.importancia.head(8).round(4).to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser(description="Entrena y registra el modelo")
    parser.add_argument("--sin-registro", action="store_true",
                        help="Solo entrena y muestra resultados, sin registrar en MLflow")
    parser.add_argument("--promover", action="store_true",
                        help="Promueve el modelo a champion aunque ya exista uno "
                             "(solo si cumple los criterios de éxito)")
    parser.add_argument("--si-falta-campeon", action="store_true",
                        help="Solo entrena si MLflow no tiene un modelo champion (primer arranque)")
    argumentos = parser.parse_args()
    parametros = datos.cargar_parametros()

    if argumentos.si_falta_campeon:
        from app.ml.registro import ALIAS_CAMPEON, campeon_actual
        nombre = parametros["entrenamiento"]["modelo_registrado"]
        actual = campeon_actual(nombre)
        if actual is not None:
            print(f"MLflow ya tiene {nombre} versión {actual.version} como {ALIAS_CAMPEON}: "
                  "no hace falta entrenar.")
            return 0
        print(f"MLflow no tiene un modelo {ALIAS_CAMPEON} de {nombre}: se entrena ahora.\n")

    try:
        prep = preparacion.desde_snapshot(parametros)
    except (DatosInvalidos, datos.CopiaAlterada) as error:
        print(error, file=sys.stderr)
        return 1
    resultado = entrenar(prep.caracteristicas, parametros)
    reporte(resultado, prep.version_datos)

    if argumentos.sin_registro:
        print("\nSin registro en MLflow (--sin-registro).")
        return 0

    from app.ml.registro import registrar
    salida = registrar(resultado, prep, parametros, promover=argumentos.promover)
    print(f"\nMLflow: modelo {salida['modelo']} versión {salida['version']}: {salida['decision']}")
    print(f"  corrida: {URL_MLFLOW}/#/experiments/{salida['experimento_id']}/runs/{salida['run_id']}")
    print(f"  modelos: {URL_MLFLOW}/#/models/{salida['modelo']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
