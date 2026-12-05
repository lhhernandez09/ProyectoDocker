"""Reentrenamiento champion/challenger (etapa 6, docs/06-reentrenamiento.md).

Ejemplos (desde la carpeta del proyecto):
  docker compose exec api python -m scripts.reentrenar
  docker compose exec api python -m scripts.reentrenar --sin-registro
  docker compose exec api python -m scripts.reentrenar --copia /datos/snapshot --sin-registro
  docker compose exec api python -m scripts.reentrenar --corte 2026-12-02 --sin-promover

Sin --copia, exporta de la base una copia fija con un corte (por omisión, ayer en la hora del Este
de EE. UU.). Entrena el challenger con ella y lo compara con el champion en los mismos partidos de
la temporada en curso. Si gana, lo promueve. La copia queda archivada en MLflow, en la corrida del
challenger (artefacto datos/), para poder repetir el entrenamiento con --copia.
"""
import argparse
import sys
import tempfile
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd

from app.copia_fija import corte_por_omision, exportar
from app.ml import datos
from app.ml.reentrenamiento import reentrenar
from app.ml.servicio import SinModelo
from app.ml.validacion import DatosInvalidos

URL_MLFLOW = "http://localhost:5001"
URL_API = "http://localhost:8000"


def rango(division: dict, conjunto: str) -> str:
    desde, hasta = division[conjunto]
    return str(desde) if desde == hasta else f"{desde}-{hasta}"


def texto_division(division: dict, prueba: str = "prueba") -> str:
    return (f"entrenamiento {rango(division, 'entrenamiento')} · validación "
            f"{rango(division, 'validacion')} · {prueba} {rango(division, 'prueba')}")


def reporte(intento: dict) -> None:
    print(f"Datos: copia {intento['datos_version']} (corte {intento['datos_corte']}) | "
          f"temporada en curso: {intento['temporada']}")
    print(f"Champion:   versión {intento['campeon_version']}, "
          f"{texto_division(intento['division_campeon'])}")
    if intento["division_challenger"]:
        print(f"Challenger: {texto_division(intento['division_challenger'], 'comparación')}")
    comparacion = intento.get("comparacion")
    if comparacion:
        print(f"Elegido:    {intento['challenger_elegido']}")
        print(f"\nEn los mismos {comparacion['partidos']} partidos terminados de la temporada "
              f"{intento['temporada']}:")
        tabla = pd.DataFrame({"champion": comparacion["campeon"],
                              "challenger": comparacion["challenger"]})
        print(tabla.loc[["log_loss", "accuracy", "brier", "z"]].round(4).to_string())
        inferior, superior = comparacion["ic95"]
        print(f"Diferencia de log loss (challenger − champion): "
              f"{comparacion['diferencia_log_loss']:+.4f} ± {comparacion['error_estandar']:.4f} "
              f"(IC 95%: {inferior:+.4f} a {superior:+.4f})")
    print(f"\nDecisión: {intento['decision'].upper().replace('_', ' ')}. {intento['motivo']}")


def recargar_api() -> None:
    """Si el script corre junto a la API, le pide cargar el champion nuevo."""
    try:
        peticion = urllib.request.Request(f"{URL_API}/modelo/recargar", method="POST")
        urllib.request.urlopen(peticion, timeout=120).read()
        print("La API cargó el champion nuevo y recalculó las predicciones.")
    except OSError:
        print("No se pudo avisar a la API: lo cargará después de la siguiente sincronización "
              f"o con POST {URL_API}/modelo/recargar.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Entrena un challenger y lo compara con el champion")
    parser.add_argument("--copia", type=Path,
                        help="Copia fija ya exportada (por ejemplo /datos/snapshot)")
    parser.add_argument("--corte", type=date.fromisoformat,
                        help="Corte de la copia que se exporta de la base (AAAA-MM-DD)")
    parser.add_argument("--sin-registro", action="store_true",
                        help="Solo entrena y compara, sin escribir en MLflow")
    parser.add_argument("--sin-promover", action="store_true",
                        help="Registra el challenger pero no cambia el champion aunque gane")
    argumentos = parser.parse_args()
    parametros = datos.cargar_parametros()
    opciones = {"disparador": "manual", "registrar": not argumentos.sin_registro,
                "permitir_promocion": not argumentos.sin_promover}

    try:
        if argumentos.copia:
            intento = reentrenar(argumentos.copia, parametros, **opciones)
        else:
            with tempfile.TemporaryDirectory() as carpeta:
                corte = argumentos.corte or corte_por_omision()
                print(f"Exportando de la base la copia fija con corte {corte}:")
                exportar(corte, Path(carpeta))
                print()
                intento = reentrenar(Path(carpeta), parametros, **opciones)
    except (SinModelo, DatosInvalidos, datos.CopiaAlterada) as error:
        print(error, file=sys.stderr)
        return 1

    reporte(intento)
    if argumentos.sin_registro:
        print("\nSin registro en MLflow (--sin-registro).")
        return 0
    print(f"\nMLflow: {URL_MLFLOW}/#/experiments/{intento['experimento_id']}/runs/{intento['run_id']}")
    if intento["challenger_version"]:
        print(f"  challenger: modelo {parametros['entrenamiento']['modelo_registrado']} "
              f"versión {intento['challenger_version']}")
    if intento["decision"] == "promovido":
        recargar_api()
    return 0


if __name__ == "__main__":
    sys.exit(main())
