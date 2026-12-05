"""Reentrenamiento: un challenger entrenado con datos más recientes contra el champion.

Protocolo (docs/06-reentrenamiento.md):

1. Datos: una copia fija con un corte (la de data/snapshot o una exportada de la base). Se archiva
   completa en MLflow con el challenger, así que el entrenamiento se puede repetir.
2. División del challenger: la del champion recorrida hasta la temporada en curso P:
       entrenamiento [primera_temporada, P-2], validación [P-1], prueba [P]
   Los candidatos se entrenan y se elige uno igual que en la etapa 3 (entrenamiento.entrenar).
3. Comparación: el champion y el challenger predicen los MISMOS partidos terminados de P, con las
   mismas características. Ninguno de los dos los vio al entrenar.
4. Promoción: el challenger reemplaza al champion solo si, en esos partidos,
     - su log loss es menor que el del champion (menos reentrenamiento.promocion.mejora_minima),
     - con 95% de confianza no es peor por más de promocion.margen_no_inferioridad (límite
       superior del intervalo de la diferencia pareada),
     - su log loss es menor que el de la probabilidad constante (criterio de éxito de la etapa 1) y
     - su calibración global no da alerta (|z| < promocion.calibracion_z_max).
   Con una temporada a medias la diferencia casi nunca es significativa. La regla no pide que el
   challenger sea mejor con certeza: pide que no sea peor con certeza y que su estimación sea
   mejor. Es razonable porque usa datos más recientes.
5. MLflow guarda el challenger como versión nueva del modelo (alias "challenger") y el intento como
   corrida del experimento de reentrenamiento: decisión, motivo y comparación partido por partido.
   Los intentos que no entrenan (sin temporada nueva o con pocos partidos) también se registran.
"""
import copy
import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import datos, preparacion
from . import monitoreo as mon
from .entrenamiento import OBJETIVO, entradas, entrenar
from .registro import ALIAS_CAMPEON, ALIAS_RETADOR, campeon_actual
from .servicio import cargar_campeon

CONJUNTOS = ("entrenamiento", "validacion", "prueba")


# --- División y comparación ------------------------------------------------------------------

def temporada_en_curso(caracteristicas: pd.DataFrame) -> int:
    """Última temporada con partidos terminados."""
    return int(caracteristicas.loc[caracteristicas["completado"], "temporada"].max())


def division_challenger(division_campeon: dict, temporada: int, primera: int) -> dict | None:
    """División del challenger, o None si el champion ya fue evaluado con esa temporada."""
    if division_campeon["prueba"][1] >= temporada:
        return None
    return {"entrenamiento": [primera, temporada - 2],
            "validacion": [temporada - 1, temporada - 1],
            "prueba": [temporada, temporada]}


def con_division(parametros: dict, division: dict) -> dict:
    nuevos = copy.deepcopy(parametros)
    nuevos["division"] = division
    return nuevos


def etiquetar(caracteristicas: pd.DataFrame, parametros: dict) -> pd.DataFrame:
    """Vuelve a asignar el conjunto (entrenamiento, validación, prueba) con otra división."""
    etiquetadas = caracteristicas.copy()
    etiquetadas["conjunto"] = etiquetadas["temporada"].map(
        lambda temporada: preparacion.conjunto(temporada, parametros))
    return etiquetadas


def comparar(campeon, challenger, partidos: pd.DataFrame) -> dict:
    """Champion vs challenger en los mismos partidos terminados.

    campeon y challenger: objetos con .modelo y .columnas (cada uno con sus propias entradas).
    Diferencia = log loss del challenger menos log loss del champion, partido por partido: si es
    negativa, el challenger es mejor. Su error estándar sale de las diferencias pareadas.
    """
    y = partidos[OBJETIVO].astype(float).to_numpy()
    prob = {nombre: modelo.modelo.predict_proba(entradas(partidos, modelo.columnas))[:, 1]
            for nombre, modelo in (("campeon", campeon), ("challenger", challenger))}
    tabla = pd.DataFrame({
        "partido_id": partidos["partido_id"].to_numpy(),
        "fecha": pd.to_datetime(partidos["fecha"]).to_numpy(),
        "gana_local": y,
        "prob_campeon": prob["campeon"],
        "prob_challenger": prob["challenger"],
        "perdida_campeon": mon.perdida_log(y, prob["campeon"]),
        "perdida_challenger": mon.perdida_log(y, prob["challenger"]),
    })
    diferencia = tabla["perdida_challenger"] - tabla["perdida_campeon"]
    n = len(tabla)
    error = float(diferencia.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    media = float(diferencia.mean()) if n else float("nan")
    resumen = {nombre: {**mon.rendimiento(y, p), "z": mon.calibracion_global(y, p).get("z")}
               for nombre, p in prob.items()}
    return {
        "partidos": n,
        "campeon": resumen["campeon"],
        "challenger": resumen["challenger"],
        "diferencia_log_loss": media,
        "error_estandar": error,
        "ic95": [media - 1.96 * error, media + 1.96 * error],
        "tabla": tabla,
    }


def decidir(comparacion: dict, cfg: dict, log_loss_max: float) -> tuple[bool, str]:
    """Regla de promoción. Devuelve (promover, motivo)."""
    promocion = cfg["promocion"]
    retador, campeon = comparacion["challenger"], comparacion["campeon"]
    n = comparacion["partidos"]
    fallas = []
    if not retador["log_loss"] < campeon["log_loss"] - promocion["mejora_minima_log_loss"]:
        fallas.append(f"su log loss ({retador['log_loss']:.4f}) no mejora al del champion "
                      f"({campeon['log_loss']:.4f})")
    if not comparacion["ic95"][1] < promocion["margen_no_inferioridad"]:
        fallas.append(f"podría ser peor que el champion por más de "
                      f"{promocion['margen_no_inferioridad']} (IC 95% hasta "
                      f"{comparacion['ic95'][1]:+.4f})")
    if not retador["log_loss"] < log_loss_max:
        fallas.append(f"su log loss ({retador['log_loss']:.4f}) no mejora a la probabilidad "
                      f"constante ({log_loss_max})")
    if abs(retador["z"]) >= promocion["calibracion_z_max"]:
        fallas.append(f"descalibrado (z = {retador['z']:.2f})")
    if fallas:
        return False, f"No se promueve en {n} partidos: " + "; ".join(fallas)
    return True, (f"Se promueve: log loss {retador['log_loss']:.4f} contra "
                  f"{campeon['log_loss']:.4f} del champion en {n} partidos")


# --- Alias del registro de modelos ---------------------------------------------------------------

def promover(nombre: str, version: str | int, motivo: str, cliente=None) -> str | None:
    """Mueve el alias champion a la versión y deja constancia en las etiquetas de las versiones.

    Sirve para promover un challenger y para regresar a una versión anterior. Devuelve la versión
    que era champion (o None).
    """
    from mlflow import MlflowClient

    cliente = cliente or MlflowClient()
    version = str(version)
    anterior = campeon_actual(nombre, cliente)
    ahora = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cliente.set_registered_model_alias(nombre, ALIAS_CAMPEON, version)
    cliente.set_model_version_tag(nombre, version, "champion.desde", ahora)
    cliente.set_model_version_tag(nombre, version, "champion.motivo", motivo)
    # str(): según el almacén, MLflow da la versión como texto o como entero.
    previa = str(anterior.version) if anterior is not None else None
    if previa is not None and previa != version:
        cliente.set_model_version_tag(nombre, previa, "champion.hasta", ahora)
    if ALIAS_RETADOR in (cliente.get_model_version(nombre, version).aliases or []):
        cliente.delete_registered_model_alias(nombre, ALIAS_RETADOR)
    return previa


# --- Flujo completo ------------------------------------------------------------------------------

def reentrenar(directorio: Path, parametros: dict, disparador: str = "manual",
               registrar: bool = True, permitir_promocion: bool = True) -> dict:
    """Entrena un challenger con la copia fija de `directorio`, lo compara con el champion y, si
    gana, lo promueve. Devuelve un resumen del intento (decision: promovido, no_promovido,
    pospuesto o sin_temporadas_nuevas)."""
    cfg = parametros["reentrenamiento"]
    nombre = parametros["entrenamiento"]["modelo_registrado"]
    tabla, manifiesto = datos.cargar_snapshot(directorio)
    prep = preparacion.preparar(tabla, parametros, manifiesto["version"])
    campeon = cargar_campeon(nombre)
    division_campeon = {k: json.loads(campeon.parametros[f"division.{k}"]) for k in CONJUNTOS}
    temporada = temporada_en_curso(prep.caracteristicas)

    intento = {
        "disparador": disparador, "datos_version": prep.version_datos,
        "datos_corte": manifiesto["corte"], "temporada": temporada,
        "campeon_version": campeon.version, "division_campeon": division_campeon,
        "division_challenger": None, "challenger_version": None, "comparacion": None,
    }
    division = division_challenger(division_campeon, temporada, cfg["primera_temporada"])
    if division is None:
        intento.update(decision="sin_temporadas_nuevas",
                       motivo=f"El champion ya se evaluó con la temporada {temporada}: no hay "
                              "una temporada nueva para entrenar")
        return _registrar_intento(intento, cfg, registrar)

    parametros_challenger = con_division(parametros, division)
    caracteristicas = etiquetar(prep.caracteristicas, parametros_challenger)
    partidos = caracteristicas[caracteristicas["completado"]
                               & (caracteristicas["conjunto"] == "prueba")]
    intento["division_challenger"] = division
    if len(partidos) < cfg["min_partidos_comparacion"]:
        intento.update(decision="pospuesto",
                       motivo=f"Solo {len(partidos)} partidos terminados de la temporada "
                              f"{temporada}; se compara a partir de {cfg['min_partidos_comparacion']}")
        return _registrar_intento(intento, cfg, registrar)

    resultado = entrenar(caracteristicas, parametros_challenger)
    retador = SimpleNamespace(modelo=resultado.modelo, columnas=resultado.columnas)
    comparacion = comparar(campeon, retador, partidos)
    promueve, motivo = decidir(comparacion, cfg,
                               parametros["entrenamiento"]["criterios"]["log_loss_max"])
    intento.update(comparacion=comparacion, challenger_elegido=resultado.elegido.nombre,
                   decision="promovido" if promueve else "no_promovido", motivo=motivo)
    if not permitir_promocion and promueve:
        intento.update(decision="no_promovido",
                       motivo=motivo + " (promoción desactivada en este intento)")
    if not registrar:
        return intento

    from mlflow import MlflowClient

    from . import registro

    # El challenger: una versión nueva del modelo, con la copia de datos archivada.
    parametros_challenger["datos"]["snapshot"] = f"artefacto datos/ (copia {prep.version_datos})"
    registrado = registro.registrar(
        resultado, preparacion.Preparacion(caracteristicas, prep.reporte, prep.version_datos),
        parametros_challenger, rol="challenger", directorio_datos=Path(directorio),
        etiquetas={"campeon.version": str(campeon.version), "reentrenamiento.disparador": disparador},
        decidir_alias=False)
    cliente = MlflowClient()
    cliente.set_registered_model_alias(nombre, ALIAS_RETADOR, registrado["version"])
    cliente.set_model_version_tag(nombre, registrado["version"], "comparacion",
                                  intento["decision"])
    intento.update(challenger_version=int(registrado["version"]),
                   challenger_run_id=registrado["run_id"])
    if intento["decision"] == "promovido":
        promover(nombre, registrado["version"], motivo, cliente)
    return _registrar_intento(intento, cfg, registrar)


def _grafica_semanal(comparacion: dict, carpeta: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tabla = comparacion["tabla"]
    figura, ejes = plt.subplots(figsize=(7, 4))
    for rol, etiqueta, color in (("campeon", "champion", "#2a78d6"),
                                 ("challenger", "challenger", "#eb6834")):
        semanas = mon.por_semana(tabla["fecha"], tabla["gana_local"], tabla[f"prob_{rol}"])
        ejes.plot(semanas["semana"], semanas["log_loss"], marker="o", color=color,
                  label=f"{etiqueta}: {comparacion[rol]['log_loss']:.4f} en total")
    ejes.set(ylabel="Log loss", title=f"Champion vs challenger en los mismos "
                                      f"{comparacion['partidos']} partidos")
    ejes.legend()
    figura.autofmt_xdate()
    figura.tight_layout()
    figura.savefig(carpeta / "comparacion_semanal.png", dpi=110)
    plt.close(figura)


def resumen_json(intento: dict) -> dict:
    """El intento sin la tabla partido por partido (para JSON y para la API)."""
    salida = {k: v for k, v in intento.items() if k != "comparacion"}
    if intento.get("comparacion"):
        salida["comparacion"] = {k: v for k, v in intento["comparacion"].items() if k != "tabla"}
    return salida


def _registrar_intento(intento: dict, cfg: dict, registrar: bool) -> dict:
    """Corrida del experimento de reentrenamiento: una por intento, entrene o no."""
    intento["registrado_en"] = datetime.now(timezone.utc)
    if not registrar:
        return intento
    import mlflow

    mlflow.set_experiment(cfg["experimento"])
    nombre = f"reentrenamiento {intento['registrado_en']:%Y-%m-%d %H:%M} UTC"
    with mlflow.start_run(run_name=nombre) as corrida:
        mlflow.set_tags({
            "decision": intento["decision"], "motivo": intento["motivo"],
            "disparador": intento["disparador"], "datos.version": intento["datos_version"],
            "campeon.version": str(intento["campeon_version"]),
            "challenger.version": str(intento["challenger_version"] or ""),
            "challenger.run_id": intento.get("challenger_run_id", ""),
        })
        parametros = {"temporada": intento["temporada"], "datos.corte": intento["datos_corte"],
                      "min_partidos_comparacion": cfg["min_partidos_comparacion"],
                      **{f"promocion.{k}": v for k, v in cfg["promocion"].items()},
                      **{f"division.campeon.{k}": json.dumps(v)
                         for k, v in intento["division_campeon"].items()}}
        if intento["division_challenger"]:
            parametros.update({f"division.challenger.{k}": json.dumps(v)
                               for k, v in intento["division_challenger"].items()})
        mlflow.log_params(parametros)
        comparacion = intento.get("comparacion")
        if comparacion:
            metricas = {"partidos": comparacion["partidos"],
                        "diferencia_log_loss": comparacion["diferencia_log_loss"],
                        "diferencia_error_estandar": comparacion["error_estandar"],
                        "diferencia_ic95_inferior": comparacion["ic95"][0],
                        "diferencia_ic95_superior": comparacion["ic95"][1],
                        "promovido": float(intento["decision"] == "promovido")}
            for rol in ("campeon", "challenger"):
                for clave in ("log_loss", "accuracy", "brier", "z"):
                    metricas[f"{rol}_{clave}"] = comparacion[rol][clave]
            mlflow.log_metrics({k: float(v) for k, v in metricas.items()
                                if v is not None and not np.isnan(v)})
            with tempfile.TemporaryDirectory() as carpeta:
                carpeta = Path(carpeta)
                comparacion["tabla"].to_csv(carpeta / "comparacion_partidos.csv", index=False,
                                            float_format="%.6f")
                _grafica_semanal(comparacion, carpeta)
                mlflow.log_artifacts(str(carpeta))
        mlflow.log_dict(json.loads(json.dumps(resumen_json(intento), default=str)),
                        "intento.json")
    intento["run_id"] = corrida.info.run_id
    intento["experimento_id"] = corrida.info.experiment_id
    return intento
