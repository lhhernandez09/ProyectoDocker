"""Reentrenamiento desde la API: manual (POST /reentrenamiento) o automático por el monitoreo.

Cada intento exporta de la base una copia fija con corte de ayer, entrena el challenger con ella y
lo compara con el champion (app/ml/reentrenamiento.py). Si el challenger gana, la API lo carga y
recalcula las predicciones de inmediato. Corre en un hilo aparte, uno a la vez.

Disparador automático (reentrenamiento.automatico en params.yaml): después de cada ingesta, si el
monitoreo llega al estado mínimo (alerta) y el último intento tiene más de cada_dias días.
"""
import logging
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import monitoreo, predicciones
from .copia_fija import corte_por_omision, exportar
from .ml import datos
from .ml import monitoreo as mon
from .ml import reentrenamiento as ml
from .ml.servicio import SinModelo

log = logging.getLogger("reentrenamiento")

_candado = threading.Lock()
_estado: dict = {"en_curso": None, "ultimo": None, "error": None}


class ReentrenamientoEnCurso(Exception):
    """Ya hay un reentrenamiento ejecutándose."""


def estado() -> dict:
    return {"en_curso": _estado["en_curso"], "error": _estado["error"],
            "ultimo": ml.resumen_json(_estado["ultimo"]) if _estado["ultimo"] else None}


def ejecutar(disparador: str) -> dict:
    if not _candado.acquire(blocking=False):
        raise ReentrenamientoEnCurso("Ya hay un reentrenamiento en curso")
    try:
        _estado.update(en_curso={"disparador": disparador,
                                 "desde": datetime.now(timezone.utc)}, error=None)
        parametros = datos.cargar_parametros()
        corte = corte_por_omision()
        log.info("Reentrenamiento (%s): copia fija con corte %s", disparador, corte)
        with tempfile.TemporaryDirectory() as carpeta:
            exportar(corte, Path(carpeta), informar=log.debug)
            intento = ml.reentrenar(Path(carpeta), parametros, disparador=disparador)
        log.info("Reentrenamiento: %s. %s", intento["decision"], intento["motivo"])
        if intento["decision"] == "promovido":
            predicciones.cargar_modelo()
            predicciones.actualizar()
        _estado["ultimo"] = intento
        return intento
    except Exception as error:
        _estado["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        _estado["en_curso"] = None
        _candado.release()


def en_segundo_plano(disparador: str) -> None:
    """Lanza un reentrenamiento en un hilo. Falla con ReentrenamientoEnCurso si ya hay uno."""
    if predicciones.modelo_actual() is None:
        raise SinModelo("No hay modelo en producción contra el cual comparar")
    if _candado.locked():
        raise ReentrenamientoEnCurso("Ya hay un reentrenamiento en curso")

    def trabajo():
        try:
            ejecutar(disparador)
        except ReentrenamientoEnCurso:
            pass
        except Exception:
            log.exception("Falló el reentrenamiento")

    threading.Thread(target=trabajo, name="reentrenamiento", daemon=True).start()


def historial(limite: int = 10) -> list[dict]:
    """Últimos intentos registrados en MLflow."""
    from mlflow import MlflowClient

    cliente = MlflowClient()
    experimento = cliente.get_experiment_by_name(
        datos.cargar_parametros()["reentrenamiento"]["experimento"])
    if experimento is None:
        return []
    corridas = cliente.search_runs([experimento.experiment_id], max_results=limite,
                                   order_by=["attributes.start_time DESC"])
    return [{
        "run_id": c.info.run_id,
        "fecha": datetime.fromtimestamp(c.info.start_time / 1000, timezone.utc),
        "decision": c.data.tags.get("decision"),
        "motivo": c.data.tags.get("motivo"),
        "disparador": c.data.tags.get("disparador"),
        "datos_version": c.data.tags.get("datos.version"),
        "campeon_version": c.data.tags.get("campeon.version"),
        "challenger_version": c.data.tags.get("challenger.version") or None,
        "metricas": dict(c.data.metrics),
    } for c in corridas]


def revisar() -> None:
    """Disparador automático: se llama después de cada ingesta."""
    cfg = datos.cargar_parametros()["reentrenamiento"]["automatico"]
    if not cfg["activo"] or predicciones.modelo_actual() is None or _candado.locked():
        return
    nivel = monitoreo.reporte()["estado"]
    if mon.NIVELES.index(nivel) < mon.NIVELES.index(cfg["estado_minimo"]):
        return
    ultimos = historial(limite=1)
    if ultimos and datetime.now(timezone.utc) - ultimos[0]["fecha"] < timedelta(days=cfg["cada_dias"]):
        return
    log.info("El monitoreo está en %s: se lanza un reentrenamiento", nivel)
    en_segundo_plano(f"monitoreo ({nivel})")


def revisar_sin_fallar() -> None:
    try:
        revisar()
    except Exception:
        log.exception("No se pudo revisar si hace falta reentrenar")
