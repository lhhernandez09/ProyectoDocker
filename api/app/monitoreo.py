"""Monitoreo del modelo en producción con los datos de PostgreSQL y reportes en MLflow.

- reporte(): calcula (o devuelve de caché) el reporte del modelo cargado. Lo usan el endpoint
  /monitoreo y el dashboard.
- registrar(): guarda el reporte como una corrida del experimento de monitoreo en MLflow, con sus
  métricas, tablas y gráficas. La API lo hace sola una vez al día (registrar_si_corresponde),
  después de una ingesta; también se puede lanzar con scripts/monitorear.py.

Los cálculos están en app/ml/monitoreo.py.
"""
import json
import logging
import math
import tempfile
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import predicciones
from .db import consultar, consultar_uno
from .ml import datos, preparacion
from .ml import monitoreo as mon
from .ml.servicio import SinModelo

log = logging.getLogger("monitoreo")

PREDICCIONES = """
SELECT pr.partido_id, pr.prob_local, pr.origen, pr.entradas, p.fecha,
       CASE WHEN p.completado THEN (p.puntos_local > p.puntos_visitante)::int END AS y
FROM predicciones pr
JOIN partidos p ON p.partido_id = pr.partido_id
WHERE pr.modelo_nombre = %(nombre)s AND pr.modelo_version = %(version)s
  AND (p.temporada > %(fin_prueba)s OR p.fecha > %(corte)s)
"""

TERMINADOS_SIN_PREDICCION = """
SELECT COUNT(*) AS n
FROM partidos p
JOIN equipos l ON l.equipo_id = p.equipo_local_id
JOIN equipos v ON v.equipo_id = p.equipo_visitante_id
WHERE p.completado AND (p.temporada > %(fin_prueba)s OR p.fecha > %(corte)s)
  AND p.tipo_temporada = ANY(%(tipos)s) AND l.es_nba AND v.es_nba
  AND NOT EXISTS (SELECT 1 FROM predicciones pr
                  WHERE pr.partido_id = p.partido_id AND pr.modelo_nombre = %(nombre)s
                    AND pr.modelo_version = %(version)s)
"""

_candado = threading.Lock()
_cache: dict = {"clave": None, "reporte": None}


def _configuracion(parametros: dict) -> dict:
    return {**parametros["monitoreo"],
            "log_loss_maximo": parametros["entrenamiento"]["criterios"]["log_loss_max"]}


def calcular() -> dict:
    modelo = predicciones.modelo_actual()
    if modelo is None:
        raise SinModelo("No hay modelo cargado")
    parametros = datos.cargar_parametros()
    cfg = _configuracion(parametros)
    # La división temporal es la del entrenamiento del modelo, no la de params.yaml actual.
    division = {k: json.loads(modelo.parametros[f"division.{k}"])
                for k in ("entrenamiento", "validacion", "prueba")}
    fin_prueba = division["prueba"][1]
    # Producción = partidos que el modelo no vio al entrenar ni al evaluarse: los de temporadas
    # posteriores a la de prueba y los posteriores al corte de sus datos. Para un challenger
    # promovido a mitad de temporada, la temporada en curso fue su prueba: cuentan los partidos
    # después del corte. Los modelos sin la etiqueta datos.corte solo usan la temporada.
    corte = modelo.etiquetas.get("datos.corte") or None
    ventana = {"nombre": modelo.nombre, "version": modelo.version, "fin_prueba": fin_prueba,
               "corte": corte or "9999-12-31"}

    filas = consultar(PREDICCIONES, ventana)
    produccion = pd.DataFrame([
        {**f["entradas"], "partido_id": f["partido_id"], "prob_local": f["prob_local"],
         "origen": f["origen"], "fecha": f["fecha"], "y": f["y"]} for f in filas
    ], columns=[*modelo.columnas, "partido_id", "prob_local", "origen", "fecha", "y"])
    produccion[modelo.columnas] = produccion[modelo.columnas].astype(float)
    produccion["y"] = produccion["y"].astype(float)

    # Referencia: temporadas de entrenamiento + validación, mismo tramo de la temporada.
    caracteristicas = preparacion.desde_bd(parametros).caracteristicas
    caracteristicas["dia"] = mon.dia_de_temporada(caracteristicas)
    dias = caracteristicas.loc[caracteristicas["partido_id"].isin(produccion["partido_id"]), "dia"]
    desde, hasta = (int(dias.min()), int(dias.max())) if len(dias) else (0, 0)
    referencia = caracteristicas[
        caracteristicas["completado"]
        & caracteristicas["temporada"].between(division["entrenamiento"][0],
                                               division["validacion"][1])
        & caracteristicas["dia"].between(desde, hasta)
    ]

    ingesta = consultar_uno("SELECT MAX(finalizada_en) AS en FROM ingestas "
                            "WHERE estado = 'completada'")
    horas = ((datetime.now(timezone.utc) - ingesta["en"]).total_seconds() / 3600
             if ingesta and ingesta["en"] else None)
    sin_prediccion = consultar_uno(TERMINADOS_SIN_PREDICCION, {
        **ventana, "tipos": parametros["datos"]["tipos_temporada"]})["n"]

    reporte = mon.evaluar(produccion, referencia, modelo.columnas, modelo.metricas_prueba,
                          horas, sin_prediccion, cfg)
    reporte.update({
        "generado_en": datetime.now(timezone.utc),
        "modelo": {"nombre": modelo.nombre, "version": modelo.version, "run_id": modelo.run_id,
                   "datos_version": modelo.etiquetas.get("datos.version")},
        "tramo": {"dias_desde": desde, "dias_hasta": hasta,
                  "temporadas_referencia": [division["entrenamiento"][0],
                                            division["validacion"][1]],
                  "partidos_referencia": len(referencia), "partidos_produccion": len(produccion),
                  "temporada_produccion_desde": fin_prueba + 1, "corte_datos": corte,
                  "produccion_desde": produccion["fecha"].min() if len(produccion) else None},
        "umbrales": cfg,
    })
    return reporte


def reporte() -> dict:
    """Reporte en caché: se recalcula cuando cambian las predicciones o el modelo."""
    estado = predicciones.estado()
    clave = (estado["modelo"] and estado["modelo"]["version"],
             (estado["ultima_actualizacion"] or {}).get("en"),
             datetime.now(timezone.utc).strftime("%Y-%m-%d %H"))  # y al menos cada hora
    with _candado:
        if _cache["clave"] != clave:
            _cache.update(reporte=calcular(), clave=clave)
        return _cache["reporte"]


# --- Conversión a JSON ---------------------------------------------------------------------

def a_json(valor):
    """DataFrames a listas de diccionarios, NaN/infinito a None y tipos de numpy a Python."""
    if isinstance(valor, pd.DataFrame):
        return a_json(valor.to_dict(orient="records"))
    if isinstance(valor, dict):
        return {str(k): a_json(v) for k, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [a_json(v) for v in valor]
    if isinstance(valor, (np.integer,)):
        return int(valor)
    if isinstance(valor, (float, np.floating)):
        return None if math.isnan(valor) or math.isinf(valor) else float(valor)
    if isinstance(valor, (pd.Timestamp, datetime, date)):
        return valor.isoformat()
    if isinstance(valor, np.bool_):
        return bool(valor)
    return valor


# --- Registro en MLflow --------------------------------------------------------------------

NIVEL_NUMERICO = {"ok": 0, "advertencia": 1, "alerta": 2}


def _graficas(rep: dict, carpeta: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    umbrales = rep["umbrales"]
    deriva = rep["deriva"].sort_values("psi")
    colores = deriva["nivel"].map({"ok": "#2a78d6", "advertencia": "#fbb315", "alerta": "#dc3c3d"})
    figura, ejes = plt.subplots(figsize=(7, 5.5))
    ejes.barh(deriva["columna"], deriva["psi"], color=colores)
    for nombre, limite in umbrales["deriva_psi"].items():
        ejes.axvline(limite, color="0.45", linewidth=1)
        ejes.annotate(f"{nombre} {limite}", (limite, 1), xycoords=("data", "axes fraction"),
                      xytext=(3, -12), textcoords="offset points", fontsize=8, color="0.3")
    ejes.set(xlabel="PSI (producción vs mismo tramo de las temporadas de entrenamiento)",
             title=f"Deriva de las entradas, días {rep['tramo']['dias_desde']} a "
                   f"{rep['tramo']['dias_hasta']} de la temporada")
    figura.tight_layout()
    figura.savefig(carpeta / "deriva.png", dpi=110)
    plt.close(figura)

    semanas = rep["semanas"]
    if not semanas.empty:
        figura, ejes = plt.subplots(figsize=(7, 4))
        ejes.plot(semanas["semana"], semanas["log_loss"], marker="o", color="#2a78d6",
                  label="producción, por semana")
        referencia = rep["rendimiento"]["prueba"]["log_loss"]
        ejes.axhline(referencia, color="0.3", linewidth=1, label=f"prueba ({referencia:.3f})")
        ejes.axhline(referencia + umbrales["rendimiento"]["alerta"], color="#dc3c3d",
                     linewidth=1, label="alerta (sobre el acumulado)")
        ejes.set(ylabel="Log loss", title="Rendimiento semanal del modelo")
        ejes.legend()
        figura.autofmt_xdate()
        figura.tight_layout()
        figura.savefig(carpeta / "rendimiento.png", dpi=110)
        plt.close(figura)


def registrar(rep: dict, disparador: str) -> str:
    import mlflow

    mlflow.set_experiment(rep["umbrales"]["experimento"])
    produccion = rep["rendimiento"]["produccion"]
    calib = rep["calibracion"]
    metricas = {
        "produccion_partidos": produccion["partidos"],
        "produccion_log_loss": produccion.get("log_loss"),
        "produccion_accuracy": produccion.get("accuracy"),
        "produccion_brier": produccion.get("brier"),
        "prueba_log_loss": rep["rendimiento"]["prueba"]["log_loss"],
        "calibracion_z": calib.get("z"),
        "victorias_local": calib.get("victorias_local"),
        "prob_local_media": calib.get("prob_local_media"),
        "psi_max": float(rep["deriva"]["psi"].max()),
        "columnas_con_deriva": int((rep["deriva"]["nivel"] != "ok").sum()),
        **{f"nivel_{c['chequeo']}": NIVEL_NUMERICO[c["nivel"]] for c in rep["chequeos"]},
        **{f"psi_{f.columna}": f.psi for f in rep["deriva"].itertuples()},
    }
    metricas = {k: float(v) for k, v in metricas.items()
                if v is not None and not (isinstance(v, float) and math.isnan(v))}
    fecha = rep["generado_en"].strftime("%Y-%m-%d %H:%M")
    with mlflow.start_run(run_name=f"monitoreo {fecha} UTC") as corrida:
        mlflow.set_tags({"modelo.nombre": rep["modelo"]["nombre"],
                         "modelo.version": rep["modelo"]["version"],
                         "modelo.run_id": rep["modelo"]["run_id"],
                         "estado": rep["estado"], "disparador": disparador})
        mlflow.log_metrics(metricas)
        with tempfile.TemporaryDirectory() as carpeta:
            carpeta = Path(carpeta)
            (carpeta / "reporte.json").write_text(
                json.dumps(a_json(rep), indent=2, ensure_ascii=False))
            rep["deriva"].to_csv(carpeta / "deriva.csv", index=False, float_format="%.6f")
            rep["semanas"].to_csv(carpeta / "semanas.csv", index=False, float_format="%.6f")
            _graficas(rep, carpeta)
            mlflow.log_artifacts(str(carpeta))
    log.info("Reporte de monitoreo registrado en MLflow: estado %s, corrida %s",
             rep["estado"], corrida.info.run_id)
    return corrida.info.run_id


def registrar_si_corresponde() -> str | None:
    """Registra un reporte si el último del experimento tiene más de monitoreo.cada_horas."""
    if predicciones.modelo_actual() is None:
        return None
    from mlflow import MlflowClient

    cfg = datos.cargar_parametros()["monitoreo"]
    cliente = MlflowClient()
    experimento = cliente.get_experiment_by_name(cfg["experimento"])
    ultimas = (cliente.search_runs([experimento.experiment_id], max_results=1,
                                   order_by=["attributes.start_time DESC"])
               if experimento else [])
    if ultimas:
        inicio = datetime.fromtimestamp(ultimas[0].info.start_time / 1000, timezone.utc)
        if datetime.now(timezone.utc) - inicio < timedelta(hours=cfg["cada_horas"]):
            return None
    return registrar(reporte(), "automatico")


def registrar_si_corresponde_sin_fallar() -> None:
    try:
        registrar_si_corresponde()
    except Exception:
        log.exception("No se pudo registrar el reporte de monitoreo")
