"""Pruebas del monitoreo: PSI, chequeos y escenarios simulados sobre la temporada de prueba."""
import math
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from app import monitoreo as servicio_monitoreo
from app.ml import entrenamiento
from app.ml import monitoreo as mon

GENERADOR = np.random.default_rng(42)


# --- PSI ------------------------------------------------------------------------------------

def test_psi_misma_distribucion_es_casi_cero():
    ref = pd.Series(GENERADOR.normal(0, 1, 5000))
    assert mon.psi(ref, ref) == pytest.approx(0, abs=1e-12)
    otra_muestra = pd.Series(GENERADOR.normal(0, 1, 5000))
    assert mon.psi(ref, otra_muestra) < 0.02


@pytest.mark.parametrize("desplazamiento, nivel", [(0.1, "ok"), (0.4, "advertencia"),
                                                    (1.0, "alerta")])
def test_psi_crece_con_el_desplazamiento(desplazamiento, nivel):
    ref = pd.Series(GENERADOR.normal(0, 1, 5000))
    prod = pd.Series(GENERADOR.normal(desplazamiento, 1, 2000))
    assert mon.nivel(mon.psi(ref, prod), 0.1, 0.25) == nivel


def test_psi_categorias_valores_nuevos_y_faltantes():
    ref = pd.Series([0.0] * 90 + [1.0] * 10)
    assert mon.psi(ref, ref.copy()) == pytest.approx(0, abs=1e-12)
    # Un valor que la referencia nunca tuvo tiene su propio intervalo: no se pierde.
    assert mon.psi(ref, pd.Series([0.0] * 70 + [1.0] * 10 + [2.0] * 20)) > 0.25
    # Los faltantes también: producción sin datos donde la referencia sí los tenía.
    con_faltantes = pd.Series([0.0] * 60 + [1.0] * 10 + [np.nan] * 30)
    assert mon.psi(ref, con_faltantes) > 0.25


def test_psi_sin_datos_no_alerta():
    valor = mon.psi(pd.Series([1.0, 2.0]), pd.Series([], dtype=float))
    assert math.isnan(valor)
    assert mon.nivel(valor, 0.1, 0.25) == "ok"


def test_niveles():
    assert [mon.nivel(v, 0.1, 0.25) for v in (0.05, 0.1, 0.2, 0.25, 0.9)] == \
        ["ok", "advertencia", "advertencia", "alerta", "alerta"]
    assert mon.peor(["ok", "alerta", "advertencia"]) == "alerta"
    assert mon.peor([]) == "ok"


# --- Calibración y tabla semanal ----------------------------------------------------------------

def test_calibracion_global():
    p = np.full(1000, 0.6)
    calibrado = (GENERADOR.random(1000) < p).astype(float)
    assert abs(mon.calibracion_global(calibrado, p)["z"]) < 3
    # El local gana 50% cuando el modelo espera 60%: z muy negativo.
    resultado = mon.calibracion_global(np.tile([1.0, 0.0], 500), p)
    assert resultado["victorias_local"] == 0.5
    assert resultado["z"] < -6


def test_por_semana_agrupa_por_semana_que_inicia_en_lunes():
    # Índices como los de un DataFrame filtrado: no deben desalinear fechas y resultados.
    indice = [7, 3, 11, 20]
    fechas = pd.Series([date(2026, 11, 2), date(2026, 11, 8), date(2026, 11, 9),
                        date(2026, 11, 10)], index=indice)
    y = pd.Series([1.0, 0.0, 1.0, 1.0], index=indice)
    p = pd.Series([0.7, 0.4, 0.2, 0.9], index=indice)
    tabla = mon.por_semana(fechas, y, p)
    assert tabla["semana"].dt.date.tolist() == [date(2026, 11, 2), date(2026, 11, 9)]
    assert tabla["partidos"].tolist() == [2, 2]
    assert tabla["accuracy"].tolist() == [1.0, 0.5]
    assert tabla["victorias_local"].tolist() == [0.5, 1.0]


# --- Escenarios sobre la temporada de prueba real ----------------------------------------------

@pytest.fixture(scope="module")
def escenario(prep, resultado, parametros):
    """La temporada de prueba (2025-26) vista como si fuera producción, con su referencia."""
    caracteristicas = prep.caracteristicas.copy()
    caracteristicas["dia"] = mon.dia_de_temporada(caracteristicas)
    produccion = caracteristicas[(caracteristicas["conjunto"] == "prueba")
                                 & caracteristicas["completado"]].copy()
    produccion["prob_local"] = resultado.modelo.predict_proba(
        entrenamiento.entradas(produccion, resultado.columnas))[:, 1]
    produccion["y"] = produccion[entrenamiento.OBJETIVO].astype(float)
    produccion["origen"] = "retroactiva"
    division = parametros["division"]
    referencia = caracteristicas[
        caracteristicas["completado"]
        & caracteristicas["temporada"].between(division["entrenamiento"][0],
                                               division["validacion"][1])]
    cfg = {**parametros["monitoreo"],
           "log_loss_maximo": parametros["entrenamiento"]["criterios"]["log_loss_max"]}
    return produccion, referencia, resultado.columnas, resultado.metricas_prueba, cfg


def evaluar(escenario, produccion=None, horas=1.0, sin_prediccion=0):
    base, referencia, columnas, metricas, cfg = escenario
    produccion = base if produccion is None else produccion
    return mon.evaluar(produccion, referencia, columnas, metricas, horas, sin_prediccion, cfg)


def nivel_de(reporte, chequeo):
    return next(c["nivel"] for c in reporte["chequeos"] if c["chequeo"] == chequeo)


def test_temporada_de_prueba_sin_alertas(escenario):
    """Con los mismos partidos de la evaluación, el monitoreo reproduce las métricas de prueba
    y no encuentra nada que reportar."""
    reporte = evaluar(escenario)
    assert reporte["estado"] == "ok"
    assert reporte["rendimiento"]["produccion"]["log_loss"] == \
        pytest.approx(escenario[3]["log_loss"], abs=1e-6)
    assert reporte["rendimiento"]["produccion"]["accuracy"] == \
        pytest.approx(escenario[3]["accuracy"])
    assert reporte["semanas"]["partidos"].sum() == len(escenario[0])


def test_deriva_simulada_en_una_entrada(escenario):
    """Si el Elo de producción se desplaza 100 puntos, la deriva lo detecta en esa columna."""
    produccion = escenario[0].copy()
    produccion["dif_elo"] += 100
    reporte = evaluar(escenario, produccion)
    deriva = reporte["deriva"]
    assert deriva.iloc[0]["columna"] == "dif_elo"
    assert deriva.iloc[0]["nivel"] == "alerta"
    assert (deriva["nivel"] != "ok").sum() == 1
    assert nivel_de(reporte, "deriva") == "alerta"
    assert reporte["estado"] == "alerta"


def test_resultados_al_azar_degradan_el_rendimiento(escenario):
    """Si los resultados dejan de relacionarse con las entradas, el log loss sube por encima
    del de la probabilidad constante y el rendimiento pasa a alerta."""
    produccion = escenario[0].copy()
    produccion["y"] = GENERADOR.permutation(produccion["y"].to_numpy())
    reporte = evaluar(escenario, produccion)
    assert nivel_de(reporte, "rendimiento") == "alerta"
    assert "no mejora a la probabilidad constante" in reporte["chequeos"][0]["detalle"]


def test_menos_victorias_locales_descalibran(escenario):
    """La localía pierde fuerza: 1 de cada 5 victorias locales se vuelve derrota."""
    produccion = escenario[0].copy()
    victorias = produccion.index[produccion["y"] == 1]
    produccion.loc[victorias[::5], "y"] = 0.0
    reporte = evaluar(escenario, produccion)
    assert reporte["calibracion"]["z"] < -3
    assert nivel_de(reporte, "calibracion") == "alerta"


def test_con_pocos_partidos_no_se_juzga(escenario):
    produccion = escenario[0].head(50).copy()
    produccion["y"] = 1 - produccion["y"]
    reporte = evaluar(escenario, produccion)
    assert nivel_de(reporte, "rendimiento") == "ok"
    assert nivel_de(reporte, "calibracion") == "ok"
    assert "Solo 50 partidos" in reporte["chequeos"][0]["detalle"]
    # Con 50 predicciones el PSI es ruido: se calcula, pero no se juzga.
    assert nivel_de(reporte, "deriva") == "ok"
    assert (reporte["deriva"]["nivel"] == "ok").all()


@pytest.mark.parametrize("horas, sin_prediccion, frescura, cobertura", [
    (1.0, 0, "ok", "ok"),
    (10.0, 0, "alerta", "ok"),
    (None, 0, "alerta", "ok"),
    (1.0, 3, "ok", "advertencia"),
])
def test_frescura_y_cobertura(escenario, horas, sin_prediccion, frescura, cobertura):
    reporte = evaluar(escenario, horas=horas, sin_prediccion=sin_prediccion)
    assert nivel_de(reporte, "frescura") == frescura
    assert nivel_de(reporte, "cobertura") == cobertura


# --- Reporte: JSON y registro en MLflow ----------------------------------------------------------

def reporte_completo(escenario):
    reporte = evaluar(escenario)
    reporte.update({
        "generado_en": datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc),
        "modelo": {"nombre": "nba-gana-local", "version": 1, "run_id": "abc",
                   "datos_version": "prueba"},
        "tramo": {"dias_desde": 0, "dias_hasta": 250},
        "umbrales": escenario[4],
    })
    return reporte


def test_reporte_en_json(escenario):
    import json
    reporte = reporte_completo(escenario)
    reporte["rendimiento"]["produccion"]["error_estandar_log_loss"] = float("nan")
    convertido = servicio_monitoreo.a_json(reporte)
    texto = json.dumps(convertido, allow_nan=False)  # falla si quedara algún NaN
    assert convertido["rendimiento"]["produccion"]["error_estandar_log_loss"] is None
    assert len(convertido["deriva"]) == len(escenario[2])
    assert convertido["semanas"][0]["semana"].startswith("2025-10")
    assert '"estado": "ok"' in texto


def test_registro_en_mlflow(mlflow_local, escenario):
    reporte = reporte_completo(escenario)
    run_id = servicio_monitoreo.registrar(reporte, "prueba")
    corrida = mlflow_local.get_run(run_id)
    assert corrida.data.tags["estado"] == "ok"
    assert corrida.data.tags["disparador"] == "prueba"
    assert corrida.data.metrics["nivel_deriva"] == 0
    assert corrida.data.metrics["produccion_partidos"] == len(escenario[0])
    assert {f"psi_{c}" for c in escenario[2]} <= set(corrida.data.metrics)
    artefactos = {a.path for a in mlflow_local.MlflowClient().list_artifacts(run_id)}
    assert artefactos == {"reporte.json", "deriva.csv", "semanas.csv", "deriva.png",
                          "rendimiento.png"}


def test_api_monitoreo_sin_modelo():
    """Sin modelo cargado, /monitoreo responde 503 con el motivo en lugar de fallar."""
    from fastapi.testclient import TestClient
    from app.main import app
    respuesta = TestClient(app).get("/monitoreo")  # sin "with": no abre la base de datos
    assert respuesta.status_code == 503
    assert "No hay modelo" in respuesta.json()["detail"]
