"""Pruebas del entrenamiento: métricas, protocolo de selección y registro en MLflow."""
import dataclasses
import math

import numpy as np
import pandas as pd
import pytest

from app.ml import entrenamiento as ent

CALIBRACION = {"intervalos": 10, "min_partidos": 50}


def _invertir_resultados(caracteristicas: pd.DataFrame, conjunto: str) -> pd.DataFrame:
    alterada = caracteristicas.copy()
    filas = (alterada["conjunto"] == conjunto) & alterada["completado"]
    alterada.loc[filas, "gana_local"] = 1 - alterada.loc[filas, "gana_local"]
    return alterada


# --- Métricas y criterios -------------------------------------------------------------------

def test_rejilla_de_candidatos(parametros):
    bloques = parametros["entrenamiento"]["candidatos"]
    esperado = sum(len(b["columnas"]) * math.prod(len(v) for v in b.get("hiperparametros", {}).values())
                   for b in bloques)
    nombres = [c.nombre for c in ent.candidatos(parametros)]
    assert len(nombres) == esperado and len(set(nombres)) == esperado
    assert "elo[elo]" in nombres


def test_metricas_de_una_probabilidad_constante():
    y = np.array([1, 0, 1, 1, 0, 1, 0, 1, 1, 0] * 10, dtype=float)  # el local gana 60%
    m = ent.metricas(y, np.full(len(y), 0.5), CALIBRACION)
    assert m["log_loss"] == pytest.approx(math.log(2))
    assert m["brier"] == pytest.approx(0.25)
    assert m["accuracy"] == pytest.approx(0.6)                    # 0.5 cuenta como "gana local"
    assert m["roc_auc"] == pytest.approx(0.5)
    assert m["calibracion_max_desviacion"] == pytest.approx(0.1)  # dice 50%, ocurre 60%


def test_calibracion_ignora_intervalos_con_pocos_partidos():
    # 100 partidos bien calibrados en 70% y 10 muy mal calibrados en 15%.
    y = np.r_[np.ones(70), np.zeros(30), np.ones(10)]
    p = np.r_[np.full(100, 0.7), np.full(10, 0.15)]
    assert ent.tabla_calibracion(y, p)["partidos"].tolist() == [10, 100]
    assert ent.metricas(y, p, CALIBRACION)["calibracion_max_desviacion"] == pytest.approx(0.0)


def test_criterios_de_exito(parametros):
    umbrales = parametros["entrenamiento"]["criterios"]
    bueno = {"log_loss": 0.60, "accuracy": 0.68, "calibracion_max_desviacion": 0.03}
    assert all(c["cumple"] for c in ent.criterios_exito(bueno, umbrales))
    malo = dict(bueno, accuracy=0.65)
    assert [c["criterio"] for c in ent.criterios_exito(malo, umbrales) if not c["cumple"]] == ["accuracy"]


# --- Protocolo de entrenamiento con la copia fija -------------------------------------------

def test_la_prueba_no_influye_en_el_modelo(prep, parametros, resultado):
    """Invertir TODOS los resultados de la temporada de prueba no cambia ni la selección ni el
    modelo final: la prueba solo se usa para medir."""
    otro = ent.entrenar(_invertir_resultados(prep.caracteristicas, "prueba"), parametros)
    columnas = ["candidato", "log_loss", "accuracy", "roc_auc"]
    pd.testing.assert_frame_equal(otro.seleccion[columnas], resultado.seleccion[columnas])
    X = resultado.datos_prueba[resultado.columnas]
    np.testing.assert_array_equal(otro.modelo.predict_proba(X), resultado.modelo.predict_proba(X))
    # Lo único que cambia es la medición en prueba.
    assert otro.metricas_prueba["log_loss"] > resultado.metricas_prueba["log_loss"]


def test_la_validacion_si_decide(prep, parametros, resultado):
    """Control de la prueba anterior: la validación sí cambia la selección."""
    otra = ent.seleccionar(_invertir_resultados(prep.caracteristicas, "validacion"), parametros)
    assert not np.allclose(otra.sort_values("candidato")["log_loss"],
                           resultado.seleccion.sort_values("candidato")["log_loss"])


def test_entrenamiento_reproducible(prep, parametros, resultado):
    otro = ent.entrenar(prep.caracteristicas, parametros)
    assert otro.elegido == resultado.elegido
    assert otro.metricas_prueba == resultado.metricas_prueba
    pd.testing.assert_frame_equal(otro.importancia, resultado.importancia)


def test_calidad_con_la_copia_fija(resultado):
    """Prueba de regresión: con la copia 2026-12-01 el modelo cumple los criterios de éxito y no
    es peor que el Elo solo. Si un cambio de código lo empeora, falla aquí."""
    assert resultado.cumple_criterios, resultado.criterios
    assert resultado.metricas_prueba["log_loss"] <= resultado.referencia_prueba["log_loss"]


def test_resultados_documentados(resultado):
    """Los números de docs/03 (sección 3.5) salen de este código con la copia fija. Si esta prueba
    falla, cambió el resultado: hay que revisar por qué y actualizar la documentación. La
    tolerancia cubre las diferencias de redondeo entre procesadores (amd64 en CI, arm64 en Mac)."""
    assert resultado.elegido.nombre == "regresion_logistica[diferencias](C=1.0)"
    m = resultado.metricas_prueba
    assert m["log_loss"] == pytest.approx(0.6000, abs=5e-4)
    assert m["accuracy"] == pytest.approx(0.684, abs=2e-3)
    assert resultado.referencia_prueba["log_loss"] == pytest.approx(0.6013, abs=5e-4)


# --- Registro en MLflow (en una carpeta temporal, sin servidor: fixture mlflow_local) ---------


def test_registro_y_promocion(mlflow_local, resultado, prep, parametros):
    from app.ml import registro

    nombre = parametros["entrenamiento"]["modelo_registrado"]
    assert registro.registrar(resultado, prep, parametros)["decision"] == "promovida a champion"
    # Ya hay campeón: la nueva versión se registra pero no lo reemplaza sin --promover.
    segunda = registro.registrar(resultado, prep, parametros)
    assert segunda["version"] == "2" and "la versión 1 ya es champion" in segunda["decision"]
    tercera = registro.registrar(resultado, prep, parametros, promover=True)
    assert tercera["version"] == "3" and tercera["decision"] == "promovida a champion"

    # El modelo que se descarga del registro predice exactamente lo mismo que el entrenado.
    cargado = mlflow_local.sklearn.load_model(f"models:/{nombre}@champion")
    X = resultado.datos_prueba[resultado.columnas]
    np.testing.assert_array_equal(cargado.predict_proba(X), resultado.modelo.predict_proba(X))


def test_no_se_promueve_si_no_cumple_criterios(mlflow_local, resultado, prep, parametros):
    from mlflow.exceptions import MlflowException

    from app.ml import registro

    malo = dataclasses.replace(resultado,
                               criterios=[dict(c, cumple=False) for c in resultado.criterios])
    salida = registro.registrar(malo, prep, parametros, promover=True)
    assert "no cumple" in salida["decision"]
    cliente = mlflow_local.MlflowClient()
    nombre = parametros["entrenamiento"]["modelo_registrado"]
    assert cliente.get_model_version(nombre, salida["version"]).tags["criterios_exito"] == "no cumple"
    with pytest.raises(MlflowException):
        cliente.get_model_version_by_alias(nombre, registro.ALIAS_CAMPEON)
