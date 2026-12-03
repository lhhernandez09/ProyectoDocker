"""Pruebas del modelo en producción: carga desde MLflow, predicción y API."""
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.ml import registro
from app.ml.entrenamiento import entradas
from app.ml.servicio import SinModelo, cargar_campeon, predecir


def test_sin_campeon_no_hay_modelo(mlflow_local, parametros):
    with pytest.raises(SinModelo, match="no tiene un modelo champion"):
        cargar_campeon(parametros["entrenamiento"]["modelo_registrado"])


def test_el_modelo_servido_es_el_entrenado(mlflow_local, resultado, prep, parametros):
    """Paridad entrenamiento-servicio: el champion descargado de MLflow espera las mismas
    columnas y da las mismas probabilidades que el modelo recién entrenado, en todos los
    partidos de la copia fija (también los no jugados, con valores faltantes)."""
    registro.registrar(resultado, prep, parametros)
    servido = cargar_campeon(parametros["entrenamiento"]["modelo_registrado"])
    assert servido.version == 1
    assert servido.columnas == resultado.columnas
    assert servido.metricas_prueba == pytest.approx(resultado.metricas_prueba)
    assert servido.etiquetas["datos.version"] == prep.version_datos

    prediccion = predecir(servido, prep.caracteristicas)
    esperado = resultado.modelo.predict_proba(entradas(prep.caracteristicas,
                                                       resultado.columnas))[:, 1]
    np.testing.assert_array_equal(prediccion["prob_local"].to_numpy(), esperado)
    assert prediccion["prob_local"].between(0, 1).all()


def test_las_entradas_guardadas_son_json_valido(mlflow_local, resultado, prep, parametros):
    """Lo que se guarda en la bitácora de predicciones: las columnas del modelo, sin NaN."""
    registro.registrar(resultado, prep, parametros)
    servido = cargar_campeon(parametros["entrenamiento"]["modelo_registrado"])
    prediccion = predecir(servido, prep.caracteristicas)
    entradas_guardadas = prediccion["entradas"].tolist()
    assert all(list(fila) == servido.columnas for fila in entradas_guardadas)
    valores = [v for fila in entradas_guardadas for v in fila.values()]
    assert None in valores  # primer partido de cada temporada: sin promedios
    assert not any(isinstance(v, float) and math.isnan(v) for v in valores)


def test_api_sin_modelo_responde():
    """La API arranca y responde aunque todavía no haya modelo (primer arranque)."""
    from app.main import app
    respuesta = TestClient(app).get("/modelo")  # sin "with": no abre la base de datos
    assert respuesta.status_code == 200
    assert respuesta.json()["estado"] == "sin_modelo"
