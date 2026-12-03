"""Modelo en producción: se descarga del registro de MLflow (alias champion) y predice.

Las características se calculan con el mismo código que en el entrenamiento
(preparacion.desde_bd usa construir_caracteristicas), y las columnas de entrada salen de la firma
registrada con el modelo: si el modelo y el código no coinciden, la predicción falla en lugar de
dar un resultado equivocado.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from .entrenamiento import entradas
from .registro import ALIAS_CAMPEON, campeon_actual


class SinModelo(Exception):
    """MLflow no tiene un modelo champion o no responde."""


@dataclass
class ModeloEnProduccion:
    modelo: object
    nombre: str
    version: int
    run_id: str
    columnas: list[str]
    descripcion: str
    metricas_prueba: dict
    etiquetas: dict
    parametros: dict                # parámetros de la corrida de entrenamiento (params.yaml aplanado)
    cargado_en: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def resumen(self) -> dict:
        return {
            "nombre": self.nombre, "version": self.version, "alias": ALIAS_CAMPEON,
            "run_id": self.run_id, "descripcion": self.descripcion,
            "elegido": self.etiquetas.get("modelo.elegido"),
            "datos_version": self.etiquetas.get("datos.version"),
            "codigo_sha256": self.etiquetas.get("codigo.sha256"),
            "git_commit": self.etiquetas.get("git.commit"),
            "columnas": self.columnas, "metricas_prueba": self.metricas_prueba,
            "cargado_en": self.cargado_en,
        }


def cargar_campeon(nombre: str) -> ModeloEnProduccion:
    cliente = MlflowClient()
    try:
        version = campeon_actual(nombre, cliente)
    except Exception as error:  # MLflow caído o sin red
        raise SinModelo(f"No se pudo consultar MLflow: {error}") from error
    if version is None:
        raise SinModelo(f"MLflow no tiene un modelo {ALIAS_CAMPEON} de {nombre}")

    uri = f"models:/{nombre}/{version.version}"
    modelo = mlflow.sklearn.load_model(uri)
    firma = mlflow.models.get_model_info(uri).signature
    corrida = cliente.get_run(version.run_id)
    return ModeloEnProduccion(
        modelo=modelo,
        nombre=nombre,
        version=int(version.version),
        run_id=version.run_id,
        columnas=firma.inputs.input_names(),
        descripcion=version.description or "",
        metricas_prueba={clave.removeprefix("prueba_"): valor
                         for clave, valor in corrida.data.metrics.items()
                         if clave.startswith("prueba_")},
        etiquetas={k: v for k, v in corrida.data.tags.items() if not k.startswith("mlflow.")},
        parametros=dict(corrida.data.params),
    )


def predecir(modelo: ModeloEnProduccion, caracteristicas: pd.DataFrame) -> pd.DataFrame:
    """Probabilidad de victoria local para cada partido, con las entradas que vio el modelo."""
    x = entradas(caracteristicas, modelo.columnas)
    prob = modelo.modelo.predict_proba(x)[:, 1]
    salida = caracteristicas[["partido_id", "temporada", "inicio", "completado", "conjunto"]].copy()
    salida["prob_local"] = prob
    # Entradas como diccionario sin NaN (JSON no los admite): se guardan para el monitoreo.
    salida["entradas"] = [
        {col: (None if np.isnan(valor) else float(valor)) for col, valor in fila.items()}
        for fila in x.to_dict(orient="records")
    ]
    return salida
