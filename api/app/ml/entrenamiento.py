"""Entrenamiento, selección y evaluación del modelo (el registro en MLflow está en registro.py).

Protocolo, con la división temporal de params.yaml:

  1. Cada candidato (tipo de modelo x columnas x hiperparámetros) se entrena con el conjunto de
     entrenamiento y se mide en validación.
  2. Se elige el de menor log loss en validación.
  3. El elegido se vuelve a entrenar con entrenamiento + validación y se evalúa UNA vez en prueba.

El conjunto de prueba no interviene en ninguna decisión: solo se usa en el paso 3.
"""
import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .caracteristicas import COLUMNAS_CONTEXTO, COLUMNAS_EQUIPO, columnas_modelo

OBJETIVO = "gana_local"
EPSILON = 1e-6


def columnas(conjunto: str) -> list[str]:
    """Columnas de entrada de cada conjunto con nombre de params.yaml."""
    if conjunto == "elo":
        return ["elo_prob_local"]
    if conjunto == "diferencias":
        return COLUMNAS_CONTEXTO + [f"dif_{nombre}" for nombre in COLUMNAS_EQUIPO]
    if conjunto == "todas":
        return columnas_modelo()
    raise ValueError(f"Conjunto de columnas desconocido: {conjunto}")


def entradas(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Entradas del modelo, siempre float64: así la firma del modelo en MLflow no cambia si una
    columna entera trae valores faltantes en producción."""
    return df[cols].astype("float64")


class ReferenciaElo(ClassifierMixin, BaseEstimator):
    """Modelo de referencia: devuelve la probabilidad del rating Elo, no aprende nada."""

    def fit(self, X, y=None):
        self.classes_ = np.array([0.0, 1.0])
        self.n_features_in_ = X.shape[1]
        return self

    def predict_proba(self, X):
        p = np.clip(np.asarray(X["elo_prob_local"], dtype=float), EPSILON, 1 - EPSILON)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(float)


def construir_modelo(tipo: str, hiperparametros: dict, semilla: int):
    if tipo == "elo":
        return ReferenciaElo()
    if tipo == "regresion_logistica":
        return Pipeline([
            ("imputar", SimpleImputer(strategy="median")),  # primer partido de la temporada
            ("escalar", StandardScaler()),
            ("modelo", LogisticRegression(max_iter=5000, **hiperparametros)),
        ])
    if tipo == "gradient_boosting":
        # Maneja los valores faltantes por sí mismo. Sin early stopping para que sea determinista.
        return HistGradientBoostingClassifier(early_stopping=False, random_state=semilla,
                                              **hiperparametros)
    raise ValueError(f"Tipo de modelo desconocido: {tipo}")


@dataclass(frozen=True)
class Candidato:
    nombre: str
    tipo: str
    columnas: str
    hiperparametros: dict = field(default_factory=dict)


def candidatos(parametros: dict) -> list[Candidato]:
    """Expande la rejilla de params.yaml: un candidato por combinación."""
    salida = []
    for bloque in parametros["entrenamiento"]["candidatos"]:
        rejilla = bloque.get("hiperparametros", {})
        claves = list(rejilla)
        variables = [clave for clave in claves if len(rejilla[clave]) > 1]
        for conjunto in bloque["columnas"]:
            for valores in itertools.product(*(rejilla[clave] for clave in claves)):
                hiper = dict(zip(claves, valores))
                detalle = ",".join(f"{clave}={hiper[clave]}" for clave in variables)
                nombre = f"{bloque['tipo']}[{conjunto}]" + (f"({detalle})" if detalle else "")
                salida.append(Candidato(nombre, bloque["tipo"], conjunto, hiper))
    return salida


def tabla_calibracion(y, p, intervalos: int = 10) -> pd.DataFrame:
    """Probabilidad predicha media vs frecuencia observada, por intervalos de igual ancho."""
    bordes = np.linspace(0, 1, intervalos + 1)
    indice = np.digitize(p, bordes[1:-1])
    tabla = (pd.DataFrame({"intervalo": indice, "y": np.asarray(y, dtype=float), "p": p})
             .groupby("intervalo")
             .agg(partidos=("y", "size"), predicha=("p", "mean"), observada=("y", "mean")))
    tabla.insert(0, "desde", bordes[tabla.index])
    tabla.insert(1, "hasta", bordes[tabla.index + 1])
    return tabla.reset_index(drop=True)


def metricas(y, p, calibracion: dict) -> dict:
    """Métricas de docs/01 (sección 1.3). La calibración solo cuenta intervalos con suficientes
    partidos (calibracion.min_partidos)."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), EPSILON, 1 - EPSILON)
    tabla = tabla_calibracion(y, p, calibracion["intervalos"])
    desviacion = (tabla["observada"] - tabla["predicha"]).abs()
    suficientes = tabla["partidos"] >= calibracion["min_partidos"]
    return {
        "log_loss": float(log_loss(y, p, labels=[0.0, 1.0])),
        "brier": float(brier_score_loss(y, p)),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "roc_auc": float(roc_auc_score(y, p)),
        "calibracion_max_desviacion": float(desviacion[suficientes].max()),
        "ece": float((desviacion * tabla["partidos"]).sum() / tabla["partidos"].sum()),
    }


def criterios_exito(m: dict, criterios: dict) -> list[dict]:
    """Criterios de éxito de docs/01 (sección 1.5), evaluados en prueba."""
    return [
        {"criterio": "log_loss", "valor": m["log_loss"], "umbral": criterios["log_loss_max"],
         "cumple": m["log_loss"] < criterios["log_loss_max"],
         "descripcion": "log loss menor que el de la probabilidad constante"},
        {"criterio": "accuracy", "valor": m["accuracy"], "umbral": criterios["accuracy_min"],
         "cumple": m["accuracy"] > criterios["accuracy_min"],
         "descripcion": "accuracy mayor que la del mejor récord previo"},
        {"criterio": "calibracion", "valor": m["calibracion_max_desviacion"],
         "umbral": criterios["calibracion_max_desviacion"],
         "cumple": m["calibracion_max_desviacion"] <= criterios["calibracion_max_desviacion"],
         "descripcion": "desviación máxima de la curva de calibración"},
    ]


@dataclass
class Resultado:
    seleccion: pd.DataFrame         # un renglón por candidato, métricas en validación, ordenado
    elegido: Candidato
    columnas: list[str]
    modelo: object                  # el elegido, entrenado con entrenamiento + validación
    datos_ajuste: pd.DataFrame      # entrenamiento + validación (columnas + objetivo)
    datos_prueba: pd.DataFrame
    metricas_ajuste: dict
    metricas_prueba: dict
    referencia_prueba: dict         # solo el rating Elo, en prueba
    calibracion_prueba: pd.DataFrame
    criterios: list[dict]
    importancia: pd.DataFrame
    partidos: dict                  # partidos por conjunto

    @property
    def cumple_criterios(self) -> bool:
        return all(c["cumple"] for c in self.criterios)


def _conjuntos(caracteristicas: pd.DataFrame):
    jugados = caracteristicas[caracteristicas["completado"]]
    return tuple(jugados[jugados["conjunto"] == nombre]
                 for nombre in ("entrenamiento", "validacion", "prueba"))


def seleccionar(caracteristicas: pd.DataFrame, parametros: dict) -> pd.DataFrame:
    """Pasos 1 y 2: entrena cada candidato y lo mide en validación. No toca prueba."""
    entrenamiento, validacion, _ = _conjuntos(caracteristicas)
    cfg = parametros["entrenamiento"]
    filas = []
    for candidato in candidatos(parametros):
        cols = columnas(candidato.columnas)
        modelo = construir_modelo(candidato.tipo, candidato.hiperparametros, parametros["semilla"])
        modelo.fit(entradas(entrenamiento, cols), entrenamiento[OBJETIVO])
        p = modelo.predict_proba(entradas(validacion, cols))[:, 1]
        filas.append({"candidato": candidato.nombre, "tipo": candidato.tipo,
                      "columnas": candidato.columnas, "n_columnas": len(cols),
                      **metricas(validacion[OBJETIVO], p, cfg["calibracion"]),
                      "definicion": candidato})
    # Desempate por nombre para que la elección no dependa del orden de la rejilla.
    return pd.DataFrame(filas).sort_values(["log_loss", "candidato"]).reset_index(drop=True)


def entrenar(caracteristicas: pd.DataFrame, parametros: dict) -> Resultado:
    entrenamiento, validacion, prueba = _conjuntos(caracteristicas)
    cfg = parametros["entrenamiento"]
    semilla = parametros["semilla"]

    seleccion = seleccionar(caracteristicas, parametros)
    elegido: Candidato = seleccion.loc[0, "definicion"]
    cols = columnas(elegido.columnas)

    # Paso 3: reentrenar con entrenamiento + validación y evaluar una vez en prueba.
    ajuste = pd.concat([entrenamiento, validacion])
    ajuste = entradas(ajuste, cols).assign(**{OBJETIVO: ajuste[OBJETIVO]})
    datos_prueba = entradas(prueba, cols).assign(**{OBJETIVO: prueba[OBJETIVO]})
    modelo = construir_modelo(elegido.tipo, elegido.hiperparametros, semilla)
    modelo.fit(ajuste[cols], ajuste[OBJETIVO])
    p_prueba = modelo.predict_proba(datos_prueba[cols])[:, 1]
    metricas_prueba = metricas(datos_prueba[OBJETIVO], p_prueba, cfg["calibracion"])

    elo = ReferenciaElo().fit(prueba[["elo_prob_local"]])
    referencia = metricas(prueba[OBJETIVO], elo.predict_proba(prueba)[:, 1], cfg["calibracion"])

    # Importancia por permutación en prueba: cuánto empeora el log loss al revolver cada columna.
    permutacion = permutation_importance(modelo, datos_prueba[cols], datos_prueba[OBJETIVO],
                                         scoring="neg_log_loss", n_repeats=10,
                                         random_state=semilla)
    importancia = (pd.DataFrame({"columna": cols,
                                 "aumento_log_loss": permutacion.importances_mean,
                                 "desviacion": permutacion.importances_std})
                   .sort_values("aumento_log_loss", ascending=False).reset_index(drop=True))

    return Resultado(
        seleccion=seleccion,
        elegido=elegido,
        columnas=cols,
        modelo=modelo,
        datos_ajuste=ajuste,
        datos_prueba=datos_prueba,
        metricas_ajuste=metricas(ajuste[OBJETIVO], modelo.predict_proba(ajuste[cols])[:, 1],
                                 cfg["calibracion"]),
        metricas_prueba=metricas_prueba,
        referencia_prueba=referencia,
        calibracion_prueba=tabla_calibracion(datos_prueba[OBJETIVO], p_prueba,
                                             cfg["calibracion"]["intervalos"]),
        criterios=criterios_exito(metricas_prueba, cfg["criterios"]),
        importancia=importancia,
        partidos={"entrenamiento": len(entrenamiento), "validacion": len(validacion),
                  "prueba": len(prueba)},
    )
