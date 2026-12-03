"""Pipeline de preparación: datos -> población -> validación -> características -> validación.

Es el mismo para entrenar (desde la copia fija) y para predecir (desde la base de datos).
"""
from dataclasses import dataclass

import pandas as pd

from . import datos
from .caracteristicas import COLUMNAS_EQUIPO, construir_caracteristicas
from .validacion import ReporteValidacion, validar_caracteristicas, validar_partidos


@dataclass
class Preparacion:
    caracteristicas: pd.DataFrame
    reporte: ReporteValidacion
    version_datos: str  # versión de la copia fija o "bd"


def preparar(tabla: pd.DataFrame, parametros: dict, version_datos: str) -> Preparacion:
    poblacion = datos.filtrar_poblacion(tabla, parametros)
    reporte = validar_partidos(poblacion)
    caracteristicas = construir_caracteristicas(poblacion, parametros)
    validar_caracteristicas(caracteristicas, COLUMNAS_EQUIPO)
    caracteristicas["conjunto"] = caracteristicas["temporada"].map(
        lambda temporada: conjunto(temporada, parametros))
    return Preparacion(caracteristicas, reporte, version_datos)


def desde_snapshot(parametros: dict) -> Preparacion:
    tabla, manifiesto = datos.cargar_snapshot(parametros["datos"]["snapshot"])
    return preparar(tabla, parametros, manifiesto["version"])


def desde_bd(parametros: dict) -> Preparacion:
    return preparar(datos.cargar_bd(), parametros, "bd")


def conjunto(temporada: int, parametros: dict) -> str:
    """Conjunto de la división temporal al que pertenece una temporada."""
    for nombre in ("entrenamiento", "validacion", "prueba"):
        desde, hasta = parametros["division"][nombre]
        if desde <= temporada <= hasta:
            return nombre
    return "produccion" if temporada > parametros["division"]["prueba"][1] else "fuera"
