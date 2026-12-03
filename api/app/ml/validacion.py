"""Validación de datos con Pandera.

Dos niveles de severidad:
  - Errores (bloquean): el esquema ESQUEMA_PARTIDOS. Si un dato viola una regla, el pipeline se
    detiene con un resumen de qué regla falló y en cuántos partidos.
  - Advertencias (no bloquean): problemas conocidos de la fuente que el modelo tolera. Se cuentan
    y se reportan para que queden registrados junto con cada entrenamiento.

Se valida la población del modelo (datos.filtrar_poblacion), antes y después de construir las
características.
"""
from dataclasses import dataclass, field

import pandas as pd
from pandera.errors import SchemaErrors
from pandera.pandas import Check, Column, DataFrameSchema

from .datos import ESTADISTICAS


class DatosInvalidos(Exception):
    """Los datos violan una regla bloqueante."""


@dataclass
class ReporteValidacion:
    filas: int
    completados: int
    advertencias: dict[str, int] = field(default_factory=dict)

    def resumen(self) -> str:
        lineas = [f"{self.filas:,} partidos válidos ({self.completados:,} completados)"]
        lineas += [f"  advertencia: {texto}: {n}" for texto, n in self.advertencias.items() if n]
        return "\n".join(lineas)


def _anotados_no_superan_intentados(df: pd.DataFrame) -> pd.Series:
    correcto = pd.Series(True, index=df.index)
    for lado in ("local", "visitante"):
        for tipo in ("tc", "t3", "tl"):
            anotados, intentados = df[f"{tipo}_anotados_{lado}"], df[f"{tipo}_intentados_{lado}"]
            correcto &= anotados.isna() | intentados.isna() | (anotados <= intentados)
    return correcto


_ESTADISTICA = Column(float, Check.in_range(0, 200), nullable=True)

ESQUEMA_PARTIDOS = DataFrameSchema(
    columns={
        "partido_id": Column("int64", unique=True),
        "temporada": Column("int64", Check.in_range(2002, 2100)),
        "tipo_temporada": Column("int64", Check.isin([1, 2, 3, 4, 5])),
        "fecha": Column("datetime64[ns]"),
        "inicio": Column(pd.DatetimeTZDtype("ns", "UTC")),
        "tipo_partido": Column(object, nullable=True),
        "completado": Column(bool),
        "sitio_neutral": Column(bool),
        "equipo_local_id": Column("int64"),
        "equipo_visitante_id": Column("int64"),
        # El marcador de un partido no completado no significa nada: ESPN da 0-0 a los pospuestos.
        "puntos_local": Column(float, nullable=True),
        "puntos_visitante": Column(float, nullable=True),
        "es_nba_local": Column(bool, Check.eq(True)),
        "es_nba_visitante": Column(bool, Check.eq(True)),
        **{f"{corto}_{lado}": _ESTADISTICA
           for lado in ("local", "visitante") for corto in ESTADISTICAS.values()},
    },
    checks=[
        Check(lambda df: df["equipo_local_id"] != df["equipo_visitante_id"],
              error="un equipo juega contra sí mismo"),
        Check(lambda df: ~df["completado"]
              | (df["puntos_local"].notna() & df["puntos_visitante"].notna()),
              error="partido completado sin marcador"),
        Check(lambda df: ~df["completado"] | (df["puntos_local"] != df["puntos_visitante"]),
              error="empate en partido completado (en la NBA no existen)"),
        Check(lambda df: ~df["completado"] | (df["puntos_local"].between(50, 200)
                                              & df["puntos_visitante"].between(50, 200)),
              error="marcador fuera de rango (50 a 200) en partido completado"),
        Check(_anotados_no_superan_intentados, error="tiros anotados mayores que intentados"),
    ],
    strict=True,
    ordered=False,
)


def advertencias(df: pd.DataFrame) -> dict[str, int]:
    """Problemas conocidos que no bloquean, con el número de partidos afectados."""
    completados = df[df["completado"]]
    por_fecha = pd.concat([
        completados[["equipo_local_id", "fecha"]].set_axis(["equipo_id", "fecha"], axis=1),
        completados[["equipo_visitante_id", "fecha"]].set_axis(["equipo_id", "fecha"], axis=1),
    ])
    return {
        "partidos completados sin box score": int(
            (completados["rebotes_local"].isna() | completados["rebotes_visitante"].isna()).sum()),
        "equipo con dos partidos completados en la misma fecha": int(por_fecha.duplicated().sum()),
        "partidos no completados (programados, pospuestos o cancelados)": int(
            (~df["completado"]).sum()),
    }


def _resumen_errores(error: SchemaErrors) -> str:
    casos = error.failure_cases
    conteo = casos.groupby(["column", "check"], dropna=False).size().reset_index(name="casos")
    lineas = [f"  - {fila.check} (columna {fila.column}): {fila.casos} casos"
              if pd.notna(fila.column) else f"  - {fila.check}: {fila.casos} casos"
              for fila in conteo.itertuples()]
    return "Los datos no pasaron la validación:\n" + "\n".join(lineas)


def validar_partidos(df: pd.DataFrame) -> ReporteValidacion:
    """Valida la población del modelo. Lanza DatosInvalidos si falla una regla bloqueante."""
    try:
        ESQUEMA_PARTIDOS.validate(df, lazy=True)
    except SchemaErrors as error:
        raise DatosInvalidos(_resumen_errores(error)) from error
    return ReporteValidacion(filas=len(df), completados=int(df["completado"].sum()),
                             advertencias=advertencias(df))


def esquema_caracteristicas(columnas_equipo: list[str]) -> DataFrameSchema:
    """Rangos esperados de las características: detecta errores de cálculo antes de entrenar."""
    rangos = {
        "elo": Check.in_range(1000, 2100),
        "pct_victorias": Check.in_range(0, 1),
        "partidos_previos": Check.in_range(0, 110),
        "racha": Check.in_range(-40, 40),
        "diferencial_prom": Check.in_range(-60, 60),
        "puntos_favor_prom": Check.in_range(50, 200),
        "puntos_contra_prom": Check.in_range(50, 200),
        "pct_tc_prom": Check.in_range(0, 1),
        "pct_t3_prom": Check.in_range(0, 1),
        "rebotes_prom": Check.in_range(0, 120),
        "asistencias_prom": Check.in_range(0, 80),
        "descanso": Check.in_range(0, 30),
        "back_to_back": Check.isin([0, 1]),
    }
    columnas = {
        "partido_id": Column("int64", unique=True),
        "elo_prob_local": Column(float, Check.in_range(0, 1, include_min=False, include_max=False)),
        "sede_neutral": Column("int64", Check.isin([0, 1])),
        "es_playoffs": Column("int64", Check.isin([0, 1])),
        "gana_local": Column(float, Check.isin([0, 1]), nullable=True),
    }
    for nombre in columnas_equipo:
        for lado in ("local", "visita"):
            columnas[f"{nombre}_{lado}"] = Column(nullable=True, checks=rangos[nombre])
    return DataFrameSchema(columnas, strict=False)


def validar_caracteristicas(df: pd.DataFrame, columnas_equipo: list[str]) -> None:
    try:
        esquema_caracteristicas(columnas_equipo).validate(df, lazy=True)
    except SchemaErrors as error:
        raise DatosInvalidos(_resumen_errores(error)) from error
