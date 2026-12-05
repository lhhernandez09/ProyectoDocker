"""Monitoreo del modelo en producción: rendimiento, calibración y deriva de los datos.

Funciones puras (sin base de datos ni MLflow): reciben las predicciones guardadas y las
características de referencia y devuelven métricas, chequeos y un nivel por chequeo:

  ok           todo en orden (o aún no hay datos suficientes para juzgar)
  advertencia  cambio que hay que vigilar
  alerta       cambio importante: conviene revisar o reentrenar el modelo (etapa 6)

Referencia de la deriva: las características de las temporadas con que se entrenó el modelo, pero
solo del MISMO TRAMO de la temporada que los partidos de producción (por días desde el inicio de
la temporada regular). Al inicio de la temporada los porcentajes y promedios se calculan con pocos
partidos y no hay playoffs: comparar diciembre contra temporadas completas marcaría deriva que solo
es estacionalidad.
"""
import numpy as np
import pandas as pd

NIVELES = ["ok", "advertencia", "alerta"]
EPSILON_PROB = 1e-6
EPSILON_PSI = 1e-4


def peor(niveles) -> str:
    return max(niveles, key=NIVELES.index, default="ok")


def nivel(valor: float | None, advertencia: float, alerta: float) -> str:
    if valor is None or np.isnan(valor):
        return "ok"
    if valor >= alerta:
        return "alerta"
    return "advertencia" if valor >= advertencia else "ok"


# --- Deriva de los datos ------------------------------------------------------------------

def _proporciones(referencia: pd.Series, produccion: pd.Series, intervalos: int):
    """Proporción de cada muestra por intervalo, con un intervalo aparte para los faltantes.

    Columnas con pocos valores distintos (sede neutral, back-to-back) se tratan como categorías;
    las continuas se cortan en los deciles de la referencia.
    """
    ref = referencia.astype(float)
    prod = produccion.astype(float)
    validos = ref.dropna()
    distintos = np.sort(validos.unique())
    if len(distintos) <= intervalos:
        conteo_ref = [(ref == v).sum() for v in distintos]
        conteo_prod = [(prod == v).sum() for v in distintos]
        # Valores de producción que la referencia nunca tuvo: un intervalo propio.
        conteo_ref.append(0)
        conteo_prod.append(int((~prod.isin(distintos) & prod.notna()).sum()))
    else:
        bordes = np.unique(np.quantile(validos, np.linspace(0, 1, intervalos + 1))[1:-1])
        k = len(bordes) + 1
        conteo_ref = list(np.bincount(np.digitize(validos, bordes), minlength=k))
        conteo_prod = list(np.bincount(np.digitize(prod.dropna(), bordes), minlength=k))
    conteo_ref.append(int(ref.isna().sum()))
    conteo_prod.append(int(prod.isna().sum()))
    return (np.array(conteo_ref, dtype=float) / len(ref),
            np.array(conteo_prod, dtype=float) / len(prod))


def psi(referencia: pd.Series, produccion: pd.Series, intervalos: int = 10) -> float:
    """Population Stability Index: sum((prod - ref) * ln(prod / ref)) sobre los intervalos.

    Regla usual: < 0.1 estable, 0.1 a 0.25 cambio moderado, > 0.25 cambio importante.
    """
    if len(referencia) == 0 or len(produccion) == 0:
        return float("nan")
    ref, prod = _proporciones(referencia, produccion, intervalos)
    ref = np.clip(ref, EPSILON_PSI, None)
    prod = np.clip(prod, EPSILON_PSI, None)
    return float(np.sum((prod - ref) * np.log(prod / ref)))


def dia_de_temporada(caracteristicas: pd.DataFrame) -> pd.Series:
    """Días desde el primer partido de temporada regular de cada temporada."""
    regular = caracteristicas[caracteristicas["tipo_temporada"] == 2]
    inicio = regular.groupby("temporada")["fecha"].min()
    return (caracteristicas["fecha"] - caracteristicas["temporada"].map(inicio)).dt.days


def deriva(referencia: pd.DataFrame, produccion: pd.DataFrame, columnas: list[str],
           cfg: dict) -> pd.DataFrame:
    filas = []
    for columna in columnas:
        valor = psi(referencia[columna], produccion[columna], cfg["intervalos_psi"])
        filas.append({
            "columna": columna,
            "psi": valor,
            "nivel": nivel(valor, cfg["deriva_psi"]["advertencia"], cfg["deriva_psi"]["alerta"]),
            "media_referencia": float(referencia[columna].mean()),
            "media_produccion": float(produccion[columna].mean()),
            "desviacion_referencia": float(referencia[columna].std()),
            "desviacion_produccion": float(produccion[columna].std()),
            "faltantes_referencia": float(referencia[columna].isna().mean()),
            "faltantes_produccion": float(produccion[columna].isna().mean()),
        })
    return pd.DataFrame(filas).sort_values("psi", ascending=False).reset_index(drop=True)


# --- Rendimiento y calibración (cuando ya se conoce el resultado) ------------------------------

def perdida_log(y, p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPSILON_PROB, 1 - EPSILON_PROB)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def rendimiento(y, p) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return {"partidos": 0}
    perdidas = perdida_log(y, p)
    return {
        "partidos": int(len(y)),
        "log_loss": float(perdidas.mean()),
        "error_estandar_log_loss": float(perdidas.std(ddof=1) / np.sqrt(len(y))) if len(y) > 1 else None,
        "accuracy": float(((p >= 0.5) == (y == 1)).mean()),
        "brier": float(((p - y) ** 2).mean()),
    }


def calibracion_global(y, p) -> dict:
    """¿Gana el local tanto como predice el modelo? Prueba z sobre el total de victorias.

    Si el modelo está calibrado, sum(y) tiene media sum(p) y varianza sum(p(1-p)).
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if len(y) == 0:
        return {"partidos": 0}
    varianza = float((p * (1 - p)).sum())
    return {
        "partidos": int(len(y)),
        "prob_local_media": float(p.mean()),
        "victorias_local": float(y.mean()),
        "z": float((y.sum() - p.sum()) / np.sqrt(varianza)) if varianza > 0 else 0.0,
    }


def por_semana(fechas: pd.Series, y, p) -> pd.DataFrame:
    df = pd.DataFrame({"fecha": pd.to_datetime(fechas), "y": np.asarray(y, dtype=float),
                       "p": np.asarray(p, dtype=float)})
    if df.empty:
        return pd.DataFrame(columns=["semana", "partidos", "log_loss", "accuracy",
                                     "prob_local_media", "victorias_local"])
    df["perdida"] = perdida_log(df["y"], df["p"])
    df["acierto"] = (df["p"] >= 0.5) == (df["y"] == 1)
    df["semana"] = df["fecha"].dt.to_period("W-SUN").dt.start_time
    return (df.groupby("semana")
              .agg(partidos=("y", "size"), log_loss=("perdida", "mean"),
                   accuracy=("acierto", "mean"), prob_local_media=("p", "mean"),
                   victorias_local=("y", "mean"))
              .reset_index())


# --- Evaluación: un nivel por chequeo -------------------------------------------------------

def evaluar(produccion: pd.DataFrame, referencia: pd.DataFrame, columnas: list[str],
            metricas_prueba: dict, horas_desde_ingesta: float | None,
            terminados_sin_prediccion: int, cfg: dict) -> dict:
    """Reporte completo.

    produccion: una fila por predicción del modelo en la temporada en producción, con las
      entradas del modelo, prob_local, fecha y y (1/0, vacío si el partido no ha terminado).
    referencia: características de las temporadas de entrenamiento en el mismo tramo.
    """
    jugados = produccion[produccion["y"].notna()]
    rend = rendimiento(jugados["y"], jugados["prob_local"])
    calib = calibracion_global(jugados["y"], jugados["prob_local"])
    tabla_deriva = deriva(referencia, produccion, columnas, cfg)
    suficientes = rend["partidos"] >= cfg["min_partidos"]

    chequeos = []
    diferencia = rend["log_loss"] - metricas_prueba["log_loss"] if rend["partidos"] else None
    chequeos.append({
        "chequeo": "rendimiento",
        "nivel": (nivel(diferencia, cfg["rendimiento"]["advertencia"], cfg["rendimiento"]["alerta"])
                  if suficientes else "ok"),
        "valor": diferencia,
        "detalle": (f"Log loss en producción {rend['log_loss']:.3f} vs {metricas_prueba['log_loss']:.3f} "
                    f"en prueba ({rend['partidos']} partidos)" if suficientes else
                    f"Solo {rend['partidos']} partidos terminados; se juzga a partir de "
                    f"{cfg['min_partidos']}"),
    })
    if suficientes and rend["log_loss"] >= cfg["log_loss_maximo"]:
        chequeos[-1]["nivel"] = "alerta"
        chequeos[-1]["detalle"] += (f": no mejora a la probabilidad constante "
                                    f"({cfg['log_loss_maximo']})")

    z = calib.get("z")
    chequeos.append({
        "chequeo": "calibracion",
        "nivel": (nivel(abs(z), cfg["calibracion_z"]["advertencia"], cfg["calibracion_z"]["alerta"])
                  if suficientes else "ok"),
        "valor": z,
        "detalle": (f"El local ganó {calib['victorias_local']:.1%}; el modelo esperaba "
                    f"{calib['prob_local_media']:.1%} (z = {z:.2f})" if calib["partidos"] else
                    "Sin partidos terminados"),
    })

    # Con pocas predicciones el PSI es ruido (intervalos casi vacíos): se muestra, no se juzga.
    if len(produccion) < cfg["min_partidos"]:
        tabla_deriva["nivel"] = "ok"
        chequeos.append({
            "chequeo": "deriva", "nivel": "ok", "valor": None,
            "detalle": (f"Solo {len(produccion)} predicciones; se juzga a partir de "
                        f"{cfg['min_partidos']}"),
        })
    else:
        peor_columna = tabla_deriva.iloc[0]
        chequeos.append({
            "chequeo": "deriva",
            "nivel": peor(tabla_deriva["nivel"]),
            "valor": float(peor_columna["psi"]),
            "detalle": (f"PSI máximo {peor_columna['psi']:.3f} en {peor_columna['columna']}; "
                        f"{int((tabla_deriva['nivel'] != 'ok').sum())} de {len(tabla_deriva)} "
                        "columnas con cambio"),
        })

    chequeos.append({
        "chequeo": "frescura",
        "nivel": ("alerta" if horas_desde_ingesta is None
                  or horas_desde_ingesta > cfg["frescura_horas"] else "ok"),
        "valor": horas_desde_ingesta,
        "detalle": ("No hay ingestas completadas" if horas_desde_ingesta is None else
                    f"Última ingesta completada hace {horas_desde_ingesta:.1f} h "
                    f"(máximo {cfg['frescura_horas']} h)"),
    })

    chequeos.append({
        "chequeo": "cobertura",
        "nivel": "advertencia" if terminados_sin_prediccion else "ok",
        "valor": terminados_sin_prediccion,
        "detalle": (f"{terminados_sin_prediccion} partidos terminados de la temporada en "
                    "producción sin predicción del modelo actual" if terminados_sin_prediccion
                    else "Todos los partidos terminados tienen predicción"),
    })

    por_origen = {origen: rendimiento(grupo["y"], grupo["prob_local"])
                  for origen, grupo in jugados.groupby("origen")}
    return {
        "estado": peor(c["nivel"] for c in chequeos),
        "chequeos": chequeos,
        "rendimiento": {"prueba": metricas_prueba, "produccion": rend, "por_origen": por_origen},
        "calibracion": calib,
        "deriva": tabla_deriva,
        "semanas": por_semana(jugados["fecha"], jugados["y"], jugados["prob_local"]),
    }
