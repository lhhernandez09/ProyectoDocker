"""Características de cada partido calculadas SOLO con partidos anteriores.

Se recorren los partidos en orden cronológico manteniendo el estado de cada equipo (rating Elo,
récord, racha, últimos partidos). Para cada partido:

  1. se leen las características del estado actual de ambos equipos, y después
  2. si el partido ya terminó, se actualiza el estado con su resultado.

Por construcción, el resultado de un partido nunca entra en sus propias características ni en
las de partidos anteriores (sin fuga de información). Los partidos programados reciben
características pero no cambian el estado: así se predicen partidos futuros con el mismo código
que se usa para entrenar.

Columnas que produce, para cada característica de equipo X de COLUMNAS_EQUIPO:
  X_local, X_visita y dif_X = X_local - X_visita
más el contexto del partido (elo_prob_local, sede_neutral, es_playoffs) y la variable objetivo
gana_local (vacía si el partido no se ha jugado).
"""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

COLUMNAS_EQUIPO = [
    "elo",                 # rating Elo antes del partido
    "pct_victorias",       # % de victorias en la temporada (vacío en el primer partido)
    "partidos_previos",    # partidos jugados en la temporada
    "racha",               # +n victorias seguidas / -n derrotas seguidas
    "diferencial_prom",    # diferencial de puntos medio en la ventana
    "puntos_favor_prom",
    "puntos_contra_prom",
    "pct_tc_prom",         # % de tiros de campo en la ventana
    "pct_t3_prom",         # % de triples en la ventana
    "rebotes_prom",
    "asistencias_prom",
    "descanso",            # días desde su partido anterior (con tope)
    "back_to_back",        # 1 si jugó el día anterior
]

COLUMNAS_CONTEXTO = ["elo_prob_local", "sede_neutral", "es_playoffs"]

COLUMNAS_META = ["partido_id", "temporada", "tipo_temporada", "fecha", "inicio",
                 "equipo_local_id", "equipo_visitante_id", "completado", "gana_local", "diferencial"]


@dataclass
class EstadoEquipo:
    elo: float
    ventana: deque
    temporada: int | None = None
    ultima_fecha: pd.Timestamp | None = None
    jugados: int = 0
    ganados: int = 0
    racha: int = 0


def prob_elo(diferencia: float) -> float:
    """Probabilidad de victoria según la diferencia de rating (fórmula Elo, escala 400)."""
    return 1.0 / (1.0 + 10.0 ** (-diferencia / 400.0))


def _estado(estados: dict, equipo_id: int, temporada: int, cfg: dict) -> EstadoEquipo:
    estado = estados.get(equipo_id)
    if estado is None:
        estado = estados[equipo_id] = EstadoEquipo(
            elo=float(cfg["elo"]["inicial"]), ventana=deque(maxlen=cfg["ventana"]))
    if estado.temporada != temporada:
        if estado.temporada is not None:
            # Nueva temporada: el rating regresa una parte hacia la media (cambian las plantillas).
            r, media = cfg["elo"]["regresion_temporada"], cfg["elo"]["media"]
            estado.elo = (1 - r) * estado.elo + r * media
        estado.temporada = temporada
        estado.jugados = estado.ganados = estado.racha = 0
        estado.ventana.clear()
    return estado


def _promedio(valores: list[float]) -> float:
    validos = [v for v in valores if not math.isnan(v)]
    return sum(validos) / len(validos) if validos else np.nan


def _porcentaje(anotados: list[float], intentados: list[float]) -> float:
    pares = [(a, i) for a, i in zip(anotados, intentados) if not (math.isnan(a) or math.isnan(i))]
    total = sum(i for _, i in pares)
    return sum(a for a, _ in pares) / total if total else np.nan


def _lectura(estado: EstadoEquipo, fecha: pd.Timestamp, descanso_max: int, lado: str) -> dict:
    v = estado.ventana
    if estado.ultima_fecha is None:
        descanso = descanso_max
    else:
        descanso = min((fecha - estado.ultima_fecha).days, descanso_max)
    valores = {
        "elo": estado.elo,
        "pct_victorias": estado.ganados / estado.jugados if estado.jugados else np.nan,
        "partidos_previos": estado.jugados,
        "racha": estado.racha,
        "diferencial_prom": _promedio([p["favor"] - p["contra"] for p in v]),
        "puntos_favor_prom": _promedio([p["favor"] for p in v]),
        "puntos_contra_prom": _promedio([p["contra"] for p in v]),
        "pct_tc_prom": _porcentaje([p["tc_a"] for p in v], [p["tc_i"] for p in v]),
        "pct_t3_prom": _porcentaje([p["t3_a"] for p in v], [p["t3_i"] for p in v]),
        "rebotes_prom": _promedio([p["rebotes"] for p in v]),
        "asistencias_prom": _promedio([p["asistencias"] for p in v]),
        "descanso": descanso,
        "back_to_back": int(descanso <= 1),
    }
    return {f"{nombre}_{lado}": valor for nombre, valor in valores.items()}


def _actualizar(local: EstadoEquipo, visita: EstadoEquipo, p, dif_elo: float, prob: float,
                cfg_elo: dict) -> None:
    gana_local = p.puntos_local > p.puntos_visitante
    # Elo con multiplicador por margen de victoria: ganar por mucho mueve más el rating, pero se
    # amortigua cuando el favorito gana (evita que los ratings se disparen).
    margen = abs(p.puntos_local - p.puntos_visitante)
    dif_ganador = dif_elo if gana_local else -dif_elo
    multiplicador = (margen + 3) ** 0.8 / max(7.5 + 0.006 * dif_ganador, 1.0)
    cambio = cfg_elo["k"] * multiplicador * (float(gana_local) - prob)
    local.elo += cambio
    visita.elo -= cambio

    for estado, lado, favor, contra in ((local, "local", p.puntos_local, p.puntos_visitante),
                                        (visita, "visitante", p.puntos_visitante, p.puntos_local)):
        gano = favor > contra
        estado.jugados += 1
        estado.ganados += int(gano)
        if gano:
            estado.racha = estado.racha + 1 if estado.racha > 0 else 1
        else:
            estado.racha = estado.racha - 1 if estado.racha < 0 else -1
        estado.ventana.append({
            "favor": favor, "contra": contra,
            "tc_a": getattr(p, f"tc_anotados_{lado}"), "tc_i": getattr(p, f"tc_intentados_{lado}"),
            "t3_a": getattr(p, f"t3_anotados_{lado}"), "t3_i": getattr(p, f"t3_intentados_{lado}"),
            "rebotes": getattr(p, f"rebotes_{lado}"), "asistencias": getattr(p, f"asistencias_{lado}"),
        })
        estado.ultima_fecha = p.fecha


def construir_caracteristicas(tabla: pd.DataFrame, parametros: dict) -> pd.DataFrame:
    """Características de cada partido de la tabla canónica (ya filtrada a la población)."""
    cfg = parametros["caracteristicas"]
    burbuja = parametros["datos"]["burbuja"]
    inicio_burbuja, fin_burbuja = pd.Timestamp(burbuja["desde"]), pd.Timestamp(burbuja["hasta"])
    estados: dict[int, EstadoEquipo] = {}
    filas = []

    for p in tabla.sort_values(["inicio", "partido_id"]).itertuples(index=False):
        local = _estado(estados, p.equipo_local_id, p.temporada, cfg)
        visita = _estado(estados, p.equipo_visitante_id, p.temporada, cfg)
        neutral = bool(p.sitio_neutral) or inicio_burbuja <= p.fecha <= fin_burbuja
        dif_elo = local.elo + (0 if neutral else cfg["elo"]["ventaja_local"]) - visita.elo
        prob = prob_elo(dif_elo)

        # 1) Leer: solo información anterior al partido.
        fila = {
            "partido_id": p.partido_id, "temporada": p.temporada,
            "tipo_temporada": p.tipo_temporada, "fecha": p.fecha, "inicio": p.inicio,
            "equipo_local_id": p.equipo_local_id, "equipo_visitante_id": p.equipo_visitante_id,
            "completado": bool(p.completado),
            "gana_local": float(p.puntos_local > p.puntos_visitante) if p.completado else np.nan,
            "diferencial": p.puntos_local - p.puntos_visitante if p.completado else np.nan,
            "elo_prob_local": prob,
            "sede_neutral": int(neutral),
            "es_playoffs": int(p.tipo_temporada in (3, 5)),
        }
        fila.update(_lectura(local, p.fecha, cfg["descanso_max"], "local"))
        fila.update(_lectura(visita, p.fecha, cfg["descanso_max"], "visita"))
        filas.append(fila)

        # 2) Actualizar: el resultado solo afecta a partidos posteriores.
        if p.completado:
            _actualizar(local, visita, p, dif_elo, prob, cfg["elo"])

    df = pd.DataFrame(filas)
    for nombre in COLUMNAS_EQUIPO:
        df[f"dif_{nombre}"] = df[f"{nombre}_local"] - df[f"{nombre}_visita"]
    return df


def columnas_modelo() -> list[str]:
    """Todas las columnas candidatas a entrada del modelo (la selección final va en params.yaml)."""
    return (COLUMNAS_CONTEXTO
            + [f"{nombre}_{lado}" for nombre in COLUMNAS_EQUIPO for lado in ("local", "visita")]
            + [f"dif_{nombre}" for nombre in COLUMNAS_EQUIPO])
