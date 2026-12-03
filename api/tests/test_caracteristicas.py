"""Pruebas de las características: sin fuga de información y reglas de cálculo."""
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from app.ml import datos
from app.ml.caracteristicas import columnas_modelo, construir_caracteristicas, prob_elo

from .conftest import hacer_tabla


def _por_partido(caracteristicas: pd.DataFrame) -> pd.DataFrame:
    return caracteristicas.set_index("partido_id")


# ---------------------------------------------------------------------------
# Fuga de información
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("corte", ["2021-03-15", "2023-01-10", "2025-04-30"])
def test_sin_fuga_resultados_futuros_no_cambian_el_pasado(snapshot, parametros, corte):
    """Alterar al azar TODOS los resultados desde una fecha no cambia ninguna característica
    de los partidos anteriores ni la del propio partido en la fecha de corte."""
    tabla = datos.filtrar_poblacion(snapshot[0], parametros)
    original = _por_partido(construir_caracteristicas(tabla, parametros))

    alterada = tabla.copy()
    futuro = alterada["inicio"] >= pd.Timestamp(corte, tz="UTC")
    generador = np.random.default_rng(0)
    n = int(futuro.sum())
    alterada.loc[futuro, "puntos_local"] = generador.integers(80, 140, n).astype(float)
    alterada.loc[futuro, "puntos_visitante"] = alterada.loc[futuro, "puntos_local"] + \
        generador.choice([-15.0, -3.0, 4.0, 20.0], n)
    for columna in [c for c in alterada.columns if c.startswith(("rebotes_", "asistencias_"))]:
        alterada.loc[futuro, columna] = generador.integers(20, 70, n).astype(float)
    recalculada = _por_partido(construir_caracteristicas(alterada, parametros))

    # Partidos del pasado + el primero del corte (su propio resultado se alteró).
    primero_del_corte = alterada.loc[futuro].sort_values("inicio").iloc[0]["partido_id"]
    pasado = alterada.loc[~futuro, "partido_id"].tolist() + [primero_del_corte]
    assert len(pasado) > 1000
    assert_frame_equal(original.loc[pasado, columnas_modelo()],
                       recalculada.loc[pasado, columnas_modelo()])
    # Y la alteración sí se nota después del corte (la prueba no es trivial).
    despues = alterada.loc[futuro, "partido_id"].iloc[-100:]
    assert not original.loc[despues, "elo_local"].equals(recalculada.loc[despues, "elo_local"])


def test_partido_programado_no_cambia_el_estado(parametros):
    jugados = [
        {"fecha": "2024-01-01", "local": 1, "visita": 2, "pl": 110, "pv": 100},
        {"fecha": "2024-01-03", "local": 2, "visita": 1, "pl": 99, "pv": 105},
    ]
    siguiente = {"fecha": "2024-01-08", "local": 1, "visita": 2, "pl": 101, "pv": 97, "id": 99}
    programado = {"fecha": "2024-01-05", "local": 1, "visita": 2, "completado": False, "id": 50}

    sin_programado = _por_partido(construir_caracteristicas(
        hacer_tabla(jugados + [siguiente]), parametros))
    con_programado = _por_partido(construir_caracteristicas(
        hacer_tabla(jugados + [programado, siguiente]), parametros))

    # El partido programado no altera las características del partido siguiente (ni siquiera el
    # descanso, que se mide contra el último partido JUGADO).
    assert_frame_equal(sin_programado.loc[[99], columnas_modelo()],
                       con_programado.loc[[99], columnas_modelo()])
    # Y recibe características con lo jugado hasta entonces, sin variable objetivo.
    assert con_programado.loc[50, "partidos_previos_local"] == 2
    assert np.isnan(con_programado.loc[50, "gana_local"])


# ---------------------------------------------------------------------------
# Reglas de cálculo
# ---------------------------------------------------------------------------

def test_elo_suma_cero_y_el_ganador_sube(parametros):
    tabla = hacer_tabla([
        {"fecha": "2024-01-01", "local": 1, "visita": 2, "pl": 120, "pv": 100},
        {"fecha": "2024-01-03", "local": 1, "visita": 2, "pl": 100, "pv": 90},
    ])
    segundo = construir_caracteristicas(tabla, parametros).iloc[1]
    inicial = parametros["caracteristicas"]["elo"]["inicial"]
    assert segundo["elo_local"] > inicial > segundo["elo_visita"]
    assert segundo["elo_local"] + segundo["elo_visita"] == pytest.approx(2 * inicial)


def test_elo_regresa_a_la_media_al_cambiar_de_temporada(parametros):
    tabla = hacer_tabla([
        {"fecha": "2024-04-01", "local": 1, "visita": 2, "pl": 130, "pv": 90, "temporada": 2024},
        {"fecha": "2024-04-03", "local": 1, "visita": 3, "pl": 125, "pv": 95, "temporada": 2024},
        # Programado al final de 2024: muestra el rating final sin modificarlo.
        {"fecha": "2024-04-10", "local": 1, "visita": 2, "temporada": 2024, "completado": False},
        {"fecha": "2024-10-25", "local": 1, "visita": 2, "pl": 110, "pv": 100, "temporada": 2025},
    ])
    c = construir_caracteristicas(tabla, parametros)
    elo = parametros["caracteristicas"]["elo"]
    fin_2024 = c.iloc[2]["elo_local"]
    esperado = (1 - elo["regresion_temporada"]) * fin_2024 + elo["regresion_temporada"] * elo["media"]
    assert fin_2024 > elo["inicial"]
    assert c.iloc[3]["elo_local"] == pytest.approx(esperado)


def test_las_estadisticas_de_temporada_se_reinician(parametros):
    tabla = hacer_tabla([
        {"fecha": "2024-04-01", "local": 1, "visita": 2, "pl": 110, "pv": 100, "temporada": 2024},
        {"fecha": "2024-10-25", "local": 1, "visita": 2, "pl": 110, "pv": 100, "temporada": 2025},
    ])
    nueva = construir_caracteristicas(tabla, parametros).iloc[1]
    assert nueva["partidos_previos_local"] == 0
    assert np.isnan(nueva["pct_victorias_local"]) and np.isnan(nueva["diferencial_prom_local"])
    assert nueva["racha_local"] == 0


def test_descanso_y_back_to_back(parametros):
    tabla = hacer_tabla([
        {"fecha": "2024-01-01", "local": 1, "visita": 2, "pl": 110, "pv": 100},
        {"fecha": "2024-01-02", "local": 1, "visita": 3, "pl": 110, "pv": 100},
        {"fecha": "2024-01-05", "local": 3, "visita": 1, "pl": 110, "pv": 100},
    ])
    c = construir_caracteristicas(tabla, parametros)
    maximo = parametros["caracteristicas"]["descanso_max"]
    assert c.iloc[0]["descanso_local"] == maximo and c.iloc[0]["back_to_back_local"] == 0
    assert c.iloc[1]["descanso_local"] == 1 and c.iloc[1]["back_to_back_local"] == 1
    assert c.iloc[2]["descanso_visita"] == 3 and c.iloc[2]["back_to_back_visita"] == 0


def test_promedios_y_racha(parametros):
    tabla = hacer_tabla([
        {"fecha": "2024-01-01", "local": 1, "visita": 2, "pl": 110, "pv": 100},
        {"fecha": "2024-01-03", "local": 1, "visita": 2, "pl": 100, "pv": 106},
        {"fecha": "2024-01-05", "local": 1, "visita": 2, "pl": 120, "pv": 100},
        {"fecha": "2024-01-07", "local": 1, "visita": 2, "pl": 100, "pv": 90},
    ])
    ultimo = construir_caracteristicas(tabla, parametros).iloc[3]
    assert ultimo["diferencial_prom_local"] == pytest.approx((10 - 6 + 20) / 3)
    assert ultimo["pct_victorias_local"] == pytest.approx(2 / 3)
    assert ultimo["racha_local"] == 1 and ultimo["racha_visita"] == -1
    assert ultimo["pct_tc_prom_local"] == pytest.approx(40 / 88)


def test_sede_neutral_y_burbuja_sin_ventaja_local(parametros):
    tabla = hacer_tabla([
        {"fecha": "2020-02-01", "local": 1, "visita": 2, "temporada": 2020, "completado": False},
        {"fecha": "2020-08-05", "local": 3, "visita": 4, "temporada": 2020, "completado": False},
        {"fecha": "2024-01-01", "local": 5, "visita": 6, "neutral": True, "completado": False},
    ])
    c = construir_caracteristicas(tabla, parametros)
    ventaja = parametros["caracteristicas"]["elo"]["ventaja_local"]
    assert c.iloc[0]["elo_prob_local"] == pytest.approx(prob_elo(ventaja))
    assert c.iloc[0]["sede_neutral"] == 0
    assert c.iloc[1]["elo_prob_local"] == pytest.approx(0.5) and c.iloc[1]["sede_neutral"] == 1
    assert c.iloc[2]["elo_prob_local"] == pytest.approx(0.5) and c.iloc[2]["sede_neutral"] == 1
