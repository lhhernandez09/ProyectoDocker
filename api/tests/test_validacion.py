"""Pruebas de la validación de datos y de la integridad de la copia fija."""
import shutil

import pytest

from app.ml import datos
from app.ml.validacion import DatosInvalidos, validar_partidos

from .conftest import hacer_tabla

VALIDOS = [
    {"fecha": "2024-01-01", "local": 1, "visita": 2, "pl": 110, "pv": 100},
    {"fecha": "2024-01-03", "local": 2, "visita": 1, "pl": 99, "pv": 105},
    {"fecha": "2024-01-05", "local": 1, "visita": 2, "completado": False},
]


def test_datos_correctos_pasan(parametros):
    reporte = validar_partidos(hacer_tabla(VALIDOS))
    assert reporte.filas == 3 and reporte.completados == 2


def test_la_copia_fija_pasa_con_advertencias_conocidas(snapshot, parametros):
    tabla, manifiesto = snapshot
    reporte = validar_partidos(datos.filtrar_poblacion(tabla, parametros))
    assert manifiesto["version"] == "2026-12-01"
    assert reporte.completados == 10_542
    assert reporte.advertencias["partidos completados sin box score"] == 6
    assert reporte.advertencias["equipo con dos partidos completados en la misma fecha"] == 1


@pytest.mark.parametrize("cambio, mensaje", [
    ({"pl": 100, "pv": 100}, "empate"),
    ({"pl": 30, "pv": 25}, "fuera de rango"),
    ({"pl": None, "pv": None}, "sin marcador"),
])
def test_reglas_bloqueantes(cambio, mensaje):
    partidos = [dict(VALIDOS[0], **cambio)] + VALIDOS[1:]
    with pytest.raises(DatosInvalidos, match=mensaje):
        validar_partidos(hacer_tabla(partidos))


def test_equipo_contra_si_mismo():
    tabla = hacer_tabla(VALIDOS)
    tabla.loc[0, "equipo_visitante_id"] = tabla.loc[0, "equipo_local_id"]
    with pytest.raises(DatosInvalidos, match="contra sí mismo"):
        validar_partidos(tabla)


def test_tiros_anotados_no_superan_intentados():
    tabla = hacer_tabla(VALIDOS)
    tabla.loc[0, "t3_anotados_local"] = 50
    with pytest.raises(DatosInvalidos, match="anotados mayores que intentados"):
        validar_partidos(tabla)


def test_partido_id_duplicado():
    tabla = hacer_tabla(VALIDOS)
    tabla.loc[1, "partido_id"] = tabla.loc[0, "partido_id"]
    with pytest.raises(DatosInvalidos, match="partido_id"):
        validar_partidos(tabla)


def test_pospuesto_con_marcador_cero_no_es_error():
    """ESPN da 0-0 a los partidos pospuestos: no se validan marcadores de partidos no jugados."""
    partidos = VALIDOS + [{"fecha": "2024-01-07", "local": 2, "visita": 1, "pl": 0, "pv": 0,
                           "completado": False}]
    reporte = validar_partidos(hacer_tabla(partidos))
    assert reporte.advertencias["partidos no completados (programados, pospuestos o cancelados)"] == 2


def test_copia_alterada_se_rechaza(snapshot, parametros, tmp_path):
    copia = tmp_path / "snapshot"
    shutil.copytree(parametros["datos"]["snapshot"], copia)
    with (copia / "partidos.csv.gz").open("ab") as archivo:
        archivo.write(b"\x00")
    with pytest.raises(datos.CopiaAlterada, match="partidos.csv.gz"):
        datos.cargar_snapshot(copia)
