"""Pruebas del reentrenamiento champion/challenger con la copia fija y un MLflow temporal."""
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.ml import reentrenamiento as re
from app.ml import registro

DIVISION_CAMPEON = {"entrenamiento": [2019, 2024], "validacion": [2025, 2025],
                    "prueba": [2026, 2026]}


# --- Reglas -------------------------------------------------------------------------------------

def test_division_del_challenger_avanza_una_temporada():
    assert re.division_challenger(DIVISION_CAMPEON, 2027, 2019) == {
        "entrenamiento": [2019, 2025], "validacion": [2026, 2026], "prueba": [2027, 2027]}
    assert re.division_challenger(DIVISION_CAMPEON, 2028, 2019)["prueba"] == [2028, 2028]
    # El champion ya se evaluó con la temporada en curso: no hay nada nuevo que aprender.
    assert re.division_challenger(DIVISION_CAMPEON, 2026, 2019) is None


def comparacion(campeon=0.62, retador=0.61, ic_superior=0.0, z=-1.0, n=300):
    return {"partidos": n, "campeon": {"log_loss": campeon, "z": -1.0},
            "challenger": {"log_loss": retador, "z": z},
            "ic95": [retador - campeon - 0.01, ic_superior]}


@pytest.mark.parametrize("caso, promueve, texto", [
    (comparacion(), True, "Se promueve"),
    (comparacion(retador=0.625), False, "no mejora al del champion"),
    (comparacion(retador=0.62), False, "no mejora al del champion"),  # empate: se queda el champion
    (comparacion(ic_superior=0.02), False, "podría ser peor"),
    (comparacion(campeon=0.70, retador=0.69), False, "probabilidad constante"),
    (comparacion(z=-3.5), False, "descalibrado"),
])
def test_regla_de_promocion(parametros, caso, promueve, texto):
    decision, motivo = re.decidir(caso, parametros["reentrenamiento"],
                                  parametros["entrenamiento"]["criterios"]["log_loss_max"])
    assert decision is promueve
    assert texto in motivo


def test_un_challenger_identico_no_se_promueve(prep, resultado, parametros):
    """Mismos partidos y mismo modelo: diferencia exactamente 0, y el champion se queda."""
    modelo = SimpleNamespace(modelo=resultado.modelo, columnas=resultado.columnas)
    c = prep.caracteristicas
    partidos = c[c["completado"] & (c["temporada"] == 2026)]
    comp = re.comparar(modelo, modelo, partidos)
    assert comp["partidos"] == len(partidos)
    assert comp["diferencia_log_loss"] == 0 and comp["ic95"] == [0, 0]
    assert comp["campeon"]["log_loss"] == pytest.approx(resultado.metricas_prueba["log_loss"],
                                                        abs=1e-9)
    assert not re.decidir(comp, parametros["reentrenamiento"], 0.687)[0]


# --- Flujo completo -------------------------------------------------------------------------------

@pytest.fixture
def con_campeon(mlflow_local, resultado, prep, parametros):
    """MLflow temporal con el modelo de la etapa 3 como champion (versión 1)."""
    registro.registrar(resultado, prep, parametros)
    return mlflow_local.MlflowClient(), parametros["entrenamiento"]["modelo_registrado"]


def test_challenger_gana_se_promueve_y_se_puede_revertir(con_campeon, parametros):
    cliente, nombre = con_campeon
    copia = Path(parametros["datos"]["snapshot"])
    intento = re.reentrenar(copia, parametros, disparador="prueba")

    # Champion v1 (2019-2025) contra challenger (2019-2026) en los 311 partidos de 2026-27 que
    # trae la copia fija: el challenger mejora el log loss y pasa la regla.
    assert intento["division_challenger"] == {
        "entrenamiento": [2019, 2025], "validacion": [2026, 2026], "prueba": [2027, 2027]}
    comp = intento["comparacion"]
    assert comp["partidos"] == 311
    assert comp["challenger"]["log_loss"] < comp["campeon"]["log_loss"]
    # Los números de docs/06 (sección "Con la copia fija").
    assert comp["campeon"]["log_loss"] == pytest.approx(0.6266, abs=5e-4)
    assert comp["challenger"]["log_loss"] == pytest.approx(0.6253, abs=5e-4)
    assert intento["decision"] == "promovido"
    assert intento["challenger_version"] == 2

    assert str(registro.campeon_actual(nombre, cliente).version) == "2"
    assert "champion.hasta" in cliente.get_model_version(nombre, "1").tags
    assert cliente.get_model_version(nombre, "2").tags["comparacion"] == "promovido"
    corrida_challenger = cliente.get_run(intento["challenger_run_id"])
    assert corrida_challenger.data.tags["modelo.rol"] == "challenger"
    assert corrida_challenger.data.tags["datos.corte"] == "2026-12-01"
    # La copia de datos queda archivada con el challenger: el entrenamiento se puede repetir.
    archivos = {a.path for a in cliente.list_artifacts(intento["challenger_run_id"], "datos")}
    assert {"datos/MANIFEST.json", "datos/SHA256SUMS", "datos/partidos.csv.gz"} <= archivos

    corrida = cliente.get_run(intento["run_id"])
    assert corrida.data.tags["decision"] == "promovido"
    assert corrida.data.metrics["promovido"] == 1
    assert corrida.data.metrics["diferencia_log_loss"] < 0
    artefactos = {a.path for a in cliente.list_artifacts(intento["run_id"])}
    assert {"comparacion_partidos.csv", "comparacion_semanal.png", "intento.json"} <= artefactos

    # Repetirlo no cambia nada: el nuevo champion ya se evaluó con 2026-27.
    repetido = re.reentrenar(copia, parametros, disparador="prueba")
    assert repetido["decision"] == "sin_temporadas_nuevas"
    assert repetido["challenger_version"] is None
    assert len(cliente.search_model_versions(f"name='{nombre}'")) == 2

    # Reversión: el alias regresa a la versión 1.
    assert re.promover(nombre, 1, "reversión de prueba", cliente) == "2"
    assert str(registro.campeon_actual(nombre, cliente).version) == "1"


def test_challenger_que_no_mejora_lo_suficiente_no_reemplaza(con_campeon, parametros):
    cliente, nombre = con_campeon
    copia = Path(parametros["datos"]["snapshot"])
    exigente = copy.deepcopy(parametros)
    exigente["reentrenamiento"]["promocion"]["mejora_minima_log_loss"] = 0.01
    intento = re.reentrenar(copia, exigente, disparador="prueba")
    assert intento["decision"] == "no_promovido"
    assert str(registro.campeon_actual(nombre, cliente).version) == "1"
    # Queda registrado como challenger, para revisarlo.
    assert str(cliente.get_model_version_by_alias(nombre, registro.ALIAS_RETADOR).version) == "2"

    # Con pocos partidos terminados de la temporada en curso, ni siquiera se entrena.
    paciente = copy.deepcopy(parametros)
    paciente["reentrenamiento"]["min_partidos_comparacion"] = 1000
    pospuesto = re.reentrenar(copia, paciente, disparador="prueba")
    assert pospuesto["decision"] == "pospuesto"
    assert len(cliente.search_model_versions(f"name='{nombre}'")) == 2


def test_api_reentrenamiento_sin_modelo():
    from fastapi.testclient import TestClient

    from app.main import app
    cliente = TestClient(app)  # sin "with": no abre la base de datos
    assert cliente.post("/reentrenamiento").status_code == 503
    assert cliente.get("/reentrenamiento").json()["en_curso"] is None
