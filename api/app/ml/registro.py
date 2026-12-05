"""Registro del entrenamiento en MLflow: parámetros, métricas, artefactos, linaje y modelo.

Cada entrenamiento crea, en el experimento de params.yaml:
  - una corrida principal con los parámetros, las métricas del modelo elegido en prueba, los
    artefactos de evaluación y el modelo, y
  - una corrida anidada por candidato con sus métricas en validación.

El modelo se registra como una nueva versión de entrenamiento.modelo_registrado. Solo recibe el
alias "champion" (el que sirve la API) si cumple los criterios de éxito y no hay otro campeón,
o si se pide de forma explícita con promover=True. Un challenger del reentrenamiento (etapa 6) se
registra con decidir_alias=False: el alias lo decide la comparación con el champion
(reentrenamiento.py).
"""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
from mlflow import MlflowClient  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402

from . import datos  # noqa: E402
from .entrenamiento import OBJETIVO, ReferenciaElo, Resultado  # noqa: E402
from .preparacion import Preparacion  # noqa: E402

ALIAS_CAMPEON = "champion"
ALIAS_RETADOR = "challenger"
# Tipos que skops acepta al cargar el modelo, además de los de scikit-learn.
TIPOS_CONFIABLES = ["numpy.dtype", f"{ReferenciaElo.__module__}.{ReferenciaElo.__qualname__}"]


def huella_codigo() -> str:
    """SHA-256 del código de app/ml: identifica la versión del pipeline dentro de la imagen."""
    h = hashlib.sha256()
    for archivo in sorted(Path(__file__).parent.glob("*.py")):
        h.update(archivo.name.encode())
        h.update(archivo.read_bytes())
    return h.hexdigest()


def _aplanar(d: dict, prefijo: str = "") -> dict:
    plano = {}
    for clave, valor in d.items():
        nombre = f"{prefijo}{clave}"
        if isinstance(valor, dict):
            plano.update(_aplanar(valor, f"{nombre}."))
        else:
            plano[nombre] = json.dumps(valor) if isinstance(valor, list) else valor
    return plano


def _con_prefijo(prefijo: str, metricas: dict) -> dict:
    return {f"{prefijo}_{clave}": valor for clave, valor in metricas.items()}


def grafica_calibracion(resultado: Resultado, min_partidos: int):
    tabla = resultado.calibracion_prueba
    pocos = tabla["partidos"] < min_partidos
    figura, (ejes, barras) = plt.subplots(2, 1, figsize=(6, 7), sharex=True,
                                          gridspec_kw={"height_ratios": [3, 1]})
    ejes.fill_between([0, 1], [-0.05, 0.95], [0.05, 1.05], color="0.9", label="±5 puntos")
    ejes.plot([0, 1], [0, 1], color="0.5", linestyle="--", linewidth=1)
    ejes.plot(tabla["predicha"], tabla["observada"], color="#1f5fa8")
    ejes.scatter(tabla.loc[~pocos, "predicha"], tabla.loc[~pocos, "observada"], color="#1f5fa8",
                 zorder=3, label="modelo (prueba)")
    ejes.scatter(tabla.loc[pocos, "predicha"], tabla.loc[pocos, "observada"], facecolor="white",
                 edgecolor="#1f5fa8", zorder=3, label=f"menos de {min_partidos} partidos")
    ejes.set(xlim=(0, 1), ylim=(0, 1), ylabel="Frecuencia observada de victoria local",
             title=f"Calibración en prueba: {resultado.elegido.nombre}")
    ejes.legend(loc="upper left")
    barras.bar(tabla["desde"] + 0.05, tabla["partidos"], width=0.09, color="#1f5fa8")
    barras.set(xlabel="Probabilidad predicha de victoria local", ylabel="Partidos")
    figura.tight_layout()
    return figura


def campeon_actual(nombre: str, cliente: MlflowClient | None = None):
    """Versión del modelo con el alias champion, o None si no hay."""
    cliente = cliente or MlflowClient()
    try:
        return cliente.get_model_version_by_alias(nombre, ALIAS_CAMPEON)
    except MlflowException as error:
        if error.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise


def registrar(resultado: Resultado, prep: Preparacion, parametros: dict,
              promover: bool = False, *, rol: str = "inicial",
              directorio_datos: Path | None = None, etiquetas: dict | None = None,
              decidir_alias: bool = True) -> dict:
    """Registra el entrenamiento y el modelo. Devuelve los identificadores y la decisión.

    directorio_datos: copia fija con que se entrenó; se archiva completa en la corrida (artefacto
    datos/) para poder repetir el entrenamiento. Por omisión es la de params.yaml.
    """
    cfg = parametros["entrenamiento"]
    copia = Path(directorio_datos or parametros["datos"]["snapshot"])
    manifiesto = copia / "MANIFEST.json"
    corte = json.loads(manifiesto.read_text())["corte"] if manifiesto.exists() else ""
    mlflow.set_experiment(cfg["experimento"])

    nombre_corrida = f"{'entrenamiento' if rol == 'inicial' else rol} datos {prep.version_datos}"
    with mlflow.start_run(run_name=nombre_corrida) as corrida:
        mlflow.set_tags({
            "datos.version": prep.version_datos,
            "datos.corte": corte,
            "datos.manifiesto_sha256": datos.sha256(manifiesto) if manifiesto.exists() else "",
            "codigo.sha256": huella_codigo(),
            "params.sha256": datos.sha256(datos.PARAMETROS),
            "git.commit": os.environ.get("GIT_COMMIT", "desconocido"),
            "modelo.elegido": resultado.elegido.nombre,
            "modelo.rol": rol,
            **(etiquetas or {}),
        })
        mlflow.log_params(_aplanar({k: v for k, v in parametros.items() if k != "entrenamiento"}))
        mlflow.log_params({
            "elegido.tipo": resultado.elegido.tipo,
            "elegido.columnas": resultado.elegido.columnas,
            **{f"elegido.{k}": v for k, v in resultado.elegido.hiperparametros.items()},
            **{f"partidos.{k}": v for k, v in resultado.partidos.items()},
        })

        # Una corrida anidada por candidato, con sus métricas en validación.
        for fila in resultado.seleccion.itertuples(index=False):
            candidato = fila.definicion
            with mlflow.start_run(run_name=candidato.nombre, nested=True):
                mlflow.log_params({"tipo": candidato.tipo, "columnas": candidato.columnas,
                                   "n_columnas": fila.n_columnas, **candidato.hiperparametros})
                mlflow.log_metrics({f"val_{m}": getattr(fila, m) for m in
                                    ("log_loss", "brier", "accuracy", "roc_auc",
                                     "calibracion_max_desviacion", "ece")})
                mlflow.set_tag("elegido", str(candidato == resultado.elegido).lower())

        # Linaje: con qué datos se ajustó y con cuáles se evaluó.
        mlflow.log_input(mlflow.data.from_pandas(
            resultado.datos_ajuste, name=f"copia-{prep.version_datos}-entrenamiento+validacion",
            targets=OBJETIVO), context="entrenamiento")
        mlflow.log_input(mlflow.data.from_pandas(
            resultado.datos_prueba, name=f"copia-{prep.version_datos}-prueba",
            targets=OBJETIVO), context="prueba")

        ejemplo = resultado.datos_prueba[resultado.columnas].dropna().head(5)
        info = mlflow.sklearn.log_model(
            resultado.modelo,
            name="modelo",
            signature=infer_signature(ejemplo, resultado.modelo.predict_proba(ejemplo)),
            input_example=ejemplo,
            pyfunc_predict_fn="predict_proba",
            registered_model_name=cfg["modelo_registrado"],
            # Formato skops: al cargar solo se aceptan tipos conocidos (scikit-learn y estos).
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_SKOPS,
            skops_trusted_types=TIPOS_CONFIABLES,
        )

        elegido = resultado.seleccion.iloc[0]
        mlflow.log_metrics({
            **_con_prefijo("prueba", resultado.metricas_prueba),
            **_con_prefijo("ajuste", resultado.metricas_ajuste),
            **_con_prefijo("referencia_elo_prueba", resultado.referencia_prueba),
            "val_log_loss": float(elegido["log_loss"]),
            "val_accuracy": float(elegido["accuracy"]),
            "criterios_cumplidos": sum(c["cumple"] for c in resultado.criterios),
        }, model_id=info.model_id)

        with tempfile.TemporaryDirectory() as carpeta:
            carpeta = Path(carpeta)
            (resultado.seleccion.drop(columns="definicion")
             .to_csv(carpeta / "candidatos_validacion.csv", index=False, float_format="%.6f"))
            resultado.calibracion_prueba.to_csv(carpeta / "calibracion_prueba.csv", index=False,
                                                float_format="%.6f")
            resultado.importancia.to_csv(carpeta / "importancia_permutacion_prueba.csv",
                                         index=False, float_format="%.6f")
            (carpeta / "criterios_exito.json").write_text(
                json.dumps(resultado.criterios, indent=2, ensure_ascii=False, default=float))
            (carpeta / "reporte_validacion_datos.txt").write_text(prep.reporte.resumen() + "\n")
            figura = grafica_calibracion(resultado, cfg["calibracion"]["min_partidos"])
            figura.savefig(carpeta / "calibracion_prueba.png", dpi=120)
            plt.close(figura)
            mlflow.log_artifacts(str(carpeta), artifact_path="evaluacion")
        mlflow.log_artifact(str(datos.PARAMETROS), artifact_path="configuracion")
        if directorio_datos is not None:
            mlflow.log_artifacts(str(directorio_datos), artifact_path="datos")

    return _decidir_alias(resultado, info, cfg, corrida.info.run_id,
                          corrida.info.experiment_id, promover, decidir_alias)


def _decidir_alias(resultado: Resultado, info, cfg: dict, run_id: str, experimento_id: str,
                   promover: bool, decidir_alias: bool = True) -> dict:
    cliente = MlflowClient()
    nombre, version = cfg["modelo_registrado"], str(info.registered_model_version)
    m = resultado.metricas_prueba
    cliente.update_model_version(
        nombre, version,
        description=(f"{resultado.elegido.nombre}. Prueba: log loss {m['log_loss']:.4f}, "
                     f"accuracy {m['accuracy']:.3f}. Corrida {run_id}."))
    criterios = "cumple" if resultado.cumple_criterios else "no cumple"
    if not decidir_alias:  # challenger: la promoción la decide la comparación con el champion
        criterios += " (informativo: decide la comparación con el champion)"
    cliente.set_model_version_tag(nombre, version, "criterios_exito", criterios)
    cliente.set_model_version_tag(nombre, version, "prueba_log_loss", f"{m['log_loss']:.4f}")

    anterior = campeon_actual(nombre, cliente)
    if not decidir_alias:
        decision = "registrada sin cambiar el alias"
    elif not resultado.cumple_criterios:
        decision = "no se promueve: no cumple los criterios de éxito"
    elif anterior is not None and not promover:
        decision = (f"no se promueve: la versión {anterior.version} ya es {ALIAS_CAMPEON} "
                    "(usa --promover para reemplazarla)")
    else:
        cliente.set_registered_model_alias(nombre, ALIAS_CAMPEON, version)
        decision = f"promovida a {ALIAS_CAMPEON}"
    return {"run_id": run_id, "experimento_id": experimento_id, "modelo": nombre,
            "version": version, "model_uri": info.model_uri, "decision": decision}
