# Etapas de MLOps: implementación y evidencias

Este documento es el índice para evaluar el proyecto. Por cada etapa del ciclo de vida dice qué se
hizo, en qué archivos está, cómo comprobarlo y dónde está la evidencia. El detalle de cada etapa
está en los documentos `docs/01` a `docs/07`.

**Problema.** Antes de cada partido de la NBA, estimar la probabilidad de que gane el equipo local.
Es una clasificación binaria con probabilidades: la métrica principal es la *log loss*, porque
importa que un 70% signifique de verdad 70%. Los datos vienen de la API pública de ESPN.

**Resultado.** Una regresión logística con 16 características sin fuga de información (Elo,
promedios móviles, descanso) obtiene log loss 0.6000 y 68.4% de acierto en la temporada de prueba
2025-26, y cumple los tres criterios de éxito definidos antes de entrenar. En producción
(2026-27) el monitoreo detectó un cambio en los datos, se reentrenó un *challenger* con una
temporada más y reemplazó al modelo original al predecir mejor los mismos 325 partidos.

## Resumen

| # | Etapa | Qué se hizo | Documento | Evidencia principal |
|---|---|---|---|---|
| 1 | Definición del problema | Formulación, métricas, modelos de referencia y criterios de éxito fijados antes de entrenar | [01](01-definicion-del-problema.md) | Tabla de *baselines* y criterios (sección 1.4 y 1.5) |
| 2 | Obtención de datos | ETL de ESPN a PostgreSQL, automático cada hora; copia fija versionada para reproducir | [01](01-definicion-del-problema.md), [README](../README.md#datos) | `data/snapshot/` con `MANIFEST.json` y `SHA256SUMS` |
| 3 | Análisis exploratorio | Calidad de datos, localía, señales previas al partido, fuga de información | [01](01-definicion-del-problema.md) (sección 1.7) | [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb), ejecutado |
| 4 | Validación de datos | Esquemas de Pandera: errores que detienen el pipeline y advertencias | [02](02-validacion-y-caracteristicas.md) | `test_validacion.py`; copia alterada rechazada |
| 5 | Ingeniería de características | Elo, promedios de 10 partidos, descanso; solo con partidos anteriores | [02](02-validacion-y-caracteristicas.md) | `test_caracteristicas.py` (perturbación de resultados futuros); paridad copia vs. base |
| 6 | Entrenamiento y experimentos | 15 candidatos, selección con validación, todo registrado en MLflow | [03](03-entrenamiento-y-evaluacion.md) | [MLflow: corridas](evidencias/mlflow-corridas.png), [corrida v1](evidencias/mlflow-corrida-v1.png) |
| 7 | Evaluación | Una sola evaluación en prueba contra los criterios y contra el Elo solo | [03](03-entrenamiento-y-evaluacion.md) (sección 3.5) | [Calibración](img/03-calibracion-prueba.png); log loss 0.6000 |
| 8 | Registro y versionado del modelo | Registro de modelos de MLflow, alias `champion`, etiquetas de datos, código y parámetros | [03](03-entrenamiento-y-evaluacion.md) (sección 3.6) | [MLflow: registro](evidencias/mlflow-registro.png) |
| 9 | Despliegue | La API sirve el `champion`, predice los próximos partidos y guarda cada predicción | [04](04-despliegue.md) | [Swagger](evidencias/swagger.png), [dashboard](evidencias/dashboard-predicciones.png) |
| 10 | Monitoreo | Rendimiento, calibración, deriva (PSI), frescura y cobertura; reporte diario en MLflow | [05](05-monitoreo.md) | [Deriva](img/05-deriva.png), [rendimiento semanal](img/05-rendimiento-semanal.png), [dashboard](evidencias/dashboard-monitoreo.png) |
| 11 | Reentrenamiento | Champion/challenger automático ante una alerta; promoción solo si mejora; reversible | [06](06-reentrenamiento.md) | [Intento en MLflow](evidencias/mlflow-reentrenamiento.png), [comparación](img/06-comparacion-semanal.png), [dashboard](evidencias/dashboard-reentrenamiento.png) |
| 12 | Reproducibilidad y automatización | Dependencias con huella, imágenes base fijadas, 67 pruebas, prueba de humo, `Makefile`, GitHub Actions | [07](07-automatizacion.md) | `make humo` (sección 7.4); [GitHub Actions en verde](evidencias/ci.png) |

## 1. Definición del problema

- **Qué:** clasificación binaria (gana el local o no) con salida de probabilidad. Población: temporada
  regular, Play-In y playoffs de 2018-19 a 2026-27; se excluyen pretemporada, All-Star y
  exhibiciones contra equipos que no son de la NBA.
- **Métricas:** log loss (principal), Brier, accuracy, ROC-AUC y desviación máxima de calibración.
- **Modelos de referencia**, medidos en la temporada de prueba antes de entrenar nada: siempre gana el
  local (55.5%), mejor récord previo (66.6%), probabilidad constante (log loss 0.687).
- **Criterios de éxito** fijados de antemano: log loss < 0.687, accuracy > 66.6%, calibración dentro
  de 5 puntos.
- **División temporal:** entrenamiento 2018-19 a 2023-24, validación 2024-25, prueba 2025-26,
  producción 2026-27. Nunca se usa el futuro para predecir el pasado.

Archivos: [`docs/01-definicion-del-problema.md`](01-definicion-del-problema.md),
[`api/params.yaml`](../api/params.yaml) (división y población).

## 2. Obtención de datos

- **ETL** en el contenedor `api` (Ubuntu 24.04): [`api/app/espn.py`](../api/app/espn.py) extrae,
  [`api/app/ingesta.py`](../api/app/ingesta.py) transforma y carga en PostgreSQL de forma
  idempotente, con una bitácora en la tabla `ingestas`. Se lanza desde el dashboard, desde Swagger,
  con [`scripts/cargar_datos.py`](../api/scripts/cargar_datos.py) o sola cada hora (ayer, hoy y los
  próximos 7 días).
- **Copia fija versionada** en [`data/snapshot/`](../data/snapshot): 11,251 partidos con corte al
  2026-12-01, exportados de forma determinista, con la huella SHA-256 de cada archivo. Al crear la
  base, [`db/init/03-snapshot.sh`](../db/init/03-snapshot.sh) verifica las huellas y la carga. Así
  el proyecto no depende de que ESPN responda igual (es una API no oficial).

Comprobar: `make verificar-copia`.

## 3. Análisis exploratorio

[`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb) corre en su propio contenedor (`make eda`) y
solo lee la copia fija. Hallazgos que guiaron las siguientes etapas: la localía se debilita en
2026-27 (51.4% contra ~55% histórico), el diferencial reciente es la señal más fuerte, el descanso
importa y usar estadísticas del propio partido infla el acierto de 63% a 80% (fuga de información).

## 4. Validación de datos

[`api/app/ml/validacion.py`](../api/app/ml/validacion.py) define esquemas de Pandera. Los errores
(llaves duplicadas, marcadores imposibles, un equipo contra sí mismo, tiros anotados mayores que
intentados) detienen el pipeline; las anomalías conocidas se reportan como advertencias. Una copia
cuyo contenido no coincide con su huella se rechaza.

Comprobar: `docker compose exec api python -m scripts.preparar_datos`. Pruebas:
[`test_validacion.py`](../api/tests/test_validacion.py).

## 5. Ingeniería de características

[`api/app/ml/caracteristicas.py`](../api/app/ml/caracteristicas.py) recorre los partidos en orden y,
para cada uno, **primero lee** el estado de cada equipo y **después lo actualiza** con el resultado.
Por construcción, ninguna característica usa el partido que se predice ni los posteriores. La misma
función prepara los datos del entrenamiento (copia fija) y los de producción (base de datos).

Evidencia:

- `test_sin_fuga_resultados_futuros_no_cambian_el_pasado`: cambiar resultados futuros no altera las
  características de partidos anteriores.
- `scripts.preparar_datos --paridad`: las características calculadas desde la base y desde la copia
  fija coinciden.

## 6. Entrenamiento y seguimiento de experimentos

[`api/app/ml/entrenamiento.py`](../api/app/ml/entrenamiento.py) entrena 15 candidatos (Elo solo,
regresión logística y *gradient boosting*, con dos conjuntos de columnas), elige el de menor log loss
en **validación** y lo reentrena con entrenamiento + validación. Todo con semilla fija y parámetros
versionados en [`api/params.yaml`](../api/params.yaml).

En MLflow quedan, por cada entrenamiento: parámetros, métricas de cada candidato (corridas hijas),
la versión y huella de los datos, la huella del código y de los parámetros, el commit de Git, el
reporte de validación, las gráficas de calibración y el modelo.

![Corridas de entrenamiento en MLflow](evidencias/mlflow-corridas.png)

![Corrida del modelo versión 1](evidencias/mlflow-corrida-v1.png)

Comprobar: `make entrenar ARGS=--sin-registro` reproduce las mismas métricas. Prueba:
`test_entrenamiento_reproducible`.

## 7. Evaluación

El elegido se evalúa **una sola vez** en la temporada de prueba (2025-26), que no participó en la
selección:

| Métrica | Modelo | Solo Elo | Criterio | ¿Cumple? |
|---|---|---|---|---|
| Log loss | **0.6000** | 0.6013 | < 0.687 | Sí |
| Accuracy | **68.4%** | 67.9% | > 66.6% | Sí |
| Calibración (desviación máxima) | **4.3 puntos** | 5.3 puntos | ≤ 5 puntos | Sí |

![Calibración en prueba](img/03-calibracion-prueba.png)

`test_la_prueba_no_influye_en_el_modelo` comprueba que invertir los resultados de la temporada de
prueba no cambia ni la selección ni el modelo final. `test_resultados_documentados` fija estos números: si cambian,
la prueba falla.

## 8. Registro y versionado del modelo

[`api/app/ml/registro.py`](../api/app/ml/registro.py) registra el modelo en el registro de MLflow
(`nba-gana-local`) y le asigna el alias `champion` **solo si cumple los criterios de éxito**. Cada
versión lleva etiquetas con su log loss de prueba, si cumplió los criterios y, cuando fue
`champion`, desde cuándo, hasta cuándo y por qué.

![Registro de modelos en MLflow](evidencias/mlflow-registro.png)

| Versión | Origen | Estado |
|---|---|---|
| 1 | Entrenamiento inicial con la copia fija (etapa 3) | `champion` hasta el 4 de diciembre de 2026 |
| 2 y 3 | Repeticiones del entrenamiento para comprobar la reproducibilidad (mismas métricas) | Sin alias |
| 4 | *Challenger* del reentrenamiento automático (etapa 6) | `champion` actual |

## 9. Despliegue

La API (FastAPI) descarga de MLflow el modelo con alias `champion` y, después de cada ingesta,
predice el próximo partido de cada equipo con las mismas funciones del entrenamiento (misma imagen
de Docker). Cada predicción se guarda en la tabla `predicciones` con la versión del modelo y sus
entradas. El dashboard (Dash) muestra las predicciones y su acierto.

![Endpoints de la API en Swagger](evidencias/swagger.png)

![Predicciones del modelo en el dashboard](evidencias/dashboard-predicciones.png)

**Evidencia del modelo desplegado funcionando** (API en vivo, 4 de diciembre de 2026):

```
$ curl -s localhost:8000/modelo
{"estado":"cargado","modelo":{"nombre":"nba-gana-local","version":4,"alias":"champion",
 "elegido":"regresion_logistica[diferencias](C=0.01)","datos_version":"2026-12-03", ...}}

$ curl -s "localhost:8000/predicciones?cuales=proximas"
[{"fecha":"2026-12-05","nota":"NBA Cup - Quarterfinals","local":"DET","visitante":"BOS",
  "prob_local":0.5746,"prob_visitante":0.4254,"origen":"previa","modelo_version":4, ...},
 {"fecha":"2026-12-05","nota":"NBA Cup - Quarterfinals","local":"POR","visitante":"MEM",
  "prob_local":0.6602,"prob_visitante":0.3398,"origen":"previa","modelo_version":4, ...}, ...]

$ curl -s "localhost:8000/predicciones/rendimiento?temporada=2027"
{"modelo":"nba-gana-local","version":4,"temporada":2027,
 "por_origen":[{"origen":"total","partidos":326,"accuracy":0.666,"log_loss":0.6248, ...}]}
```

(Respuestas recortadas y probabilidades redondeadas a 4 decimales.)

Detalle: [`docs/04-despliegue.md`](04-despliegue.md). Pruebas:
[`test_servicio.py`](../api/tests/test_servicio.py) (el modelo servido da exactamente las mismas
probabilidades que el entrenado).

## 10. Monitoreo

[`api/app/ml/monitoreo.py`](../api/app/ml/monitoreo.py) revisa cinco chequeos con umbrales de
advertencia y alerta: rendimiento contra la evaluación, calibración, deriva de cada entrada (PSI
contra el mismo tramo de las temporadas de entrenamiento), frescura de los datos y cobertura de
predicciones. La API guarda un reporte diario en MLflow (experimento `nba-gana-local-monitoreo`).

Resultado con el modelo v1 (2 de diciembre de 2026): **alerta**. La deriva de `dif_elo` llegó a PSI
0.262 y el rendimiento empeoró en las últimas semanas. Ese fue el disparador del reentrenamiento.

![Deriva de cada entrada](img/05-deriva.png)

![Log loss por semana en producción](img/05-rendimiento-semanal.png)

La sección del dashboard muestra el estado del modelo vigente. Tras el reemplazo, la versión 4 aún
tiene pocas predicciones propias y el monitoreo espera 100 para juzgarla:

![Monitoreo en el dashboard](evidencias/dashboard-monitoreo.png)

Detalle: [`docs/05-monitoreo.md`](05-monitoreo.md). Pruebas: escenarios simulados de deriva,
degradación y descalibración en [`test_monitoreo.py`](../api/tests/test_monitoreo.py).

## 11. Reentrenamiento

Cuando el monitoreo da alerta (como máximo una vez por semana), o a pedido, la API exporta de la base
una copia fija de los datos, entrena un *challenger* con una temporada más y lo compara con el
`champion` en **los mismos partidos** de la temporada en curso. Lo promueve solo si mejora la log
loss, si el intervalo de confianza de la diferencia descarta que sea peor por más de 0.01, si supera
a la probabilidad constante y si está calibrado. La API carga el modelo nuevo de inmediato, y
`make promover VERSION=1` lo revierte.

Resultado del reentrenamiento automático del 4 de diciembre de 2026:

| | Champion v1 | Challenger v4 |
|---|---|---|
| Entrenamiento | 2018-19 a 2023-24 (+ validación 2024-25) | 2018-19 a 2024-25 (+ validación 2025-26) |
| Log loss en 325 partidos de 2026-27 | 0.6266 | **0.6250** |
| Acierto | 65.5% | **66.5%** |
| Decisión | | **Promovido** (diferencia −0.0017, IC 95% −0.0051 a +0.0018) |

![Intento de reentrenamiento en MLflow](evidencias/mlflow-reentrenamiento.png)

![Corrida del challenger v4](evidencias/mlflow-corrida-v4.png)

![Comparación semanal champion contra challenger](img/06-comparacion-semanal.png)

![Reentrenamiento en el dashboard](evidencias/dashboard-reentrenamiento.png)

Detalle: [`docs/06-reentrenamiento.md`](06-reentrenamiento.md). Pruebas: regla de promoción, flujo
completo y reversión en [`test_reentrenamiento.py`](../api/tests/test_reentrenamiento.py).

## 12. Reproducibilidad y automatización

- **Datos:** copia fija con huellas SHA-256 (etapa 2).
- **Parámetros:** [`api/params.yaml`](../api/params.yaml), con su huella en cada corrida.
- **Código:** commit de Git y huella del código en cada corrida.
- **Software:** cada imagen instala versiones exactas verificadas por huella
  (`requirements.txt`, generado con pip-tools) sobre una imagen base fijada por su huella.
- **Entorno:** todo corre en Docker Compose; el primer `docker compose up` carga los datos, entrena
  y registra el modelo sin pasos manuales.
- **Pruebas:** 67 pruebas automáticas, incluidas las que fijan los resultados de este documento.
- **Prueba de humo:** `make humo` levanta toda la pila desde cero en un proyecto aparte y comprueba
  que reproduce el modelo (log loss 0.6000), las predicciones de producción (0.6266 en 311 partidos)
  y el reentrenamiento (0.6253, promovido). Tarda menos de un minuto sin contar la construcción.
- **Integración continua:** GitHub Actions corre lo mismo en cada push a `main` y en cada pull
  request, en una máquina limpia (amd64). La primera corrida pasó en 3 min 56 s:

![Corrida de GitHub Actions](evidencias/ci.png)

Detalle: [`docs/07-automatizacion.md`](07-automatizacion.md).

## Requisitos de la entrega: dónde está cada uno

| Requisito | Dónde |
|---|---|
| Código fuente | [`api/`](../api), [`dash/`](../dash), [`db/`](../db), [`mlflow/`](../mlflow), [`notebooks/`](../notebooks) |
| Obtención y procesamiento de datos | [`api/app/espn.py`](../api/app/espn.py), [`api/app/ingesta.py`](../api/app/ingesta.py), [`api/app/ml/`](../api/app/ml) (`datos`, `validacion`, `caracteristicas`, `preparacion`) |
| Entrenamiento y evaluación | [`api/app/ml/entrenamiento.py`](../api/app/ml/entrenamiento.py), [`api/scripts/entrenar.py`](../api/scripts/entrenar.py) |
| Configuración y dependencias | [`api/params.yaml`](../api/params.yaml), [`.env.example`](../.env.example), `*/requirements.in` y `*/requirements.txt` |
| Contenerización | Un `Dockerfile` por servicio y [`compose.yaml`](../compose.yaml) |
| Modelo entrenado o mecanismo para generarlo | El servicio `entrenamiento` lo genera en el primer arranque; `make entrenar` lo repite. El registro de MLflow guarda todas las versiones |
| README con instalación, configuración y ejecución | [`README.md`](../README.md) |
| Historial de cambios | Historial de Git, con commits por etapa |
| Sin credenciales ni datos personales | `.env` está en `.gitignore` y nunca entró al historial; `.env.example` solo trae claves de demostración locales; los datos son resultados públicos de partidos por equipo |
| Evidencias de las etapas de MLOps | Este documento, `docs/01` a `docs/07`, [`docs/evidencias/`](evidencias) y [`docs/img/`](img) |
| Evidencias del modelo desplegado | Sección 9 de este documento y [`docs/04-despliegue.md`](04-despliegue.md) |

## Cómo verificarlo (unos 10 minutos)

```bash
git clone <url-del-repositorio> && cd ProyectoDocker
```

```bash
cp .env.example .env
```

```bash
docker compose up -d --build
```

Después de un minuto: dashboard en http://localhost:8050, API en http://localhost:8000/docs y
MLflow en http://localhost:5001. Para comprobar los resultados:

```bash
make pruebas
```

```bash
make humo
```
