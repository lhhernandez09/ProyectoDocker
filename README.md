# NBA Analytics: Docker + FastAPI + PostgreSQL + Dash

Prototipo que **obtiene** partidos de la NBA desde la API pública de ESPN, los **almacena** en
PostgreSQL, los **visualiza** en un dashboard de Dash y **predice** la probabilidad de que gane el
equipo local con un modelo registrado en MLflow. Corre en 4 contenedores Docker, más uno que
entrena el modelo en el primer arranque.

```
API de ESPN ──► api (FastAPI · Ubuntu) ──► db (PostgreSQL) ◄── api ◄── dash (Python-Dash) ◄── navegador
                    ▲ modelo champion
entrenamiento ──► mlflow (experimentos y registro de modelos)
```

## Arranque rápido

Requisitos: Docker Desktop iniciado (o Docker Engine con Compose v2) e Internet.

```bash
cp .env.example .env
```

```bash
docker compose up -d --build
```

```bash
docker compose ps
```

Con `make` (macOS y Linux), `make up` hace los dos primeros pasos y `make` lista los demás atajos.

| Servicio | URL |
|---|---|
| Dashboard (Dash) | http://localhost:8050 |
| API + documentación Swagger | http://localhost:8000/docs |
| MLflow (experimentos y modelos) | http://localhost:5001 |
| PostgreSQL (pgAdmin/DBeaver, opcional) | `127.0.0.1:5433`, base `nba`, usuario `nba_user` |

En el primer arranque la base se llena sola con la **copia fija** de `data/snapshot` (temporadas
2018-19 a 2026-27 hasta la fecha de corte), sin depender de ESPN, y el servicio `entrenamiento`
entrena y registra el modelo. Alrededor de un minuto después, el dashboard muestra las
predicciones. La API sincroniza al arrancar y cada hora los partidos de ayer, hoy y los próximos
7 días. Para traer otros días o temporadas, usa los botones del dashboard o el script:

```bash
docker compose exec api python -m scripts.cargar_datos partidos --desde 2026-12-01 --hasta 2026-12-07
```

## Datos: copia fija versionada

`data/snapshot/` guarda los datos con los que se analiza y entrena el modelo, para que cualquiera
obtenga exactamente los mismos resultados aunque ESPN cambie o bloquee su API (es una API no oficial).

| Archivo | Contenido |
|---|---|
| `*.csv.gz` | Una tabla por archivo (partidos, box score por equipo, puntos por periodo y catálogos) |
| `SHA256SUMS` | Huella SHA-256 de cada archivo |
| `MANIFEST.json` | Fecha de corte, filas por tabla y partidos por temporada |

Al crear la base, `db/init/03-snapshot.sh` verifica las huellas antes de cargar nada: si un archivo
fue alterado, la inicialización se detiene. Para verificarla a mano:

```bash
cd data/snapshot && shasum -a 256 -c SHA256SUMS
```

Para generar una copia nueva desde la base actual (la exportación es determinista: los mismos
datos producen los mismos bytes):

```bash
docker compose run --rm --no-deps --user "$(id -u):$(id -g)" -v "$PWD/data/snapshot:/salida" api python -m scripts.snapshot exportar --corte 2026-12-01
```

La copia solo se carga en una base **vacía**. Si ya tenías el proyecto corriendo, `docker compose down -v`
borra tu base y el siguiente `up` la crea de nuevo desde la copia.

## Análisis exploratorio

El notebook [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) revisa la calidad de los datos, la
ventaja de localía, los modelos de referencia y la fuga de información. Corre en un contenedor
opcional y solo lee la copia fija:

```bash
docker compose --profile eda up notebook
```

Abre el enlace `http://127.0.0.1:8888/lab?token=...` que aparece en la terminal. Para volver a
ejecutarlo completo sin abrir JupyterLab:

```bash
docker compose --profile eda run --rm notebook jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

## Validación de datos y características

El código de [`api/app/ml/`](api/app/ml) valida los datos con Pandera y construye las
características del modelo usando solo partidos anteriores a cada partido (sin fuga de
información). Los parámetros viven en [`api/params.yaml`](api/params.yaml) y el detalle está en
[`docs/02-validacion-y-caracteristicas.md`](docs/02-validacion-y-caracteristicas.md).

Reporte de validación y de características:

```bash
docker compose exec api python -m scripts.preparar_datos
```

Comprobar que las características calculadas desde la base (producción) coinciden con las de la
copia fija (entrenamiento):

```bash
docker compose exec api python -m scripts.preparar_datos --paridad
```

Pruebas automáticas (validación, características sin fuga, entrenamiento, registro, servicio,
monitoreo y reentrenamiento del modelo):

```bash
docker compose --profile test run --rm pruebas
```

## Entrenamiento y registro del modelo

[`scripts/entrenar.py`](api/scripts/entrenar.py) entrena 15 candidatos, elige el mejor con la
temporada de validación, lo evalúa una vez con la de prueba y registra todo en MLflow. El modelo
recibe el alias `champion` solo si cumple los criterios de éxito. Detalle y resultados en
[`docs/03-entrenamiento-y-evaluacion.md`](docs/03-entrenamiento-y-evaluacion.md).

```bash
docker compose exec api python -m scripts.entrenar
```

Con los mismos datos y parámetros se obtiene el mismo modelo y las mismas métricas. Para guardar
también el commit de Git en la corrida:

```bash
docker compose exec -e GIT_COMMIT="$(git rev-parse --short HEAD)" api python -m scripts.entrenar
```

Los resultados quedan en http://localhost:5001 (volumen `mlflow_datos`).

## Predicciones del modelo en producción

La API carga de MLflow el modelo con el alias `champion` y predice el próximo partido de cada
equipo con las características calculadas desde la base. Las predicciones se recalculan después
de cada ingesta, se guardan en la tabla `predicciones` y se muestran en el dashboard (sección
*Predicciones del modelo*). Detalle en [`docs/04-despliegue.md`](docs/04-despliegue.md).

| Endpoint | Qué devuelve |
|---|---|
| `GET /modelo` | Versión en producción, métricas de prueba y estado |
| `GET /predicciones?cuales=proximas` | Próximos partidos con su probabilidad (`terminadas`: con resultado y acierto) |
| `GET /predicciones/rendimiento?temporada=2027` | Acierto y log loss de los partidos ya jugados |
| `POST /modelo/recargar` | Vuelve a cargar el `champion` después de promover otra versión |

```bash
curl -s "http://localhost:8000/predicciones?cuales=proximas"
```

## Monitoreo del modelo

Compara el rendimiento en la temporada en curso con el de la evaluación, revisa la calibración y
mide con PSI si cambiaron las entradas del modelo frente al mismo tramo de las temporadas de
entrenamiento. También vigila que los datos estén al día y que todos los partidos terminados
tengan predicción. La API guarda un reporte diario en MLflow (experimento
`nba-gana-local-monitoreo`) y el dashboard lo muestra en *Monitoreo del modelo*. Detalle y
resultados en [`docs/05-monitoreo.md`](docs/05-monitoreo.md).

```bash
docker compose exec api python -m scripts.monitorear
```

| Endpoint | Qué devuelve |
|---|---|
| `GET /monitoreo` | Estado general, chequeos, deriva por entrada y rendimiento por semana |
| `POST /monitoreo/registrar` | Guarda el reporte actual como corrida de MLflow |

## Reentrenamiento (champion/challenger)

Cuando el monitoreo da alerta (como máximo una vez por semana), o a pedido, la API exporta de la
base una copia fija de los datos y entrena un *challenger* con una temporada más. Luego lo compara
con el *champion* en los mismos partidos de la temporada en curso y lo promueve solo si predice
mejor. La API carga el modelo nuevo de inmediato. La copia de datos, la comparación partido por
partido y la decisión quedan en MLflow (experimento `nba-gana-local-reentrenamiento`). Detalle y
resultados en [`docs/06-reentrenamiento.md`](docs/06-reentrenamiento.md).

```bash
docker compose exec api python -m scripts.reentrenar
```

Regresar a una versión anterior:

```bash
docker compose exec api python -m scripts.promover 1 --motivo "reversión"
```

| Endpoint | Qué hace |
|---|---|
| `POST /reentrenamiento` | Lanza un reentrenamiento en segundo plano |
| `GET /reentrenamiento` | Reentrenamiento en curso, último resultado e historial de intentos |

## Reproducibilidad y automatización

Cada imagen instala versiones exactas verificadas por huella SHA-256 (`requirements.txt`, generado
de `requirements.in` con pip-tools) sobre una imagen base fijada por su huella. Las pruebas fijan
los resultados documentados, y una prueba de humo levanta toda la pila desde cero en un proyecto
aparte y comprueba que reproduce el modelo, las predicciones y el reentrenamiento. GitHub Actions
corre ambas en cada push a `main` y en cada pull request. Detalle en
[`docs/07-automatizacion.md`](docs/07-automatizacion.md).

```bash
make pruebas
```

```bash
make humo
```

| Comando | Qué hace |
|---|---|
| `make ci` | Pruebas y prueba de humo, como GitHub Actions |
| `make entrenar`, `make monitorear`, `make reentrenar` | Los scripts del modelo sobre la pila levantada |
| `make promover VERSION=1 MOTIVO="reversión"` | Mueve el alias `champion` |
| `make dependencias` | Regenera los `requirements.txt` después de editar un `requirements.in` |

## Detener

```bash
docker compose down
```

`down` conserva los datos (volúmenes `pg_data` y `mlflow_datos`). `docker compose down -v` borra
también la base y el registro de MLflow.
