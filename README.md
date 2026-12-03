# NBA Analytics: Docker + FastAPI + PostgreSQL + Dash

Prototipo que **obtiene** partidos de la NBA desde la API pública de ESPN, los **almacena** en
PostgreSQL y los **visualiza** en un dashboard de Dash. Corre en 3 contenedores Docker.

```
API de ESPN ──► api (FastAPI · Ubuntu) ──► db (PostgreSQL) ◄── api ◄── dash (Python-Dash) ◄── navegador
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

| Servicio | URL |
|---|---|
| Dashboard (Dash) | http://localhost:8050 |
| API + documentación Swagger | http://localhost:8000/docs |
| PostgreSQL (pgAdmin/DBeaver, opcional) | `127.0.0.1:5433`, base `nba`, usuario `nba_user` |

En el primer arranque la base se llena sola con la **copia fija** de `data/snapshot` (temporadas
2018-19 a 2026-27 hasta la fecha de corte), sin depender de ESPN. Después, la API sincroniza cada
hora los partidos de ayer y hoy. Para traer otros días o temporadas, usa los botones del dashboard
o el script:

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

Pruebas automáticas (validación, cálculo de características y prueba anti-fuga):

```bash
docker compose --profile test run --rm pruebas
```

## Detener

```bash
docker compose down
```

`down` conserva los datos (volumen `pg_data`). `docker compose down -v` borra también la base.
