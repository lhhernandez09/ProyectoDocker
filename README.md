# NBA: probabilidad de victoria local con MLOps

Antes de cada partido de la NBA, el sistema estima la **probabilidad de que gane el equipo local**.
Obtiene los partidos de la API pública de ESPN, los guarda en PostgreSQL, entrena y registra el
modelo en MLflow, lo sirve con FastAPI y muestra las predicciones en un dashboard de Dash. Además
vigila el modelo en producción y, cuando detecta un cambio, entrena uno nuevo que solo lo reemplaza
si predice mejor. Todo corre en Docker Compose y se reproduce desde cero con un comando.

Proyecto final de *Ciencia de Datos y sus Metodologías*.

**Artículo en Medium:** _pendiente_

## Resultados

| | Valor |
|---|---|
| Modelo | Regresión logística con 16 características sin fuga de información (rating Elo, promedios de los últimos 10 partidos, descanso) |
| Prueba (temporada 2025-26, 1,322 partidos) | Log loss **0.6000**, acierto **68.4%**, calibración dentro de 4.3 puntos. Cumple los tres criterios de éxito fijados antes de entrenar |
| Modelos de referencia | Siempre gana el local 55.5%; mejor récord previo 66.6%; probabilidad constante log loss 0.687 |
| Producción (temporada 2026-27) | El monitoreo detectó deriva en las entradas; el reentrenamiento automático promovió un *challenger* con log loss 0.6250 contra 0.6266 en los mismos 325 partidos |

## Etapas de MLOps

[`docs/MLOPS.md`](docs/MLOPS.md) es el índice para evaluar el proyecto: por cada etapa, qué se hizo,
en qué archivos está, cómo comprobarlo y la evidencia (capturas, resultados y pruebas).

| Etapa | Implementación | Detalle |
|---|---|---|
| Definición del problema | Métricas, modelos de referencia y criterios de éxito | [docs/01](docs/01-definicion-del-problema.md) |
| Datos | ETL de ESPN; copia fija versionada con huellas SHA-256; EDA en Jupyter | [docs/01](docs/01-definicion-del-problema.md), [notebook](notebooks/01_eda.ipynb) |
| Validación y características | Pandera; características calculadas solo con partidos anteriores | [docs/02](docs/02-validacion-y-caracteristicas.md) |
| Entrenamiento, evaluación y registro | 15 candidatos, selección en validación, una evaluación en prueba, MLflow | [docs/03](docs/03-entrenamiento-y-evaluacion.md) |
| Despliegue | La API sirve el modelo `champion` y guarda cada predicción | [docs/04](docs/04-despliegue.md) |
| Monitoreo | Rendimiento, calibración, deriva (PSI), frescura y cobertura | [docs/05](docs/05-monitoreo.md) |
| Reentrenamiento | Champion/challenger automático ante una alerta, reversible | [docs/06](docs/06-reentrenamiento.md) |
| Reproducibilidad y automatización | Dependencias con huella, 67 pruebas, prueba de humo, `Makefile`, GitHub Actions | [docs/07](docs/07-automatizacion.md) |

## Arquitectura

```
navegador ──► dash (Dash) ──► api (FastAPI, Ubuntu 24.04) ──► db (PostgreSQL 17)
                                │   ▲                           ▲
    API de ESPN ◄── cada hora ──┘   │ modelo champion           └── data/snapshot (primer arranque)
                                    │
                             mlflow (experimentos y registro) ◄── entrenamiento (primer arranque)
                                    ▲
                                    └── monitoreo diario y reentrenamiento (los lanza la API)
```

| Servicio | Imagen | Función |
|---|---|---|
| `db` | `postgres:17` | Partidos, estadísticas, bitácora del ETL y bitácora de predicciones |
| `api` | `nba-api:local` (Ubuntu 24.04) | ETL de ESPN, API REST, predicciones, monitoreo y reentrenamiento |
| `mlflow` | `nba-mlflow:local` | Experimentos, artefactos y registro de modelos (alias `champion`) |
| `entrenamiento` | `nba-api:local` | Entrena y registra el primer modelo si no existe; después termina |
| `dash` | `nba-dash:local` | Dashboard; todo lo pide a la API |
| `notebook`, `pruebas` | opcionales | JupyterLab con el EDA y las pruebas automáticas |

Entrenamiento y servicio usan **la misma imagen**: las características se calculan con el mismo
código y las mismas versiones de las librerías.

## Requisitos

- Docker Desktop (o Docker Engine con Compose v2.24 o posterior), iniciado.
- Unos 4 GB de disco para las imágenes (6 GB con las opcionales).
- Puertos libres en `127.0.0.1`: 8050, 8000, 5001 y 5433.
- Internet para construir las imágenes (Docker Hub y PyPI). Para correr no hace falta: los datos
  vienen en el repositorio y ESPN solo se usa para traer partidos nuevos.
- Opcional: `make` (viene con macOS y Linux) para usar los atajos.

## Instalación y ejecución

```bash
git clone https://github.com/lhhernandez09/ProyectoDocker.git
```

```bash
cd ProyectoDocker
```

```bash
cp .env.example .env
```

(En PowerShell de Windows: `Copy-Item .env.example .env`.)

```bash
docker compose up -d --build
```

La primera construcción tarda unos minutos. Después:

1. `db` crea el esquema y carga la copia fija de `data/snapshot` (temporadas 2018-19 a 2026-27 hasta
   el 1 de diciembre de 2026), tras verificar sus huellas SHA-256.
2. `entrenamiento` entrena el modelo con esa copia, lo registra en MLflow como versión 1 con el
   alias `champion` y termina.
3. `api` carga el `champion`, calcula las predicciones y empieza a sincronizar con ESPN cada hora.

Alrededor de un minuto después de `up`, todo está listo:

| Servicio | URL |
|---|---|
| Dashboard | http://localhost:8050 |
| API y documentación Swagger | http://localhost:8000/docs |
| MLflow | http://localhost:5001 |
| PostgreSQL (opcional, pgAdmin o DBeaver) | `127.0.0.1:5433`, base `nba`, usuario `nba_user` |

```bash
docker compose ps -a
```

`db`, `mlflow` y `api` deben aparecer como `healthy` y `entrenamiento` como `Exited (0)`.

Con `make`, `make up` hace los dos últimos pasos y `make` lista los demás atajos.

### Configuración

`.env` (copiado de `.env.example`, no se sube al repositorio):

| Variable | Por omisión | Qué controla |
|---|---|---|
| `POSTGRES_PASSWORD` | clave de demostración | Contraseña de la base. Cámbiala **antes** del primer arranque |
| `SINCRONIZACION_MINUTOS` | 60 | Minutos entre sincronizaciones con ESPN; 0 la desactiva |
| `DIAS_PROXIMOS` | 7 | Días de calendario que se descargan para predecir |
| `ESPN_URL_BASE` | `https://site.web.api.espn.com/apis` | Host de la API de ESPN |
| `ZONA_HORARIA` | `America/Mexico_City` | Zona horaria del dashboard |

El experimento se configura en [`api/params.yaml`](api/params.yaml): población, división
temporal, parámetros del Elo, candidatos, criterios de éxito, umbrales de monitoreo y regla de
promoción.

## Reproducir los resultados

Las pruebas automáticas (sin red, en su propio contenedor) incluyen las que fijan los números de
la documentación:

```bash
make pruebas
```

La prueba de humo levanta toda la pila desde cero en un proyecto aparte (sin tocar la que esté
corriendo ni a ESPN) y comprueba el modelo (log loss 0.6000), las predicciones de producción (0.6266
en 311 partidos), el reentrenamiento (0.6253, promovido) y el dashboard. Al terminar borra todo:

```bash
make humo
```

Sin `make`: `docker compose --profile test run --rm pruebas` y `scripts/humo.sh`. GitHub Actions
corre ambas en cada push a `main` ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

Repetir el entrenamiento y ver sus métricas sin registrarlo:

```bash
docker compose exec api python -m scripts.entrenar --sin-registro
```

Mismos datos (`data/snapshot`), mismos parámetros (`api/params.yaml`), mismo código y mismas
dependencias (`requirements.txt` con huellas) dan el mismo modelo y las mismas métricas.

## Uso

### Dashboard

Muestra los partidos y estadísticas por equipo, y tres secciones del modelo: **Predicciones**
(próximos partidos y acierto de los ya jugados), **Monitoreo** (estado de cada chequeo, log loss por
semana y deriva) y **Reentrenamiento** (botón para lanzarlo, última comparación e historial).
Desde el dashboard también se pueden traer partidos de ESPN por fechas o temporadas.

### API

| Endpoint | Qué hace |
|---|---|
| `GET /modelo` | Modelo en producción: versión, métricas de prueba y estado |
| `GET /predicciones?cuales=proximas` | Próximos partidos con su probabilidad (`terminadas`: con resultado y acierto) |
| `GET /predicciones/rendimiento?temporada=2027` | Acierto y log loss de los partidos ya jugados |
| `GET /monitoreo` | Estado general, chequeos, deriva por entrada y rendimiento por semana |
| `POST /reentrenamiento` | Entrena un *challenger* y lo compara con el `champion` (en segundo plano) |
| `GET /reentrenamiento` | Reentrenamiento en curso, último resultado e historial |
| `POST /ingestas/partidos` | Trae de ESPN los partidos de un rango de fechas |

La lista completa, con ejemplos, está en Swagger: http://localhost:8000/docs.

### Scripts del modelo

| Comando | Qué hace |
|---|---|
| `make entrenar` | Entrena con la copia fija y registra en MLflow, con el commit actual |
| `make monitorear` | Reporte de monitoreo en la terminal (`ARGS=--registrar` lo guarda en MLflow) |
| `make reentrenar` | Challenger contra champion con los datos de la base |
| `make promover VERSION=1 MOTIVO="reversión"` | Mueve el alias `champion` a otra versión (reversión) |
| `make eda` | JupyterLab con el análisis exploratorio en http://localhost:8888 |
| `make verificar-copia` | Verifica las huellas y filas de la copia fija |
| `make dependencias` | Regenera los `requirements.txt` después de editar un `requirements.in` |

Los cuatro primeros equivalen a `docker compose exec api python -m scripts.<nombre>`; ver el
[`Makefile`](Makefile).

## Datos

[`data/snapshot/`](data/snapshot) guarda la copia fija con la que se analiza y entrena el modelo,
para obtener los mismos resultados aunque ESPN cambie o bloquee su API (es una API no oficial).

| Archivo | Contenido |
|---|---|
| `*.csv.gz` | Una tabla por archivo: partidos, box score por equipo, puntos por periodo y catálogos |
| `SHA256SUMS` | Huella SHA-256 de cada archivo |
| `MANIFEST.json` | Fecha de corte, filas por tabla y partidos por temporada |

Solo se carga en una base **vacía**. Para empezar de cero (borra la base y el registro de MLflow):

```bash
docker compose down -v
```

Generar una copia nueva desde la base actual (la exportación es determinista):

```bash
docker compose run --rm --no-deps --user "$(id -u):$(id -g)" -v "$PWD/data/snapshot:/salida" api python -m scripts.snapshot exportar --corte 2026-12-01
```

Los datos son resultados y estadísticas públicas de partidos por equipo; no incluyen datos
personales. El repositorio no contiene credenciales: `.env` está excluido y `.env.example` solo trae
claves de demostración para uso local.

## Estructura

```
├── api/             FastAPI, ETL, código del modelo (app/ml), scripts, pruebas y params.yaml
├── dash/            Dashboard
├── db/init/         Esquema, vistas y carga de la copia fija
├── mlflow/          Servidor de MLflow
├── notebooks/       Análisis exploratorio
├── data/snapshot/   Copia fija de los datos
├── docs/            Documentación por etapa, MLOPS.md, evidencias e imágenes
├── scripts/humo.sh  Prueba de punta a punta
├── compose.yaml     Orquestación (compose.humo.yaml: ajustes de la prueba de humo)
├── Makefile         Atajos
└── .github/         Integración continua
```

La [`GUIA.md`](GUIA.md) describe a detalle la arquitectura, la base de datos, la API y el
dashboard, con un guion para la demostración.

## Limitaciones

- El modelo no usa datos de jugadores (lesiones, descansos de estrellas, rotaciones), que deciden
  muchos partidos. Con estos datos se espera un acierto de alrededor de 65-70%.
- ESPN es una API no oficial: puede cambiar de formato o bloquear el acceso. La copia fija
  garantiza la reproducibilidad, pero la sincronización en vivo depende de ella.
- La unidad de reentrenamiento es la temporada: el siguiente reentrenamiento útil será cuando
  2027-28 tenga suficientes partidos.
- Detalle por etapa en la sección de limitaciones de cada documento de `docs/`.

## Detener

```bash
docker compose down
```

`down` conserva los datos (volúmenes `pg_data` y `mlflow_datos`); `down -v` los borra.
