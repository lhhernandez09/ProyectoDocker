# 7. Reproducibilidad y automatización

Séptima etapa del ciclo de MLOps: que cualquiera con Docker obtenga **el mismo sistema y los mismos
resultados**, y que cada cambio se compruebe solo. Las etapas anteriores ya fijaban los datos
(copia fija con huellas SHA-256, docs/02), los parámetros (`api/params.yaml`) y el código (commit en
cada corrida de MLflow). Aquí se fija lo que faltaba, el software, y se automatizan las
comprobaciones.

## 7.1 Piezas

| Pieza | Qué hace |
|---|---|
| `*/requirements.in` | Lo que necesita cada imagen, escrito a mano (rangos de versiones) |
| `*/requirements.txt` | Archivo de bloqueo generado: versión exacta y huella SHA-256 de **todos** los paquetes, incluidos los indirectos |
| `*/Dockerfile`, `compose.yaml` | Imágenes base fijadas por su huella; instalación que rechaza cualquier archivo distinto |
| [`api/tests/`](../api/tests) | 67 pruebas automáticas (pytest), incluidas las que fijan los resultados documentados |
| [`scripts/humo.sh`](../scripts/humo.sh) + [`compose.humo.yaml`](../compose.humo.yaml) | Prueba de punta a punta: levanta toda la pila aislada y revisa resultados, reentrenamiento y dashboard |
| [`Makefile`](../Makefile) | Atajos para levantar, probar, entrenar, monitorear, reentrenar y regenerar dependencias |
| [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | Integración continua en GitHub Actions: lo mismo que `make ci` en una máquina limpia |

## 7.2 Dependencias fijadas

Antes, `requirements.txt` tenía rangos (`pandas>=2.2,<3`): construir la imagen otro día podía
instalar otras versiones y cambiar los resultados sin que nadie tocara el código. Ahora hay dos
archivos por imagen:

- **`requirements.in`**: lo que el proyecto usa directamente, con rangos. Es el que se edita.
- **`requirements.txt`**: lo genera [pip-tools](https://pip-tools.readthedocs.io/) con
  `make dependencias`. Lista cada paquete (también los que se instalan como dependencia de otro)
  con su versión exacta y las huellas SHA-256 de sus archivos publicados en PyPI.

| Imagen | Paquetes directos (`.in`) | Paquetes fijados (`.txt`) | Huellas |
|---|---|---|---|
| `api` | 14 | 76 | 1,765 |
| `api` (etapa de pruebas, `requirements-dev`) | 1 (pytest) | 5 adicionales | 10 |
| `dash` | 6 | 29 | 494 |
| `mlflow` | 1 | 89 | 2,344 |
| `notebooks` | 6 | 100 | 1,579 |

Cada imagen instala así:

```dockerfile
COPY requirements.txt .
RUN pip install --no-cache-dir --require-hashes --no-deps -r requirements.txt \
    && pip check
```

- `--require-hashes`: pip calcula la huella de cada archivo que descarga y la compara con la del
  archivo de bloqueo. Si alguien reemplazó un paquete en PyPI o en un espejo, la construcción falla.
- `--no-deps`: no instala nada que no esté en la lista; la lista tiene que estar completa.
- `pip check`: confirma que las versiones instaladas son compatibles entre sí.

Las huellas cubren los archivos de todas las plataformas, así que el mismo `requirements.txt` sirve
en una Mac con procesador Apple (arm64) y en el servidor de GitHub Actions (amd64).

**Imágenes base.** `ubuntu:24.04`, `python:3.12-slim` y `postgres:17` son etiquetas que su autor
vuelve a publicar con cada actualización. Ahora se usan por su huella:

| Imagen | Dónde | Huella (índice multiplataforma) |
|---|---|---|
| `ubuntu:24.04` | `api/Dockerfile` | `sha256:261d8cb4…5124e2` |
| `python:3.12-slim` | `dash`, `mlflow`, `notebooks`, `Makefile` | `sha256:5b5fe805…c15016` |
| `postgres:17` | `compose.yaml` | `sha256:dca7512a…cfdcd3` |

La huella es la del índice que agrupa las variantes amd64 y arm64, por eso sigue funcionando en
ambas arquitecturas.

**Actualizar.** Para agregar un paquete se edita el `.in` y se corre `make dependencias`; las
versiones ya fijadas no cambian. `make dependencias ACTUALIZAR=--upgrade` sube todo a la última
versión compatible con los rangos. En ambos casos el cambio queda en el diff de `requirements.txt`,
y las pruebas y la prueba de humo dicen si algo se rompió. Si alguien edita un `.in` y olvida
regenerar, el trabajo `dependencias` de GitHub Actions falla.

## 7.3 Pruebas automáticas

67 pruebas en su propio contenedor (`pruebas`, etapa `pruebas` de `api/Dockerfile`), **sin red**
(`network_mode: none`): no dependen de ESPN, de la base ni del servidor de MLflow (usan uno temporal
en una carpeta).

| Archivo | Qué comprueba |
|---|---|
| `test_validacion.py` | Reglas de Pandera, copia alterada rechazada (docs/02) |
| `test_caracteristicas.py` | Sin fuga de información, Elo, descanso, promedios, sede neutral (docs/02) |
| `test_entrenamiento.py` | Métricas, la prueba no influye en la selección, reproducibilidad, registro y promoción (docs/03) |
| `test_servicio.py` | El modelo servido es el entrenado; la API responde sin modelo (docs/04) |
| `test_monitoreo.py` | PSI, calibración, escenarios simulados de deriva y degradación (docs/05) |
| `test_reentrenamiento.py` | Regla de promoción, flujo champion/challenger completo y reversión (docs/06) |

Nuevas en esta etapa, **pruebas de regresión de los resultados documentados**: con la copia fija,
el modelo elegido debe ser `regresion_logistica[diferencias](C=1.0)` con log loss 0.6000 y accuracy
68.4% en prueba (docs/03, sección 3.5), y la comparación champion/challenger debe dar 0.6266 contra
0.6253 en 311 partidos (docs/06). Si un cambio de código o de dependencias mueve esos números, la
prueba falla y obliga a revisarlo y a actualizar la documentación. La tolerancia (±0.0005) solo
cubre diferencias de redondeo entre procesadores.

```
$ make pruebas
...................................................................      [100%]
67 passed, 1 warning in 52.67s
```

## 7.4 Prueba de humo de punta a punta

Las pruebas unitarias no levantan contenedores. `scripts/humo.sh` (`make humo`) comprueba que el
sistema completo funcione como lo usaría alguien que clona el repositorio:

1. Levanta `db`, `mlflow`, `entrenamiento`, `api` y `dash` en un **proyecto de Compose aparte**
   (`nba-humo`) con [`compose.humo.yaml`](../compose.humo.yaml): contenedores y volúmenes propios,
   sin puertos publicados y sin sincronización con ESPN. No interfiere con la pila que esté
   corriendo y todo sale de la copia fija.
2. Espera a que `entrenamiento` termine sin error y a que la API cargue el champion.
3. Compara con lo documentado: versión 1, datos 2026-12-01, modelo elegido, log loss de prueba
   0.6000, alias `champion` en MLflow, 311 partidos de 2026-27 con predicción y log loss 0.6266, y
   reporte de monitoreo.
4. Lanza `POST /reentrenamiento` y revisa el resultado documentado en docs/06: el challenger se
   promueve con log loss 0.6253 contra 0.6266 en los mismos 311 partidos, el intento queda en el
   historial de MLflow y la API pasa a servir la versión 2. La temporada en curso se deduce de los
   datos, no del reloj, así que con la copia fija el resultado es siempre el mismo.
5. Revisa que el dashboard responda.
6. Borra los contenedores y volúmenes del proyecto de humo. Si algo falla, antes muestra el estado
   de los contenedores y sus bitácoras.

```
$ make humo
== Levantando la pila (proyecto nba-humo, commit 356d473) (0 s)
== Esperando al servicio entrenamiento (13 s)
MLflow: modelo nba-gana-local versión 1: promovida a champion
== Revisando la API, MLflow y el dashboard desde dentro de la red de la pila (23 s)
  ok    GET /salud
  ok    champion: versión 1 del registro: 1
  ok    datos: copia fija 2026-12-01: 2026-12-01
  ok    modelo elegido en validación: regresion_logistica[diferencias](C=1.0)
  ok    log loss en prueba ≈ 0.6000: 0.6000
  ok    alias champion en MLflow: 1
  ok    partidos terminados de 2026-27 con predicción: 311
  ok    log loss en producción ≈ 0.6266: 0.6266
  ok    reporte de monitoreo: alerta
  ok    POST /reentrenamiento
  ok    reentrenamiento sin errores
        Se promueve: log loss 0.6253 contra 0.6266 del champion en 311 partidos
  ok    challenger promovido: promovido
  ok    comparados en los mismos partidos de 2026-27: 311
  ok    log loss del challenger ≈ 0.6253: 0.6253
  ok    intento en el historial de MLflow
  ok    la API sirve al nuevo champion (versión 2): 2
  ok    dashboard: página
  ok    dashboard: layout
== Prueba de humo superada (56 s)
```

Desde cero (base vacía, MLflow vacío) hasta un modelo entrenado, servido, monitoreado y
reemplazado por un challenger toma menos de un minuto, sin contar la construcción de las imágenes.
Es la prueba de que el sistema es reproducible: los números coinciden con los de las etapas 3 y 6.

## 7.5 Makefile

`make` sin argumentos lista los comandos. Solo hacen falta Docker y `make` (viene con macOS y Linux;
en Windows, con WSL o Git Bash).

| Comando | Qué hace |
|---|---|
| `make up` | Crea `.env` si falta, construye y levanta la pila |
| `make down` / `make borrar-todo` | Detiene la pila; la segunda borra también la base y MLflow |
| `make ps`, `make logs SERVICIO=api` | Estado y bitácoras |
| `make pruebas` | Pruebas automáticas en su contenedor |
| `make humo` | Prueba de punta a punta (`CONSTRUIR=0` usa las imágenes ya construidas) |
| `make ci` | Pruebas y prueba de humo, como GitHub Actions |
| `make entrenar` | Entrena con la copia fija y registra en MLflow con el commit actual |
| `make monitorear ARGS=--registrar` | Reporte de monitoreo (y lo guarda en MLflow) |
| `make reentrenar` | Challenger contra champion con los datos de la base |
| `make promover VERSION=1 MOTIVO="reversión"` | Mueve el alias `champion` (reversión) |
| `make eda` | JupyterLab con el análisis exploratorio |
| `make dependencias` | Regenera los `requirements.txt` desde los `.in` |
| `make verificar-copia` | Verifica las huellas y filas de `data/snapshot` |

## 7.6 Integración continua (GitHub Actions)

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) corre en cada `push` a `main`, en cada
*pull request* y a mano (pestaña **Actions** del repositorio > **CI** > **Run workflow**). Tiene dos
trabajos que corren en paralelo en una máquina Ubuntu 24.04 limpia:

| Trabajo | Pasos |
|---|---|
| **Pruebas y prueba de humo** | Copia `.env.example` a `.env`; construye las cinco imágenes del proyecto (incluidas `pruebas` y `notebook`) con la instalación verificada por huella; corre las 67 pruebas; corre `scripts/humo.sh` |
| **Archivos de dependencias al día** | Corre `make dependencias` y falla si los `requirements.txt` cambian |

- **Sin secretos.** No usa credenciales: las claves de `.env.example` son de demostración y solo
  existen dentro de la máquina de CI. Nada sale a ESPN.
- **Acción fijada por su commit** (`actions/checkout@3d3c42e…`, v7.0.1): una etiqueta se puede
  mover, un commit no.
- **Permisos de solo lectura** (`contents: read`) y cancelación de corridas viejas de la misma rama.

Una marca verde en el commit indica que, en una máquina que nunca vio el proyecto, las imágenes se
construyeron con exactamente las dependencias fijadas, las pruebas pasaron y el sistema completo
reprodujo los resultados documentados.

**Primera corrida** (push de esta etapa a `main`, 4 de diciembre de 2026): los dos trabajos en verde
en 3 min 56 s. Fue también la primera construcción en amd64: el mismo `requirements.txt` generado
en una Mac arm64 instaló sin cambios.

| Paso | Duración |
|---|---|
| Construir las cinco imágenes | 1 min 17 s |
| Pruebas automáticas (67) | 1 min 8 s |
| Prueba de humo de punta a punta | 1 min 21 s |
| Regenerar y comparar los `requirements.txt` (trabajo aparte) | 24 s |

![Corrida de GitHub Actions](evidencias/ci.png)

## 7.7 Evidencia

| Evidencia | Dónde |
|---|---|
| Archivos de bloqueo con huellas | `api/`, `dash/`, `mlflow/`, `notebooks/` → `requirements.txt` |
| Imágenes base por huella | `FROM` de cada `Dockerfile`; `image:` de `db` en `compose.yaml` |
| Pruebas que pasan | `make pruebas` (salida en la sección 7.3) |
| Pila completa reproducida desde cero | `make humo` (salida en la sección 7.4) |
| Corridas de integración continua | Pestaña **Actions** del repositorio en GitHub; [captura de la primera](evidencias/ci.png) |

## 7.8 Limitaciones

- **Paquetes del sistema.** En `api/Dockerfile`, `apt-get install python3 curl ...` instala la
  versión vigente en los repositorios de Ubuntu al construir. La imagen base está fijada, pero esas
  actualizaciones de seguridad pueden cambiar entre construcciones. Las pruebas de regresión
  detectarían si eso moviera los resultados.
- **El ETL contra ESPN no se prueba en CI**, a propósito: depende de una API no oficial que puede
  fallar o bloquear (ver docs/01). La paridad entre datos de la base y de la copia se revisa con
  `scripts.preparar_datos --paridad`.
- **Las dependencias fijadas no se actualizan solas.** Hay que correr
  `make dependencias ACTUALIZAR=--upgrade` de vez en cuando para recibir correcciones de seguridad
  (o configurar Dependabot, que entiende los archivos de pip-tools).

## 7.9 Cómo usarlo

```bash
make pruebas
```

```bash
make humo
```

```bash
make ci
```

Después de editar un `requirements.in`:

```bash
make dependencias
```
