# 4. Despliegue del modelo

Cuarta etapa del ciclo de MLOps: poner el modelo a trabajar con datos nuevos. La API descarga de
MLflow el modelo con el alias `champion`, calcula las características de los próximos partidos
**con el mismo código del entrenamiento**, guarda cada predicción en PostgreSQL y la sirve al
dashboard.

## 4.1 Arquitectura

```
                     ┌─ entrenamiento (una vez) ─► mlflow: versión 1, alias champion
data/snapshot ───────┘                                     │ descarga el champion
                                                           ▼
ESPN ─► api (ETL) ─► db ─► api: características ─► modelo ─► tabla predicciones ─► /predicciones ─► dash
```

| Pieza | Qué hace |
|---|---|
| Servicio `entrenamiento` ([`compose.yaml`](../compose.yaml)) | En el primer arranque entrena y registra el modelo si MLflow no tiene `champion`; después sale de inmediato |
| [`api/app/ml/servicio.py`](../api/app/ml/servicio.py) | Descarga el `champion` de MLflow, lee de su firma las columnas que espera y predice |
| [`api/app/predicciones.py`](../api/app/predicciones.py) | Decide qué partidos se predicen, guarda la bitácora y mantiene el modelo en memoria |
| [`api/app/main.py`](../api/app/main.py) | Endpoints `/modelo` y `/predicciones`; carga el modelo al arrancar |
| [`dash/app.py`](../dash/app.py) | Sección *Predicciones del modelo* |

## 4.2 Primer arranque: del repositorio a predicciones sin pasos manuales

`docker compose up -d --build` en un clon nuevo:

1. `db` se crea y carga la copia fija (`data/snapshot`).
2. `mlflow` arranca con el registro vacío.
3. `entrenamiento` ve que no hay `champion`, entrena con la copia fija (etapa 3), registra la
   versión 1 y la promueve. Termina con código 0.
4. `api` arranca sin esperar al entrenamiento: los datos y el dashboard funcionan desde el inicio.
   Intenta cargar el modelo cada 30 s; cuando lo encuentra, calcula las predicciones.

En los siguientes arranques, `entrenamiento` encuentra el `champion` y no vuelve a entrenar:

```
MLflow ya tiene nba-gana-local versión 1 como champion: no hace falta entrenar.
```

## 4.3 Carga del modelo

- La API carga la versión con el alias `champion`, no "la última": publicar una versión nueva en
  MLflow no cambia lo que se sirve hasta que se mueve el alias.
- Las columnas de entrada salen de la **firma** registrada con el modelo. Si el código de
  características y el modelo no coincidieran, la predicción fallaría en lugar de dar un resultado
  equivocado.
- El modelo vive en memoria. `POST /modelo/recargar` lo vuelve a descargar (por ejemplo, después de
  promover otra versión) y recalcula las predicciones.
- Si MLflow no responde o no hay `champion`, la API sigue funcionando; `/modelo` lo informa y
  `/predicciones` usa la última versión con predicciones guardadas.

## 4.4 Qué partidos se predicen y cuándo

Las predicciones se recalculan **al arrancar** y **después de cada ingesta** (la automática, cada
hora, y las que se lanzan desde el dashboard o Swagger). La sincronización automática descarga
ayer, hoy y los próximos `DIAS_PROXIMOS` días (7 por omisión), así que el calendario está en la base
antes de que se juegue cada partido.

**Solo el próximo partido de cada equipo.** Las características de un partido (Elo, promedios de
los últimos 10, descanso, *back-to-back*) dependen del partido anterior de cada equipo. Si un
equipo tiene antes otro partido pendiente, esas entradas todavía no existen. Con ellas incompletas
el modelo recibiría algo distinto de lo que vio al entrenar, así que el partido se predice hasta que
sea el siguiente de **ambos** equipos.

| Origen | Cuándo | Qué pasa después |
|---|---|---|
| `previa` | El partido aún no empieza y es el próximo de ambos equipos | Se actualiza en cada recálculo hasta el inicio; luego queda **congelada** |
| `retroactiva` | Partido de la temporada en producción (2026-27) que ya había empezado cuando el modelo lo vio por primera vez, por ejemplo los de la copia fija | Se calcula una vez, también solo con partidos anteriores |

Las dos son predicciones sin fuga de información. La diferencia es que solo la `previa` quedó
guardada antes del partido. El monitoreo (etapa 5) las reporta por separado.

## 4.5 Bitácora de predicciones

La API crea la tabla al arrancar (`CREATE TABLE IF NOT EXISTS`), también en bases que ya existían:

| Columna | Contenido |
|---|---|
| `partido_id`, `modelo_nombre`, `modelo_version` | Llave: una predicción por partido y por versión del modelo |
| `prob_local` | Probabilidad de victoria local |
| `origen` | `previa` o `retroactiva` |
| `entradas` | JSON con las 16 características exactas que recibió el modelo (base del monitoreo de *drift*) |
| `creada_en`, `actualizada_en` | Cuándo se calculó por primera y por última vez |

Guardar la versión permite comparar modelos sobre los mismos partidos cuando se reentrene
(etapa 6).

## 4.6 Endpoints

Documentación interactiva en http://localhost:8000/docs, grupo **Modelo**.

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/modelo` | Versión en producción, corrida de MLflow, versión de los datos, columnas, métricas de prueba y estado de la última actualización |
| POST | `/modelo/recargar` | Vuelve a descargar el `champion` y recalcula las predicciones |
| GET | `/predicciones` | `cuales=proximas` (por omisión), `terminadas` o `todas`; filtros `equipo_id`, `desde`, `hasta`, `version`, `limite` |
| GET | `/predicciones/rendimiento` | Acierto, log loss y Brier de los partidos ya terminados, por origen y en total; filtro `temporada` |

Ejemplo de `GET /predicciones` (próximo partido):

```json
{
  "fecha": "2026-12-03", "inicio": "2026-12-04T00:30:00+00:00",
  "visitante": "WSH", "local": "MIA",
  "prob_local": 0.84, "prob_visitante": 0.16,
  "origen": "previa", "modelo_version": 1,
  "completado": false, "acierto": null
}
```

## 4.7 Dashboard

La sección **Predicciones del modelo** (debajo de *Obtención de datos*) muestra:

- **Indicadores:** versión en producción, acierto en la evaluación (temporada de prueba), acierto
  real en la temporada en curso y número de próximos partidos con predicción.
- **Próximos partidos:** barra con la probabilidad de cada equipo (naranja visitante, azul local).
- **Últimos partidos pronosticados:** marcador, favorito con su probabilidad y si acertó.

Se actualiza al terminar cada ingesta y cada minuto.

## 4.8 Evidencia

**Reproducible desde cero.** Se levantó una copia del proyecto con volúmenes nuevos, sin
sincronizar con ESPN y sin publicar puertos, en paralelo al stack principal:

```
entrenamiento | MLflow no tiene un modelo champion de nba-gana-local: se entrena ahora.
entrenamiento | Elegido: regresion_logistica[diferencias](C=1.0) (16 columnas)
entrenamiento | MLflow: modelo nba-gana-local versión 1: promovida a champion
api           | MLflow no tiene un modelo champion de nba-gana-local. Nuevo intento en 30 s
api           | Modelo en producción: nba-gana-local versión 1
api           | Predicciones actualizadas: 0 próximas, 311 retroactivas revisadas (0.7 s)
```

El modelo quedó cargado unos 40 segundos después de `up`. Las 311 predicciones de partidos hasta el
corte de la copia (2026-12-01) son **idénticas** a las del stack principal: misma probabilidad
(diferencia máxima 0) y mismas entradas en los 311 partidos.

**Solo el próximo partido.** En el stack principal, con el calendario de los próximos 7 días
cargado, había 31 partidos programados y se predijeron 11. Una consulta confirmó que ninguno de
esos 11 tiene antes otro partido pendiente de alguno de sus equipos.

**Primeras métricas en producción** (temporada 2026-27, 321 partidos terminados al 2 de diciembre
de 2026):

| | Prueba (2025-26) | Producción (2026-27) |
|---|---|---|
| Acierto | 68.4% | 65.1% |
| Log loss | 0.600 | 0.630 |
| Victorias locales: predichas / reales | | 55.4% / 51.7% |

El modelo rinde peor en la temporada en curso. Una causa visible: el local gana 51.7% de los
partidos, menos que en cualquier temporada del entrenamiento (el EDA ya lo había notado), y el
modelo sigue esperando la ventaja de localía histórica. Detectar y medir este cambio es el
objetivo de la etapa 5 (monitoreo).

**Pruebas automáticas** ([`api/tests/test_servicio.py`](../api/tests/test_servicio.py)):

| Prueba | Qué garantiza |
|---|---|
| `test_el_modelo_servido_es_el_entrenado` | El `champion` descargado de MLflow espera las mismas columnas y da exactamente las mismas probabilidades que el modelo recién entrenado, en los 10,609 partidos de la copia |
| `test_las_entradas_guardadas_son_json_valido` | La bitácora guarda las columnas del modelo, con `null` en lugar de `NaN` |
| `test_sin_campeon_no_hay_modelo` | Sin `champion` la carga falla con un error claro, no con una excepción de MLflow |
| `test_api_sin_modelo_responde` | La API responde aunque todavía no haya modelo (primer arranque) |

Con estas, el proyecto tiene 34 pruebas automáticas.

## 4.9 Cómo usarlo

Estado del modelo en producción:

```bash
curl -s http://localhost:8000/modelo
```

Próximos partidos con su probabilidad:

```bash
curl -s "http://localhost:8000/predicciones?cuales=proximas"
```

Rendimiento en la temporada en curso:

```bash
curl -s "http://localhost:8000/predicciones/rendimiento?temporada=2027"
```

Después de promover otra versión en MLflow:

```bash
curl -s -X POST http://localhost:8000/modelo/recargar
```

Bitácora del entrenamiento del primer arranque:

```bash
docker compose logs entrenamiento
```
