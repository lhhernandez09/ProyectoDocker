# 5. Monitoreo del modelo

Quinta etapa del ciclo de MLOps: vigilar que el modelo en producción siga funcionando como en la
evaluación. Se revisan dos cosas:

- **Qué tan bien predice** (rendimiento y calibración), con los partidos que ya terminaron.
- **Si cambiaron sus entradas** (deriva de los datos), aunque los partidos todavía no se jueguen.

También se revisa la tubería que lo alimenta: que los datos estén al día y que todos los partidos
terminados tengan predicción.

El monitoreo usa la bitácora de la etapa 4: cada predicción guarda las 16 entradas exactas que
recibió el modelo. Así se compara lo que el modelo **vio** en producción, no un recálculo posterior.

## 5.1 Piezas

| Pieza | Qué hace |
|---|---|
| [`api/app/ml/monitoreo.py`](../api/app/ml/monitoreo.py) | Cálculos sin base de datos ni MLflow: PSI, rendimiento, calibración, tabla semanal y un nivel por chequeo |
| [`api/app/monitoreo.py`](../api/app/monitoreo.py) | Lee de PostgreSQL las predicciones y la referencia, arma el reporte y lo registra en MLflow |
| [`api/scripts/monitorear.py`](../api/scripts/monitorear.py) | Reporte en la terminal; con `--registrar` lo guarda en MLflow |
| `GET /monitoreo`, `POST /monitoreo/registrar` | Reporte en JSON y registro manual en MLflow |
| [`dash/app.py`](../dash/app.py) | Sección *Monitoreo del modelo* |
| `monitoreo` en [`api/params.yaml`](../api/params.yaml) | Umbrales, mínimo de partidos y frecuencia del registro |

## 5.2 Chequeos y umbrales

Cada chequeo da un nivel: **ok**, **advertencia** (vigilar) o **alerta** (revisar o reentrenar,
etapa 6). El estado general es el peor de los cinco.

| Chequeo | Qué mide | Advertencia | Alerta |
|---|---|---|---|
| Rendimiento | Log loss en producción menos log loss en prueba | +0.02 | +0.05, o log loss ≥ 0.687 (no mejora a la probabilidad constante, criterio de éxito de la etapa 1) |
| Calibración | Prueba z de las victorias locales: (reales − esperadas) / √Σp(1−p) | \|z\| ≥ 2 | \|z\| ≥ 3 |
| Deriva | PSI de cada una de las 16 entradas; cuenta la peor | 0.10 | 0.25 |
| Frescura | Horas desde la última ingesta completada | | > 6 h |
| Cobertura | Partidos terminados de la temporada en producción sin predicción | ≥ 1 | |

- **Rendimiento y calibración necesitan al menos 100 partidos terminados.** Con 100 partidos el
  error estándar del log loss es de unos 0.04, el doble del umbral de advertencia: con menos,
  cualquier racha se confundiría con un problema. El
  reporte muestra el valor, pero el nivel queda en ok y explica el motivo.
- **Los umbrales del PSI** son la regla usual de la industria: menos de 0.1 es estable, de 0.1 a
  0.25 es un cambio moderado y más de 0.25 es un cambio importante.

### Cómo se calcula el PSI

Population Stability Index de cada entrada: Σ (prod − ref) · ln(prod / ref) sobre intervalos.

- Las entradas continuas se cortan en los deciles de la referencia.
- Las que tienen pocos valores distintos (sede neutral, playoffs) se comparan por valor.
- Los valores que la referencia nunca tuvo van en un intervalo propio, igual que los faltantes.
  Así se detecta, por ejemplo, que una columna empiece a llegar vacía.

## 5.3 Referencia: el mismo tramo de la temporada

La deriva se mide contra las temporadas con que se entrenó el modelo (2018-19 a 2024-25), pero
**solo en el mismo tramo de la temporada** que los partidos de producción. El tramo se mide en días
desde el primer partido de temporada regular.

El motivo: al inicio de la temporada los porcentajes y promedios se calculan con pocos partidos, y
todavía no hay playoffs. Un primer prototipo comparaba los partidos de octubre y noviembre contra
temporadas completas y marcaba alerta en `es_playoffs` (PSI 0.458) y `dif_pct_victorias` (0.416).
Eso era estacionalidad, no un cambio en el modelo. Con la referencia del mismo tramo, los dos bajan
a 0.000 y 0.087.

Con la temporada en curso (2026-27) al 2 de diciembre, el tramo es de los días 0 a 48 y la
referencia tiene 2,467 partidos.

## 5.4 Cuándo corre

| Momento | Qué pasa |
|---|---|
| `GET /monitoreo` y dashboard | El reporte se calcula al pedirlo y queda en memoria. Se recalcula cuando cambian las predicciones (después de cada ingesta) o cada hora |
| Una vez al día | Después de una ingesta, si el último reporte en MLflow tiene más de 24 h, la API registra uno nuevo (`disparador = automatico`) |
| Al arrancar la API | Mismo criterio de 24 h, en cuanto carga el modelo |
| A pedido | `POST /monitoreo/registrar` o `scripts.monitorear --registrar` (`disparador = manual`) |

Cada reporte registrado es una corrida del experimento `nba-gana-local-monitoreo` en MLflow con:

- **Etiquetas:** modelo, versión, corrida de entrenamiento, estado y disparador.
- **Métricas:** log loss, acierto y Brier en producción; z de calibración; PSI máximo y PSI de cada
  entrada; nivel numérico de cada chequeo (0 ok, 1 advertencia, 2 alerta). Las corridas diarias
  forman la serie de tiempo del monitoreo.
- **Artefactos:** `reporte.json`, `deriva.csv`, `semanas.csv`, `deriva.png` y `rendimiento.png`.

Si MLflow o el cálculo fallan, la API lo anota en la bitácora y sigue funcionando.

## 5.5 Resultados al 2 de diciembre de 2026

Modelo `nba-gana-local` versión 1. 333 predicciones de la temporada 2026-27, de las cuales 321 son
de partidos terminados.

```
Modelo nba-gana-local versión 1 | estado general: ALERTA
Producción: 333 predicciones desde la temporada 2027 | referencia: 2467 partidos de 2019-2025, días 0 a 48 de la temporada

  [ADVERTENCIA] rendimiento  Log loss en producción 0.630 vs 0.600 en prueba (321 partidos)
  [OK         ] calibracion  El local ganó 51.7%; el modelo esperaba 55.4% (z = -1.45)
  [ALERTA     ] deriva       PSI máximo 0.262 en elo_prob_local; 3 de 16 columnas con cambio
  [OK         ] frescura     Última ingesta completada hace 0.0 h (máximo 6 h)
  [OK         ] cobertura    Todos los partidos terminados tienen predicción
```

### Deriva: el Elo está más disperso que nunca

![PSI de cada entrada](img/05-deriva.png)

| Entrada | PSI | Media ref. → prod. | Desviación ref. → prod. |
|---|---|---|---|
| `dif_elo` | 0.262 | 0.2 → 2.2 | 122.4 → 174.6 |
| `elo_prob_local` | 0.262 | 0.552 → 0.551 | 0.158 → 0.214 |
| `dif_diferencial_prom` | 0.101 | −0.3 → −1.0 | 10.5 → 13.4 |

La media no cambió: lo que cambió es la **dispersión**. Hoy las diferencias de Elo entre los
equipos son mucho mayores que en el mismo tramo de las temporadas de entrenamiento: hay más
partidos entre equipos muy fuertes y muy débiles. `elo_prob_local` es una transformación de
`dif_elo`, por eso las dos tienen el mismo PSI. `dif_diferencial_prom` apunta en la misma dirección.

No es un salto de un año. Es una tendencia que ya venía de antes:

| Temporada | Partidos (días 0-48) | Desviación de `dif_elo` | PSI vs referencia |
|---|---|---|---|
| 2018-19 | 349 | 67.6 | 0.554 |
| 2019-20 | 351 | 135.4 | 0.035 |
| 2020-21 | 352 | 112.7 | 0.041 |
| 2021-22 | 362 | 129.2 | 0.029 |
| 2022-23 | 359 | 123.8 | 0.027 |
| 2023-24 | 335 | 120.5 | 0.018 |
| 2024-25 | 359 | 150.1 | 0.105 |
| 2025-26 (prueba) | 357 | 161.6 | 0.117 |
| **2026-27 (producción)** | **340** | **174.2** | **0.263** |

Dos hallazgos:

1. **2018-19 comprime la referencia.** Todos los equipos empiezan el Elo en 1500 en esa temporada,
   así que sus primeras semanas casi no separan a los equipos. Esa temporada forma parte del
   entrenamiento y de la referencia.
2. **La dispersión crece desde 2024-25.** La temporada de prueba ya tenía un PSI de 0.117 en el
   mismo tramo, y el modelo rindió bien en ella (log loss 0.600). La alerta de hoy dice que la
   producción ya salió del rango que el modelo vio al entrenar. Todavía no prueba que el modelo
   esté fallando.

### Rendimiento: peor en las últimas tres semanas

![Log loss por semana](img/05-rendimiento-semanal.png)

| Semana (desde) | Partidos | Log loss | Acierto | Local: esperado / real |
|---|---|---|---|---|
| 19 oct | 43 | 0.618 | 58.1% | 56.2% / 46.5% |
| 26 oct | 49 | 0.652 | 67.3% | 55.0% / 57.1% |
| 2 nov | 54 | 0.511 | 75.9% | 56.0% / 50.0% |
| 9 nov | 51 | 0.567 | 72.5% | 49.9% / 52.9% |
| 16 nov | 51 | 0.677 | 60.8% | 57.0% / 52.9% |
| 23 nov | 48 | 0.695 | 56.2% | 57.0% / 47.9% |
| 30 nov (en curso) | 25 | 0.778 | 60.0% | 58.2% / 56.0% |

El log loss acumulado (0.630) está 0.030 arriba del de prueba: **advertencia**. Con 321 partidos,
su error estándar es de 0.024, así que la diferencia todavía no es concluyente. Cada
semana tiene unos 50 partidos, lo que explica el ruido semanal. Aun así, las tres últimas semanas
quedan arriba del umbral de alerta. Si la tendencia sigue, el chequeo de rendimiento pasará a
alerta.

### Calibración: localía más débil, todavía dentro de lo esperado

El local ganó 51.7% de los partidos y el modelo esperaba 55.4%. Con 321 partidos la diferencia da
z = −1.45, que todavía es compatible con azar. El EDA (etapa 1) ya había notado que en 2026-27 el local
gana menos que en cualquier temporada completa del entrenamiento. Es el siguiente punto que hay que
vigilar.

### Decisión

El estado general es **alerta** por la deriva, con el rendimiento en advertencia y la misma
dirección en la calibración. Es la señal de entrada de la etapa 6: entrenar un modelo *challenger*
que incluya la temporada 2025-26 y compararlo con el *champion* sobre los mismos partidos antes de
promoverlo.

Resultado: el 4 de diciembre la alerta lanzó sola el reentrenamiento, y el challenger (versión 4)
reemplazó al champion. Ver [`docs/06-reentrenamiento.md`](06-reentrenamiento.md).

## 5.6 Evidencia

**Pruebas automáticas** ([`api/tests/test_monitoreo.py`](../api/tests/test_monitoreo.py), 21
pruebas). Los escenarios usan la temporada de prueba real como si fuera producción:

| Prueba | Qué garantiza |
|---|---|
| `test_temporada_de_prueba_sin_alertas` | Con los mismos partidos de la evaluación, el monitoreo reproduce el log loss de prueba (diferencia < 10⁻⁶) y el estado es ok |
| `test_deriva_simulada_en_una_entrada` | Si `dif_elo` se desplaza 100 puntos, la deriva da alerta solo en esa columna |
| `test_resultados_al_azar_degradan_el_rendimiento` | Con resultados al azar el rendimiento pasa a alerta: no mejora a la probabilidad constante |
| `test_menos_victorias_locales_descalibran` | Si 1 de cada 5 victorias locales se vuelve derrota, z < −3 y la calibración da alerta |
| `test_con_pocos_partidos_no_se_juzga` | Con 50 partidos no hay alerta de rendimiento ni de calibración, aunque todos fallen |
| `test_frescura_y_cobertura` (4 casos) | Ingesta vieja o ausente: alerta. Partidos sin predicción: advertencia |
| `test_psi_*`, `test_niveles` (7) | PSI ≈ 0 con la misma distribución, crece con el desplazamiento y detecta valores nuevos y faltantes |
| `test_calibracion_global`, `test_por_semana_*` | Prueba z y tabla semanal (semanas que inician en lunes, índices desalineados) |
| `test_reporte_en_json`, `test_registro_en_mlflow` | JSON sin `NaN` y corrida de MLflow con etiquetas, métricas y los cinco artefactos |
| `test_api_monitoreo_sin_modelo` | Sin modelo, `/monitoreo` responde 503 con el motivo |

El proyecto tiene ahora 55 pruebas automáticas.

**MLflow.** El experimento `nba-gana-local-monitoreo` tiene una corrida automática, registrada al
arrancar la API, y dos manuales: una por el endpoint y otra por el script.

## 5.7 Cómo usarlo

Reporte en la terminal (código de salida 0 ok, 1 advertencia, 2 alerta):

```bash
docker compose exec api python -m scripts.monitorear
```

Guardarlo también en MLflow:

```bash
docker compose exec api python -m scripts.monitorear --registrar
```

Reporte en JSON:

```bash
curl -s http://localhost:8000/monitoreo
```

Registrar un reporte desde la API:

```bash
curl -s -X POST http://localhost:8000/monitoreo/registrar
```

Las corridas quedan en http://localhost:5001, experimento `nba-gana-local-monitoreo`. Para cambiar
umbrales o frecuencia, edita la sección `monitoreo` de [`api/params.yaml`](../api/params.yaml) y
reconstruye la imagen de la API.
