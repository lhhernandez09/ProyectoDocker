# 6. Reentrenamiento (champion/challenger)

Sexta etapa del ciclo de MLOps: cuando el monitoreo detecta un cambio, entrenar un modelo nuevo
con datos más recientes (*challenger*) y reemplazar al de producción (*champion*) **solo si
predice mejor los mismos partidos**. Todo queda en MLflow, y el cambio se puede revertir con un
comando.

## 6.1 Piezas

| Pieza | Qué hace |
|---|---|
| [`api/app/ml/reentrenamiento.py`](../api/app/ml/reentrenamiento.py) | Protocolo: división del challenger, comparación, regla de promoción, alias y registro del intento |
| [`api/app/reentrenamiento.py`](../api/app/reentrenamiento.py) | Desde la API: exporta la copia de datos, corre el protocolo en un hilo aparte y carga el modelo nuevo si gana; disparador automático |
| [`api/app/copia_fija.py`](../api/app/copia_fija.py) | Exportación determinista de la base a una copia fija (la misma de `data/snapshot`) |
| [`api/scripts/reentrenar.py`](../api/scripts/reentrenar.py) | Reentrenamiento desde la terminal |
| [`api/scripts/promover.py`](../api/scripts/promover.py) | Mueve el alias `champion` a cualquier versión: promoción manual o reversión |
| `GET/POST /reentrenamiento` | Historial y estado; lanzar un reentrenamiento |
| [`dash/app.py`](../dash/app.py) | Sección *Reentrenamiento del modelo*, con botón **Reentrenar ahora** |
| `reentrenamiento` en [`api/params.yaml`](../api/params.yaml) | Primera temporada, mínimo de partidos, regla de promoción y disparador automático |

## 6.2 Cuándo se reentrena

| Disparador | Cómo |
|---|---|
| **Automático** | Después de cada ingesta, si el monitoreo (etapa 5) está en **alerta** y el último intento tiene más de 7 días |
| Manual | `scripts.reentrenar`, `POST /reentrenamiento` o el botón del dashboard |

El límite de uno por semana evita reentrenar cada hora mientras dure la alerta. Para desactivar el
disparador automático, pon `reentrenamiento.automatico.activo: false` en `params.yaml`.

## 6.3 Protocolo

**1. Datos.** Se exporta de PostgreSQL una copia fija con corte de ayer, en la hora del Este de
EE. UU. (a esa hora los partidos del día ya terminaron). Tiene el mismo formato y las mismas
huellas SHA-256 que `data/snapshot`. La copia completa (unos 800 KB) se archiva en MLflow con el
challenger, en el artefacto `datos/`. Así cualquier challenger se puede volver a entrenar con
`--copia`.

**2. División del challenger.** Es la del champion, recorrida hasta la temporada en curso *P*:

| Conjunto | Champion v1 | Challenger (*P* = 2026-27) |
|---|---|---|
| Entrenamiento | 2018-19 a 2023-24 | 2018-19 a **2024-25** |
| Validación (elige el candidato) | 2024-25 | **2025-26** |
| Ajuste final (entrenamiento + validación) | 2018-19 a 2024-25 | 2018-19 a **2025-26** |
| Prueba | 2025-26 | **2026-27**: partidos terminados hasta el corte |

Los 15 candidatos y la selección son los de la etapa 3 (`entrenamiento.entrenar`), sin cambios.

**3. Comparación en los mismos partidos.** El champion y el challenger predicen los partidos
terminados de 2026-27, con las mismas características (mismo código, misma copia). **Ninguno de
los dos los vio al entrenar.** La diferencia de log loss se calcula partido por partido
(challenger − champion), así que su error estándar es el de una comparación pareada, mucho menor
que el de cada modelo por separado.

Si la temporada en curso tiene menos de 200 partidos terminados, el intento se **pospone** sin
entrenar. Si el champion ya se evaluó con la temporada en curso, el intento termina **sin
temporada nueva**.

## 6.4 Regla de promoción

El challenger reemplaza al champion solo si, en los mismos partidos, cumple las cuatro condiciones:

| Condición | Valor en `params.yaml` |
|---|---|
| Su log loss es menor que el del champion | `mejora_minima_log_loss: 0.0` |
| Con 95% de confianza, no es peor que el champion por más de 0.01 (límite superior del intervalo de la diferencia pareada) | `margen_no_inferioridad: 0.01` |
| Su log loss es menor que el de la probabilidad constante | `entrenamiento.criterios.log_loss_max` (0.687) |
| Su calibración global no da alerta | `calibracion_z_max: 3` |

**Por qué no se exige una mejora significativa.** Con una temporada a medias, el error estándar de
la diferencia pareada ronda 0.002. Para que una mejora fuera significativa, el challenger tendría
que bajar el log loss en más de 0.0035, algo que un año más de datos casi nunca logra. Exigirlo
dejaría al champion para siempre. La regla pide otra cosa: que la estimación del challenger sea
mejor y que, con 95% de confianza, no sea claramente peor. Es razonable porque el challenger se
entrenó con datos más recientes.

**Por qué no se exigen los criterios de éxito de la etapa 1.** Esos criterios (por ejemplo,
acierto ≥ 66.6%) se fijaron para una temporada de prueba completa. En los partidos de 2026-27 el
propio champion tiene 65.5% de acierto, así que exigirlos al challenger no compara nada. En el
registro se guardan como dato informativo: la etiqueta `criterios_exito` de la versión lo indica.

## 6.5 Despliegue, monitoreo y reversión

- **Promoción.** El alias `champion` pasa a la versión nueva. La versión anterior recibe
  `champion.hasta` y la nueva `champion.desde` y `champion.motivo`.
- **La API sigue al alias.** Si el reentrenamiento corrió dentro de la API, carga el modelo y
  recalcula las predicciones en ese momento. Si el alias cambió por fuera (el script, la interfaz
  de MLflow o una reversión), la API lo detecta después de la siguiente ingesta (cada hora) o con
  `POST /modelo/recargar`.
- **Las predicciones de cada versión se conservan.** La bitácora guarda la versión del modelo, así
  que las de la versión 1 siguen ahí para compararlas.
- **El monitoreo del modelo nuevo** solo cuenta los partidos que no vio al entrenar ni al
  evaluarse: los de temporadas posteriores a su prueba **o** posteriores al corte de sus datos
  (etiqueta `datos.corte`). Para el challenger, la temporada 2026-27 hasta el corte fue su
  prueba. Su producción empieza el día siguiente al corte. Con menos de 100 predicciones el
  monitoreo muestra los valores, pero no los juzga, tampoco el PSI.
- **Reversión.** `python -m scripts.promover 1 --motivo "..."` regresa el alias a la versión 1,
  deja constancia del cambio en las etiquetas y pide a la API que lo cargue.

## 6.6 Qué queda en MLflow

| Dónde | Qué |
|---|---|
| Modelo `nba-gana-local`, versión nueva | El challenger. Lleva el alias `challenger` mientras no se promueva, y la etiqueta `comparacion` (promovido o no) |
| Experimento `nba-gana-local`, corrida `challenger datos AAAA-MM-DD` | La misma corrida de la etapa 3 (parámetros, candidatos anidados, métricas, calibración, importancia), con `modelo.rol = challenger`, `campeon.version`, `datos.corte` y la copia de datos en `datos/` |
| Experimento `nba-gana-local-reentrenamiento` | Una corrida por intento, entrene o no. **Etiquetas:** decisión, motivo, disparador y versiones. **Métricas:** log loss, acierto, Brier y z de cada modelo, y la diferencia con su intervalo. **Artefactos:** `comparacion_partidos.csv` (probabilidad de cada modelo en cada partido), `comparacion_semanal.png` e `intento.json` |

## 6.7 Resultados

### Con la copia fija (reproducible)

Cualquiera puede repetir esta comparación desde un clon del repositorio:

```bash
docker compose exec api python -m scripts.reentrenar --copia /datos/snapshot --sin-registro
```

```
Datos: copia 2026-12-01 (corte 2026-12-01) | temporada en curso: 2027
Champion:   versión 1, entrenamiento 2019-2024 · validación 2025 · prueba 2026
Challenger: entrenamiento 2019-2025 · validación 2026 · comparación 2027
Elegido:    regresion_logistica[diferencias](C=0.01)

En los mismos 311 partidos terminados de la temporada 2027:
          champion  challenger
log_loss    0.6266      0.6253
accuracy    0.6527      0.6624
brier       0.2189      0.2182
z          -1.4322     -1.3719
Diferencia de log loss (challenger − champion): -0.0013 ± 0.0018 (IC 95%: -0.0048 a +0.0022)

Decisión: PROMOVIDO. Se promueve: log loss 0.6253 contra 0.6266 del champion en 311 partidos
```

### En vivo: reentrenamiento automático del 4 de diciembre de 2026

Al desplegar esta etapa, la API sincronizó con ESPN. El monitoreo seguía en **alerta**, por la
deriva del Elo (etapa 5), y no había intentos previos, así que el reentrenamiento arrancó solo:

```
02:37:41 reentrenamiento: El monitoreo está en alerta: se lanza un reentrenamiento
02:37:41 reentrenamiento: Reentrenamiento (monitoreo (alerta)): copia fija con corte 2026-12-03
02:37:48 reentrenamiento: Reentrenamiento: promovido. Se promueve: log loss 0.6250 contra 0.6266 del champion en 325 partidos
02:37:48 predicciones: Modelo en producción: nba-gana-local versión 4
02:37:49 predicciones: Predicciones actualizadas: 13 próximas, 327 retroactivas revisadas (0.6 s)
```

Pasaron 7 segundos desde la alerta hasta el modelo nuevo en producción, con sus predicciones.

| En 325 partidos de 2026-27 | Champion v1 | Challenger v4 |
|---|---|---|
| Log loss | 0.6266 | **0.6250** |
| Acierto | 65.5% | **66.5%** |
| Brier | 0.2188 | **0.2180** |
| z de calibración | −1.50 | −1.43 |
| Diferencia de log loss | | −0.0017 ± 0.0018 (IC 95%: −0.0051 a +0.0018) |

![Log loss semanal de los dos modelos en los mismos partidos](img/06-comparacion-semanal.png)

**Qué cambió.** El challenger aprendió de una temporada más (2025-26). En validación eligió más
regularización (C = 0.01 en lugar de 1.0), por un margen mínimo:

| Candidato (validación 2025-26) | Log loss | Acierto |
|---|---|---|
| `regresion_logistica[diferencias](C=0.01)` | **0.5998** | 68.5% |
| `regresion_logistica[diferencias](C=0.1)` | 0.5999 | 68.5% |
| `regresion_logistica[diferencias](C=1.0)` | 0.6000 | 68.4% |
| `regresion_logistica[todas](C=0.01)` | 0.6013 | 68.2% |
| `elo[elo]` | 0.6013 | 67.9% |

Las probabilidades de los dos modelos difieren en promedio 1.1 puntos (máximo 6.0), y el favorito
cambia en 3 de los 325 partidos.

**Lectura honesta.** La mejora es pequeña y no es significativa: el intervalo incluye el 0. El
challenger se promovió porque su estimación es mejor y porque, con 95% de confianza, no es peor
por más de 0.0018. El reentrenamiento **no corrige la localía más débil** de 2026-27: el z sigue
en −1.43, porque ninguna temporada de entrenamiento tiene esa localía. Esa es la limitación
principal (6.9).

### Versiones del registro

| Versión | Origen | Estado |
|---|---|---|
| 1 | Primer entrenamiento (etapa 3), copia 2026-12-01 | Champion hasta el 4 de diciembre |
| 2 y 3 | Repeticiones de la etapa 3 para comprobar la reproducibilidad: mismas métricas que la 1 | Nunca promovidas |
| 4 | Challenger del reentrenamiento automático, copia 2026-12-03 | **Champion** |

Después, un `POST /reentrenamiento` manual terminó **sin temporada nueva**: la versión 4 ya se
evaluó con 2026-27. El siguiente reentrenamiento útil será cuando 2027-28 tenga 200 partidos
terminados.

## 6.8 Evidencia

**Reversión y seguimiento del alias, en vivo:**

```
$ docker compose exec api python -m scripts.promover 1 --motivo "prueba de reversión (etapa 6)"
nba-gana-local: champion pasa de la versión 4 a la 1 (prueba de reversión (etapa 6)).
La API cargó el champion nuevo y recalculó las predicciones.
$ docker compose exec api python -m scripts.promover 4 --motivo "regreso al challenger promovido tras la prueba de reversión"
nba-gana-local: champion pasa de la versión 1 a la 4 (...).
```

También se movió el alias directamente en MLflow, sin avisar a la API. En la siguiente ingesta,
la API registró `El alias champion cambió de la versión 4 a la 1` y cargó esa versión.

**Paridad.** Las probabilidades del champion recalculadas desde la copia exportada coinciden
exactamente con las guardadas en la bitácora de predicciones en los 325 partidos (diferencia
máxima 0). La comparación usa lo mismo que se sirvió.

**Pruebas automáticas** ([`api/tests/test_reentrenamiento.py`](../api/tests/test_reentrenamiento.py),
11 pruebas, con la copia fija y un MLflow temporal):

| Prueba | Qué garantiza |
|---|---|
| `test_division_del_challenger_avanza_una_temporada` | La división avanza una temporada. Si el champion ya se evaluó con la temporada en curso, no hay challenger |
| `test_regla_de_promocion` (6 casos) | Se promueve solo si mejora. No se promueve ante un empate, un intervalo que permite ser peor por más del margen, un modelo que no mejora a la probabilidad constante o uno descalibrado |
| `test_un_challenger_identico_no_se_promueve` | Comparación pareada: el mismo modelo da diferencia exactamente 0 y no reemplaza al champion |
| `test_challenger_gana_se_promueve_y_se_puede_revertir` | Flujo completo con la copia fija: 311 partidos, promoción, etiquetas de versión, copia de datos archivada, corrida del intento con sus artefactos. Repetirlo da "sin temporada nueva" y la reversión regresa el alias |
| `test_challenger_que_no_mejora_lo_suficiente_no_reemplaza` | Con una exigencia mayor, el champion se queda y el challenger queda registrado con su alias. Con pocos partidos, el intento se pospone sin entrenar |
| `test_api_reentrenamiento_sin_modelo` | Sin modelo, `POST /reentrenamiento` responde 503 |

El proyecto tiene ahora 66 pruebas automáticas. La prueba de humo de la etapa 7 repite este reentrenamiento
sobre la pila completa levantada desde cero (ver [`docs/07-automatizacion.md`](07-automatizacion.md)).

## 6.9 Limitaciones

- **La unidad de reentrenamiento es la temporada.** Un challenger aprende de la última temporada
  completa, no de los partidos de la temporada en curso. Por eso no puede aprender la localía más
  débil de 2026-27 a mitad de temporada. Hacerlo exigiría ventanas dentro de la temporada:
  entrenar con los partidos hasta una fecha y comparar con los posteriores.
- **Promoción automática sin revisión humana.** Está acotada por la regla y se puede revertir, pero
  si se prefiere aprobar cada cambio a mano, usa `automatico.activo: false` o
  `scripts.reentrenar --sin-promover`.
- **Una mejora de 0.002 en log loss es casi imperceptible** en las probabilidades. El valor de esta
  etapa está en el proceso: disparador, comparación justa, registro, despliegue y reversión.

## 6.10 Cómo usarlo

Reentrenar con los datos de la base (exporta la copia con corte de ayer):

```bash
docker compose exec api python -m scripts.reentrenar
```

Solo comparar, sin escribir en MLflow:

```bash
docker compose exec api python -m scripts.reentrenar --sin-registro
```

Registrar el challenger sin cambiar el champion aunque gane:

```bash
docker compose exec api python -m scripts.reentrenar --sin-promover
```

Repetir la comparación con la copia fija del repositorio:

```bash
docker compose exec api python -m scripts.reentrenar --copia /datos/snapshot --sin-registro
```

Desde la API (corre en segundo plano):

```bash
curl -s -X POST http://localhost:8000/reentrenamiento
```

```bash
curl -s http://localhost:8000/reentrenamiento
```

Regresar a una versión anterior:

```bash
docker compose exec api python -m scripts.promover 1 --motivo "reversión"
```
