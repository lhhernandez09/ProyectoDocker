# 3. Entrenamiento, evaluación y registro del modelo

Tercera etapa del ciclo de MLOps: entrenar varios modelos candidatos, elegir uno **solo con el
conjunto de validación**, medirlo **una vez** en el conjunto de prueba y registrar todo en
**MLflow**: parámetros, métricas, artefactos, linaje de datos y el modelo. El modelo pasa a
producción (alias `champion`) solo si cumple los criterios de éxito de la etapa 1.

## 3.1 Flujo

```
copia fija ─► preparación (etapa 2) ─► 15 candidatos ─► validación ─► elegido
                                                                         │
             MLflow ◄── criterios de éxito ◄── prueba ◄── reentrenar con entrenamiento + validación
```

| Pieza | Qué hace |
|---|---|
| [`api/app/ml/entrenamiento.py`](../api/app/ml/entrenamiento.py) | Candidatos, métricas, selección, reentrenamiento, evaluación y criterios. No depende de MLflow |
| [`api/app/ml/registro.py`](../api/app/ml/registro.py) | Registra la corrida en MLflow y decide si el modelo se promueve |
| [`api/scripts/entrenar.py`](../api/scripts/entrenar.py) | Ejecuta todo y muestra el reporte |
| [`api/params.yaml`](../api/params.yaml) (sección `entrenamiento`) | Rejilla de candidatos, calibración y criterios de éxito |
| [`mlflow/`](../mlflow) | Contenedor del servidor de MLflow (experimentos y registro de modelos) |

El entrenamiento corre en la imagen de la API, la misma que servirá las predicciones (etapa 4).

## 3.2 Protocolo

| Conjunto | Temporadas | Partidos jugados | Uso |
|---|---|---|---|
| Entrenamiento | 2018-19 a 2023-24 | 7,588 | Ajustar cada candidato |
| Validación | 2024-25 | 1,321 | Elegir el candidato (menor log loss) |
| Prueba | 2025-26 | 1,322 | Medir **una vez** al elegido, ya reentrenado |

1. Cada candidato se entrena con entrenamiento y se mide en validación.
2. Gana el de menor log loss en validación (métrica principal, docs/01 sección 1.3).
3. El elegido se reentrena con entrenamiento + validación, con los mismos hiperparámetros, para
   aprovechar la temporada más reciente, y se evalúa en prueba.

El conjunto de prueba no participa en ninguna decisión. Una prueba automática lo comprueba
(sección 3.7).

## 3.3 Candidatos

| Tipo | Columnas | Hiperparámetros | Por qué |
|---|---|---|---|
| `elo` | `elo_prob_local` | (ninguno) | Referencia: el rating Elo de la etapa 2, sin aprender nada |
| `regresion_logistica` | `diferencias` o `todas` | `C` ∈ {0.01, 0.1, 1} | Modelo simple, interpretable y en general bien calibrado. Imputa con la mediana y estandariza |
| `gradient_boosting` | `diferencias` o `todas` | tasa ∈ {0.03, 0.05}, profundidad ∈ {2, 3}; 300 iteraciones, 50 partidos mínimo por hoja | Captura relaciones no lineales; maneja solo los faltantes |

`diferencias` son las 3 columnas de contexto más las 13 diferencias `dif_X` (16 columnas). `todas`
agrega los valores de cada equipo, `X_local` y `X_visita` (42 columnas). Los 1 + 6 + 8 = 15
candidatos salen de la rejilla de `params.yaml`.

Los parámetros del Elo (`k`, ventaja de localía, regresión entre temporadas) se mantienen fijos.
Ajustarlos multiplicaría los candidatos: cada combinación exige recalcular todas las
características.

## 3.4 Resultados en validación (2024-25)

| Candidato | Log loss | Brier | Accuracy | ROC-AUC | Calibración* |
|---|---|---|---|---|---|
| **`regresion_logistica[diferencias](C=1.0)`** | **0.6079** | **0.2105** | 66.5% | **0.7234** | 4.1 |
| `regresion_logistica[diferencias](C=0.1)` | 0.6081 | 0.2106 | 66.3% | 0.7233 | 3.7 |
| `regresion_logistica[diferencias](C=0.01)` | 0.6087 | 0.2108 | 65.9% | 0.7230 | 3.3 |
| `regresion_logistica[todas](C=0.1)` | 0.6104 | 0.2116 | 66.8% | 0.7210 | 5.8 |
| `regresion_logistica[todas](C=0.01)` | 0.6105 | 0.2116 | 66.9% | 0.7210 | 6.0 |
| `regresion_logistica[todas](C=1.0)` | 0.6108 | 0.2117 | 66.8% | 0.7203 | 5.9 |
| `gradient_boosting[diferencias](lr=0.05, prof=2)` | 0.6109 | 0.2119 | 66.2% | 0.7206 | 4.4 |
| `gradient_boosting[diferencias](lr=0.03, prof=3)` | 0.6111 | 0.2120 | 65.9% | 0.7203 | 4.5 |
| `gradient_boosting[diferencias](lr=0.03, prof=2)` | 0.6115 | 0.2121 | 66.7% | 0.7201 | 6.2 |
| `elo[elo]` | 0.6117 | 0.2123 | 65.5% | 0.7169 | 5.0 |
| `gradient_boosting[diferencias](lr=0.05, prof=3)` | 0.6117 | 0.2123 | 65.6% | 0.7191 | 5.5 |
| `gradient_boosting[todas](lr=0.03, prof=2)` | 0.6153 | 0.2136 | 65.8% | 0.7160 | 5.5 |
| `gradient_boosting[todas](lr=0.05, prof=2)` | 0.6168 | 0.2144 | 65.3% | 0.7129 | 5.8 |
| `gradient_boosting[todas](lr=0.03, prof=3)` | 0.6174 | 0.2144 | 66.5% | 0.7139 | 5.0 |
| `gradient_boosting[todas](lr=0.05, prof=3)` | 0.6207 | 0.2157 | 66.2% | 0.7099 | 6.0 |

\* Desviación máxima de la curva de calibración, en puntos porcentuales, en intervalos con al
menos 50 partidos.

Lo que muestran los resultados:

- **La regresión logística con diferencias gana**, y por poco: 0.004 de log loss sobre el Elo
  solo. El rating Elo ya resume casi toda la señal; las demás características (diferencial
  reciente, descanso, tiro) aportan un ajuste fino.
- **Más columnas empeoran.** Con `todas`, los dos tipos de modelo pierden: los valores de cada
  equipo repiten la información de las diferencias y agregan varianza.
- **El gradient boosting no supera al modelo lineal.** Con unos 7,600 partidos, la relación entre
  la diferencia de fuerza y la probabilidad es casi lineal en la escala logística, que es justo
  lo que modela la regresión logística.

## 3.5 Evaluación en prueba (2025-26)

El elegido, reentrenado con entrenamiento + validación (8,909 partidos):

| Métrica | Modelo | Solo Elo | Criterio (docs/01) | ¿Cumple? |
|---|---|---|---|---|
| Log loss | **0.6000** | 0.6013 | < 0.687 (probabilidad constante) | Sí |
| Accuracy | **68.4%** | 67.9% | > 66.6% (mejor récord previo) | Sí |
| Calibración (desviación máxima) | **4.3 puntos** | 5.3 puntos | ≤ 5 puntos | Sí |
| Brier | 0.2064 | 0.2069 | | |
| ROC-AUC | 0.7328 | 0.7313 | | |

El modelo cumple los tres criterios y se promovió a `champion`. El Elo solo no cumpliría el de
calibración.

**Sin sobreajuste.** Sobre los mismos datos con que se ajustó (entrenamiento + validación) el log
loss es 0.626, *peor* que en prueba. No es que el modelo memorice: el Elo solo, que no aprende nada,
muestra el mismo patrón (0.632 en entrenamiento y 0.601 en prueba, docs/02 sección 2.6). Las
temporadas de entrenamiento incluyen las de COVID y la burbuja, más difíciles de predecir.

### Calibración

![Calibración en prueba](img/03-calibracion-prueba.png)

| Probabilidad predicha | Partidos | Predicha (media) | Observada |
|---|---|---|---|
| 0.0 a 0.1 | 2 | 8.1% | 0.0% |
| 0.1 a 0.2 | 34 | 16.3% | 2.9% |
| 0.2 a 0.3 | 105 | 25.3% | 21.0% |
| 0.3 a 0.4 | 161 | 35.5% | 35.4% |
| 0.4 a 0.5 | 210 | 45.3% | 43.3% |
| 0.5 a 0.6 | 228 | 55.2% | 57.0% |
| 0.6 a 0.7 | 229 | 64.9% | 68.6% |
| 0.7 a 0.8 | 212 | 74.7% | 75.5% |
| 0.8 a 0.9 | 124 | 84.2% | 81.5% |
| 0.9 a 1.0 | 17 | 91.7% | 88.2% |

En los intervalos con al menos 50 partidos, la mayor desviación es de 4.3 puntos (0.2 a 0.3).
**Punto a vigilar:** cuando el local es muy desfavorecido (0.1 a 0.2), ganó 2.9% de las veces
contra el 16.3% predicho. Son solo 34 partidos, así que no cuentan para el criterio, pero el
monitoreo (etapa 5) debe revisar si el patrón se repite.

### Importancia de las columnas

Importancia por permutación en prueba: cuánto empeora el log loss si se revuelve una columna.

| Columna | Aumento del log loss |
|---|---|
| `dif_elo` | 0.1336 |
| `dif_diferencial_prom` | 0.0021 |
| `dif_puntos_contra_prom` | 0.0012 |
| `dif_back_to_back` | 0.0006 |
| `dif_pct_t3_prom` | 0.0006 |

`dif_elo` concentra casi todo. `elo_prob_local` contiene la misma información, más la ventaja de
localía; con dos columnas tan relacionadas, la permutación atribuye la importancia a una sola.

## 3.6 Registro en MLflow

MLflow corre en su propio contenedor (`mlflow`, http://localhost:5001) y guarda todo en el volumen
`mlflow_datos`: metadatos en SQLite y artefactos en archivos.

| Qué se registra | Dónde |
|---|---|
| Parámetros de `params.yaml` y del candidato elegido | Corrida principal |
| Métricas en prueba, en el ajuste y del Elo solo en prueba | Corrida principal y modelo |
| Una corrida por candidato con sus métricas en validación | 15 corridas anidadas |
| Datos de entrenamiento y de prueba, con su huella | Sección *Datasets* de la corrida |
| Versión de la copia fija, SHA-256 de su `MANIFEST.json`, del código de `app/ml` y de `params.yaml`, commit de Git | Etiquetas de la corrida |
| Candidatos, calibración (tabla y gráfica), importancia, criterios, reporte de validación de datos | Artefactos, carpeta `evaluacion/` |
| `params.yaml` completo | Artefactos, carpeta `configuracion/` |
| Modelo con firma (16 columnas float64 → 2 probabilidades) y ejemplo de entrada | Registro de modelos: `nba-gana-local` |

**Formato del modelo.** Se guarda con [skops](https://skops.readthedocs.io), no con pickle: al
cargarlo solo se aceptan tipos conocidos de scikit-learn y una lista explícita de tipos propios, así
que un archivo alterado no puede ejecutar código.

**Promoción.** Cada entrenamiento registra una versión nueva con las etiquetas `criterios_exito`
(`cumple` o `no cumple`) y `prueba_log_loss`. La versión recibe el alias `champion`, el que usará la
API, solo si:

- cumple los tres criterios de éxito, y
- no hay otro `champion`, o se pide de forma explícita con `--promover`.

La comparación automática entre el modelo en producción y uno nuevo (*champion/challenger*) es
parte de la etapa 6.

## 3.7 Reproducibilidad y pruebas

**Dos entrenamientos desde cero, mismo resultado.** Con el volumen de MLflow vacío se entrenó dos
veces. Las 21 métricas, los 21 parámetros y las etiquetas de linaje son idénticos, igual que los
coeficientes del modelo. La primera versión quedó como `champion` y la segunda no lo reemplazó.
El archivo `model.skops` no es idéntico byte a byte, porque skops nombra sus partes internas con
identificadores de memoria y guarda la fecha. El contenido numérico sí lo es.

**Pruebas automáticas** ([`api/tests/test_entrenamiento.py`](../api/tests/test_entrenamiento.py)):

| Prueba | Qué garantiza |
|---|---|
| `test_la_prueba_no_influye_en_el_modelo` | Invierte **todos** los resultados de la temporada de prueba: la selección y el modelo final no cambian, solo la medición |
| `test_la_validacion_si_decide` | Control de la anterior: invertir los resultados de validación sí cambia la selección |
| `test_entrenamiento_reproducible` | Dos entrenamientos dan el mismo modelo, métricas e importancias |
| `test_calidad_con_la_copia_fija` | Con la copia 2026-12-01 el modelo cumple los criterios y no es peor que el Elo solo |
| `test_registro_y_promocion` | En un MLflow temporal: la primera versión se promueve, la segunda no, `--promover` la reemplaza, y el modelo descargado predice exactamente lo mismo |
| `test_no_se_promueve_si_no_cumple_criterios` | Un modelo que no cumple no recibe el alias, aunque se pida `--promover` |
| Métricas, calibración, criterios y rejilla | Valores conocidos calculados a mano |

**Las pruebas detectan errores reales.** Se introdujeron a propósito, en una copia del código, dos
errores que filtran la temporada de prueba:

| Error introducido | Resultado |
|---|---|
| Reentrenar el modelo final con entrenamiento + validación **+ prueba** | Falla `test_la_prueba_no_influye_en_el_modelo` |
| Elegir el candidato por su log loss en **prueba** | Fallan `test_la_prueba_no_influye_en_el_modelo` y `test_la_validacion_si_decide` |

Con el código correcto pasan las 30 pruebas del proyecto (20 de la etapa 2 y 10 de esta).

## 3.8 Cómo ejecutarlo

Entrenar, evaluar y registrar (menos de 10 segundos):

```bash
docker compose exec api python -m scripts.entrenar
```

Para que la corrida guarde el commit de Git del código:

```bash
docker compose exec -e GIT_COMMIT="$(git rev-parse --short HEAD)" api python -m scripts.entrenar
```

Solo ver los resultados, sin registrar nada:

```bash
docker compose exec api python -m scripts.entrenar --sin-registro
```

Pruebas automáticas:

```bash
docker compose --profile test run --rm pruebas
```

Resultados en MLflow (el script imprime el enlace directo a su corrida):

| Qué | Dirección |
|---|---|
| Corridas y comparación de candidatos | http://localhost:5001/#/experiments (experimento `nba-gana-local`) |
| Versiones del modelo y alias `champion` | http://localhost:5001/#/models/nba-gana-local |
