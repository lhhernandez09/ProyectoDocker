# 2. Validación de datos y características

Segunda etapa del ciclo de MLOps: asegurar que los datos cumplen las reglas esperadas y
transformarlos en las entradas del modelo, **sin fuga de información** y con el **mismo código**
para entrenar y para predecir.

## 2.1 Flujo

```
copia fija (data/snapshot) ─┐
                            ├─► tabla canónica ─► población ─► validación ─► características ─► validación
base de datos (PostgreSQL) ─┘
```

El entrenamiento (etapa 3) parte de la copia fija; las predicciones (etapa 4), de la base de datos.

| Módulo | Qué hace |
|---|---|
| [`api/app/ml/datos.py`](../api/app/ml/datos.py) | Carga la copia fija (verificando antes sus huellas SHA-256) o la base, y las convierte a la misma **tabla canónica**: un renglón por partido con el box score de cada lado |
| [`api/app/ml/validacion.py`](../api/app/ml/validacion.py) | Esquemas de **Pandera** para los partidos y para las características |
| [`api/app/ml/caracteristicas.py`](../api/app/ml/caracteristicas.py) | Construye las características de cada partido con información anterior a él |
| [`api/app/ml/preparacion.py`](../api/app/ml/preparacion.py) | Encadena todo y asigna cada partido a su conjunto (entrenamiento, validación, prueba, producción) |
| [`api/params.yaml`](../api/params.yaml) | Parámetros versionados: población, división temporal, ventana, Elo |

El código vive en la imagen de la API: la misma imagen entrenará el modelo y servirá las
predicciones, así que no puede haber diferencias de versión entre ambos.

## 2.2 Validación de datos

Se valida la **población del modelo**: partidos de temporada regular, Play-In y playoffs entre dos
equipos de la NBA (10,609 en la copia 2026-12-01, de ellos 10,542 completados).

### Reglas bloqueantes (detienen el pipeline)

| Regla | Por qué |
|---|---|
| Huellas SHA-256 de la copia fija | Los datos de entrenamiento son exactamente los versionados |
| Columnas y tipos exactos (`strict=True`) | Un cambio en la fuente o en el ETL se detecta de inmediato |
| `partido_id` único | Evita contar dos veces un partido |
| Temporada entre 2002 y 2100, fase entre 1 y 5 | Valores fuera de catálogo |
| Ambos equipos son de la NBA | La población excluye exhibiciones y All-Star |
| Un equipo no juega contra sí mismo | Error de transformación |
| Partido completado con marcador, sin empate y entre 50 y 200 puntos por equipo | En la NBA no hay empates y un marcador fuera de rango es un error |
| Estadísticas del box score entre 0 y 200 y tiros anotados ≤ intentados | Errores de captura |

Si una regla falla, el mensaje resume qué regla, en qué columna y cuántos casos. Por ejemplo, la
primera versión exigía el rango de 50 a 200 puntos en **todos** los partidos y la validación lo
detuvo:

```
Los datos no pasaron la validación:
  - in_range(50, 200) (columna puntos_local): 67 casos
  - in_range(50, 200) (columna puntos_visitante): 67 casos
```

Eran los 67 partidos pospuestos por COVID, que ESPN reporta con 0-0 aunque nunca se jugaron.
La regla se corrigió para aplicarse solo a partidos completados.

### Advertencias (se reportan, no bloquean)

| Advertencia | Copia 2026-12-01 | Tratamiento |
|---|---|---|
| Partidos completados sin box score | 6 (Play-In 2020-21) | Las medias móviles ignoran los valores faltantes |
| Equipo con dos partidos completados en la misma fecha | 1 (Golden State, 1 de marzo de 2020) | Error de la fuente; su descanso queda en 0 días (cuenta como *back-to-back*) |
| Partidos no completados | 67 (pospuestos o cancelados) | Reciben características pero no tienen variable objetivo: no entran al entrenamiento |

## 2.3 Características

Para cada partido se calculan características de **cada equipo antes del partido**. Cada una
aparece tres veces: `X_local`, `X_visita` y `dif_X = X_local − X_visita`.

| Característica | Definición | Evidencia (EDA) |
|---|---|---|
| `elo` | Rating Elo antes del partido (detalle abajo) | Resume la fuerza del equipo con toda su historia |
| `pct_victorias` | % de victorias en la temporada | Base del *baseline* "mejor récord" (66.6% en prueba) |
| `partidos_previos` | Partidos jugados en la temporada | Indica qué tan confiables son los promedios |
| `racha` | +n victorias seguidas, −n derrotas seguidas | Forma reciente |
| `diferencial_prom` | Diferencial de puntos medio en los últimos 10 partidos | La señal más fuerte: de 29% a 80% de victorias locales entre deciles |
| `puntos_favor_prom`, `puntos_contra_prom` | Puntos anotados y recibidos, últimos 10 | Ofensiva y defensiva por separado |
| `pct_tc_prom`, `pct_t3_prom` | % de tiros de campo y de triples, últimos 10 | Eficiencia de tiro (del box score de partidos **anteriores**) |
| `rebotes_prom`, `asistencias_prom` | Promedios, últimos 10 | Estilo de juego |
| `descanso` | Días desde su partido anterior (tope de 7) | Con el visitante en *back-to-back* el local gana 60.7% vs 55.5% |
| `back_to_back` | 1 si jugó el día anterior | Ídem |

Contexto del partido:

| Característica | Definición |
|---|---|
| `elo_prob_local` | Probabilidad de victoria local según el Elo, con ventaja de localía |
| `sede_neutral` | 1 si ESPN marca sede neutral o si es la burbuja de 2020 (ESPN no la marca) |
| `es_playoffs` | 1 en Play-In y playoffs |

Las ventanas de 10 partidos y el récord se **reinician cada temporada**, porque las plantillas
cambian. En el primer partido de cada equipo en la temporada esos valores quedan vacíos (1.3% de
los partidos); se imputan en la etapa de entrenamiento.

### Rating Elo

Todos los equipos empiezan en 1500. Después de cada partido:

```
p_local = 1 / (1 + 10^(−(Elo_local + ventaja − Elo_visita) / 400))
cambio  = K · M · (resultado − p_local)        resultado = 1 si ganó el local
M       = (margen + 3)^0.8 / (7.5 + 0.006 · diferencia de Elo a favor del ganador)
```

| Parámetro (`params.yaml`) | Valor | Razón |
|---|---|---|
| `k` | 20 | Velocidad con que el rating reacciona |
| `ventaja_local` | 40 | Equivale a 55.7% de victorias locales entre equipos parejos, la tasa del EDA; 0 en sede neutral |
| `regresion_temporada` | 0.25 | Al iniciar cada temporada el rating regresa 25% hacia 1505 (cambian las plantillas) |

El multiplicador `M` hace que ganar por mucho mueva más el rating, pero amortigua el efecto
cuando gana el favorito. Los parámetros no se ajustaron con el conjunto de prueba y se mantienen
fijos en el entrenamiento (docs/03, sección 3.3).

## 2.4 Cómo se evita la fuga de información

**Por diseño.** `construir_caracteristicas` recorre los partidos en orden cronológico y, en cada
uno, primero **lee** el estado de ambos equipos y después, si el partido terminó, lo **actualiza**
con el resultado. El resultado de un partido solo puede afectar a partidos posteriores. Los
partidos programados reciben características pero no modifican el estado: así se predicen partidos
futuros con el mismo código que se usa para entrenar.

**Con una prueba automática.**
[`test_sin_fuga_resultados_futuros_no_cambian_el_pasado`](../api/tests/test_caracteristicas.py)
toma la copia fija real, altera al azar todos los marcadores y estadísticas desde una fecha de corte
(se prueba con tres fechas) y comprueba que **ninguna** característica de los partidos anteriores
cambie, ni la del propio partido en la fecha de corte.

**La prueba detecta fugas reales.** Para comprobarlo se introdujo a propósito una fuga en una copia
del código (actualizar el estado *antes* de leer las características): las tres variantes de la
prueba fallaron, junto con otras cuatro pruebas de cálculo. Con el código correcto pasan todas.

## 2.5 Paridad entre entrenamiento y producción

El modelo se entrenará con la copia fija, pero en producción predecirá con datos de PostgreSQL.
`--paridad` construye las características por los dos caminos y las compara partido por partido:

```
Copia fija 2026-12-01 vs base de datos, partidos hasta 2026-12-01:
  comparados: 10,609 | sin equivalente en la base: 0 | con alguna característica distinta: 0
  PARIDAD OK
```

Como la base ya tiene partidos posteriores al corte, esta comprobación también confirma, sobre
los datos de producción, que los partidos nuevos no alteran las características de los anteriores.

## 2.6 Chequeo rápido: solo el rating Elo

Antes de entrenar, una comprobación de que las características tienen señal: predecir con
`elo_prob_local` y nada más.

| Conjunto | Partidos | Acierto | Log loss |
|---|---|---|---|
| Entrenamiento (2018-19 a 2023-24) | 7,588 | 64.2% | 0.632 |
| Validación (2024-25) | 1,321 | 65.5% | 0.612 |
| Prueba (2025-26) | 1,322 | 67.9% | 0.601 |
| Producción (2026-27 hasta el corte) | 311 | 65.9% | 0.629 |

El Elo solo ya supera a los *baselines* de la etapa 1 (66.6% de acierto y 0.687 de log loss en
prueba). Será el **modelo de referencia a vencer** en la etapa de entrenamiento.

## 2.7 Cómo ejecutarlo

```bash
docker compose exec api python -m scripts.preparar_datos
```

```bash
docker compose exec api python -m scripts.preparar_datos --paridad
```

```bash
docker compose --profile test run --rm pruebas
```

El primero muestra el reporte de validación, los partidos por conjunto, los faltantes y el chequeo
del Elo. El tercero ejecuta las pruebas automáticas, sin red y usando solo la copia fija.
