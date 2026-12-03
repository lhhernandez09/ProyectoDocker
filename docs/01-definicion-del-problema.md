# 1. Definición del problema

Primera etapa del ciclo de MLOps: qué se quiere predecir, para quién, cómo se mide el éxito y con qué
datos. Las cifras salen del análisis exploratorio
([`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb)) sobre la copia fija `data/snapshot`
(versión 2026-12-01).

## 1.1 Contexto

La información de la NBA está disponible, pero dispersa: los sitios deportivos muestran el marcador
del día y la tabla actual. El proyecto ya construye un histórico propio de partidos (ETL desde ESPN
hacia PostgreSQL) y un dashboard para compararlos. El siguiente paso natural es **anticipar**
resultados: dado un partido programado, ¿qué tan probable es que gane cada equipo?

## 1.2 Formulación como problema de aprendizaje automático

| | |
|---|---|
| **Pregunta** | ¿Cuál es la probabilidad de que gane el equipo **local**? |
| **Tipo de problema** | Clasificación binaria con salida probabilística |
| **Unidad de predicción** | Un partido entre dos equipos de la NBA: temporada regular, Play-In o playoffs |
| **Momento de la predicción** | Antes del inicio del partido |
| **Variable objetivo** | `gana_local` = 1 si `puntos_local > puntos_visitante`, 0 si no (en la NBA no hay empates) |
| **Información permitida** | Solo partidos **terminados antes** del partido a predecir: récord, diferenciales y estadísticas acumuladas, descanso, localía |
| **Información prohibida** | Cualquier dato del propio partido (marcador, box score, cuartos): solo existe cuando el partido terminó |
| **Fuera del alcance** | Pretemporada (los equipos prueban jugadores) y partidos de exhibición contra equipos que no son de la NBA |

**Usuarios:** aficionados, analistas y periodistas que consultan el dashboard. El modelo entrega una
probabilidad para cada partido próximo y, conforme los partidos terminan, se compara con el resultado
real. No es una herramienta de apuestas.

## 1.3 Métricas

| Métrica | Uso | Por qué |
|---|---|---|
| **Log loss** | **Principal**: selección de modelos y criterio para reemplazar al modelo en producción | Evalúa la calidad de la probabilidad, no solo el acierto: castiga fuerte una predicción muy segura que falla |
| Brier score | Secundaria | Error cuadrático de la probabilidad, más fácil de interpretar |
| Accuracy (umbral 0.5) | Secundaria, para comunicar | "¿En cuántos partidos acertó al ganador?" |
| ROC-AUC | Secundaria | Capacidad de ordenar partidos de más a menos probables |
| Curva de calibración | Diagnóstico | Si el modelo dice 70%, el local debe ganar cerca del 70% de esas veces |

## 1.4 Modelos de referencia (*baselines*)

Reglas simples que cualquier modelo debe superar. Calculadas sin fuga de información en el EDA
(sección 7):

| Baseline | Temporada de prueba (2025-26) |
|---|---|
| Siempre gana el local (accuracy) | 55.5% |
| Gana el equipo con mejor récord previo en la temporada (accuracy) | 66.6% |
| Probabilidad constante = tasa de localía del entrenamiento (log loss) | 0.687 |

## 1.5 Criterios de éxito

En la temporada de **prueba** (2025-26), que el modelo no ve al entrenar ni al elegir
hiperparámetros:

1. **Log loss menor** que el de la probabilidad constante (0.687).
2. **Accuracy mayor** que la del mejor récord previo (66.6%).
3. **Bien calibrado**: en la curva de calibración, las probabilidades predichas y las frecuencias
   observadas no se separan más de 5 puntos porcentuales en los intervalos con suficientes partidos.

Expectativa realista: el resultado de un partido depende de factores que estos datos no tienen
(lesiones, descanso de estrellas, rotaciones). El EDA muestra que el margen es estrecho (el 25.6%
de los partidos se deciden por 5 puntos o menos), así que se espera un acierto de alrededor de 65-70%.

## 1.6 Datos

| | |
|---|---|
| Fuente | API pública no oficial de ESPN (`site.web.api.espn.com`), vía el ETL del contenedor `api` |
| Copia fija | `data/snapshot`, versión 2026-12-01, con huellas SHA-256 y manifiesto |
| Cobertura | Temporadas 2018-19 a 2026-27 (esta última, en curso, hasta la fecha de corte) |
| Población del modelo | 10,542 partidos completados entre equipos NBA (regular, Play-In y playoffs) |
| Calidad | Sin duplicados ni empates; el marcador coincide con la suma de cuartos en todos los partidos. Solo 6 partidos de la población (el Play-In de 2020-21) no tienen box score, y hay un equipo con dos partidos en la misma fecha; ambos casos se tratan en la etapa de validación |

### División temporal

Los partidos forman una serie de tiempo, así que la división es por temporada y nunca aleatoria:

| Conjunto | Temporadas | Partidos | Uso |
|---|---|---|---|
| Entrenamiento | 2018-19 a 2023-24 | 7,588 | Ajustar los modelos |
| Validación | 2024-25 | 1,321 | Elegir modelo e hiperparámetros |
| Prueba | 2025-26 | 1,322 | Evaluación final, una sola vez |
| Producción | 2026-27 en curso | 311 hasta el corte | Predicciones en vivo y monitoreo |

## 1.7 Hallazgos del EDA que guían las siguientes etapas

- **La localía existe, pero cambia.** El local gana el 55.7% de los partidos: 59.1% en 2018-19 y
  58.1% en 2022-23, contra 54.5-55.5% en las demás temporadas recientes y 52.3% en la burbuja de 2020.
  El modelo debe aprenderla de datos recientes y el monitoreo debe vigilarla.
- **El diferencial reciente es la señal más fuerte.** Con la ventaja en diferencial de los 10 partidos
  previos, la tasa de victorias del local va de 29% (decil más desfavorable) a 80% (más favorable).
- **El descanso importa.** Con el visitante en *back-to-back*, el local gana 60.7% (55.5% si ambos
  descansaron); si el local juega en *back-to-back* y el visitante descansó, cae a 48.8%.
- **Características candidatas** para la etapa 2: rating Elo, diferencial y % de victorias previos,
  días de descanso y *back-to-back*, localía (con la burbuja marcada) y medias móviles del box score,
  tolerando faltantes.

## 1.8 Riesgos y limitaciones

- **Fuga de información.** Usar el box score del propio partido daría 80.1% de acierto, una cifra
  engañosa. Todas las características se calculan con partidos anteriores, y en la etapa de
  características habrá una prueba automática que lo verifique.
- **Temporadas atípicas.** La burbuja de 2020 (sede única, sin público) y 2020-21 (aforo limitado)
  reducen la ventaja de localía. ESPN no marca la burbuja como sede neutral: hay que marcarla con su
  rango de fechas.
- **Sin datos de jugadores.** No hay lesiones ni alineaciones: es la principal limitación del modelo.
- **Cambio en el tiempo (*drift*).** La ventaja de localía y el estilo de juego cambian entre
  temporadas. Por eso habrá monitoreo del desempeño en producción y reentrenamiento.
- **Fuente no oficial.** ESPN ya bloqueó un host de su API en 2026. La copia fija garantiza que el
  entrenamiento sea reproducible aunque la fuente cambie.
