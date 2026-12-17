# Selección de características con pipelines

**¿Qué productores agropecuarios de Puno reciben capacitación? (ENA 2015-2022)**

**Autor:** Yonhel Mamani Cruz (código 230327)  
**Curso:** Ciencia de Datos I – Universidad Nacional del Altiplano  
**Tema:** Selección de características con pipelines  
**Herramientas:** Python, scikit-learn, Positron

## Índice

1. [Entregables](#entregables)
2. [Pregunta](#pregunta)
3. [Resultados principales](#resultados-principales)
4. [Fundamentos teóricos (resumen)](#fundamentos-teóricos-resumen)
5. [Datos](#datos)
6. [El pipeline](#el-pipeline)
7. [Estructura](#estructura)
8. [Cómo reproducir](#cómo-reproducir)
9. [Limitaciones](#limitaciones)
10. [Referencias](#referencias)

## Entregables

| Entregable | Enlace |
|---|---|
| Video explicativo (YouTube) | [https://youtu.be/yv3nEY4uGSc](https://youtu.be/yv3nEY4uGSc) |
| Diapositivas | [PDF](entregables/Presentacion_Seleccion_Caracteristicas.pdf) · [PPTX](entregables/Presentacion_Seleccion_Caracteristicas.pptx) |
| Ficha de entrega (una página) | [entregables/Ficha_Entrega_Yonhel_Mamani_Cruz.pdf](entregables/Ficha_Entrega_Yonhel_Mamani_Cruz.pdf) |
| Notebook con la teoría y el análisis completo | [notebooks/seleccion_caracteristicas_puno.ipynb](notebooks/seleccion_caracteristicas_puno.ipynb) |

## Pregunta

De las cientos de preguntas que la Encuesta Nacional Agropecuaria hace a cada productor de Puno,
**¿cuáles sirven de verdad para predecir si recibió capacitación en los últimos 3 años?**
¿Y cómo elegirlas sin engañarnos con la fuga de datos?

## Resultados principales

| | Resultado |
|---|---|
| Productores analizados | 8 472 productores de Puno (ENA 2015-2019 y 2022), 150 variables candidatas (167 columnas tras codificar) |
| Recibieron capacitación | 13.9 % (8.3 % en 2022) |
| Fuga de datos (2 000 variables de puro ruido) | ROC-AUC **0.90** seleccionando fuera del pipeline vs **0.52** dentro |
| Mejor método | Lasso L1 (embebido): 23 variables, ROC-AUC 0.788 en validación cruzada |
| Prueba final con 2022 | ROC-AUC **0.828** con 23 variables vs 0.802 con las 167; detecta al 81 % de los capacitados (vs 72 %) |

1. **La selección debe ir dentro del pipeline.** Si se eligen las variables con todos los datos antes de
   validar, 2 000 variables aleatorias parecen un modelo excelente (ROC-AUC 0.90). Dentro del pipeline el
   selector se ajusta en cada partición y aparece la verdad (0.52, es decir, azar).
2. **Pocas variables bastan.** Con 20 de 167 variables se pierde muy poco, y el modelo de 23 variables es
   **mejor** en el año nuevo (2022): menos variables, menos sobreajuste.
3. **Lasso fue el mejor equilibrio** entre desempeño, velocidad e interpretabilidad. RFE (envoltura) rinde
   parecido pero tarda unas 10 veces más; la información mutua fue la más lenta y la más débil.
4. **La estabilidad importa:** 15 variables se eligen en al menos el 80 % de las 20 particiones; esas son
   las que conviene interpretar.
5. **Para Puno:** la capacitación llega sobre todo a productores **asociados** (razón de momios 1.44), de la
   zona de selva (1.41), con más inversión en su actividad (1.36) y vinculados con el Estado y con mercados
   exigentes (certificación de calidad, información sobre inocuidad). El productor aislado queda fuera.
   Son asociaciones, no causas.

![Fuga de datos](reports/figures/06_fuga_ruido_puro.png)
![Comparación de métodos](reports/figures/07_comparacion_metodos.png)

| Método | Variables | ROC-AUC (validación cruzada) |
|---|---|---|
| Todas las variables | 167 | 0.803 |
| Filtro: varianza | 142 | 0.803 |
| Filtro: prueba F | 20 | 0.780 |
| Filtro: información mutua | 20 | 0.763 |
| Envoltura: RFE | 20 | 0.782 |
| **Embebido: Lasso (L1)** | **23** | **0.788** |
| Embebido: bosque aleatorio | 20 | 0.771 |

## Fundamentos teóricos (resumen)

La **selección de características** elige un subconjunto de las variables originales para entrenar el modelo.
Reduce el sobreajuste, la maldición de la dimensionalidad y el costo, y hace el modelo interpretable.
A diferencia de la reducción de dimensionalidad (PCA), conserva las variables originales.

| Familia | Idea | En este proyecto |
|---|---|---|
| Filtro | Puntúa cada variable sola, sin el modelo | `VarianceThreshold`, `SelectKBest(f_classif)`, `SelectKBest(mutual_info_classif)` |
| Envoltura | Prueba subconjuntos entrenando el modelo | `RFE(LogisticRegression)` |
| Embebido | El modelo elige mientras aprende | `SelectFromModel` con Lasso L1 y con bosque aleatorio |

El selector **aprende de los datos**, así que debe ir dentro del `Pipeline`: en cada partición de la
validación cruzada se ajusta solo con el entrenamiento de esa partición (Hastie y otros, 2009, secc. 7.10.2).

## Datos

**Encuesta Nacional Agropecuaria (ENA)** del Instituto Nacional de Estadística e Informática (INEI).
Microdatos: https://proyectos.inei.gob.pe/microdatos/ → Consulta por encuestas → ENA.

- Archivo usado: `ENA_2014_2024.sav` (SPSS consolidado 2014-2024, 14.7 GB, 3.8 millones de filas y
  1 679 variables). Por su tamaño **no se sube al repositorio**; sí se incluyen las bases procesadas de Puno.
- **Puno:** filas con `CCDD = 21` (278 144 filas).
- **Unidad de análisis:** el productor. El archivo tiene una fila por parcela, cultivo, especie y miembro del
  hogar; `src/union.py` deja una fila por productor (llave `ANIO + CONGLOMERADO + NSELUA + UA`).
- **Años:** 2015, 2016, 2017, 2018, 2019 y 2022. Se excluyen 2014 y 2021 (les faltan muchas preguntas),
  2020 (no hubo ENA) y 2023-2024 (no traen el identificador del productor).
- **Variable objetivo:** `capacitado` = 1 si respondió "sí" a la pregunta **P701**
  (*¿ha recibido capacitación en los últimos 3 años?*).
- **Prevención de fuga:** se excluye todo el bloque 700 (temas y entidades de capacitación, asistencia
  técnica, información agropecuaria) y los gastos en asistencia técnica (`P1001A_4`, `P1002B_9`).
- **Entrenamiento:** 2015-2019 (7 021 productores). **Prueba final:** 2022 (1 451 productores).

## El pipeline

```
Pipeline
├── 1. preprocesar  → ColumnTransformer
│      ├── numéricas:   SimpleImputer(mediana) → VarianceThreshold → StandardScaler
│      └── categóricas: SimpleImputer(más frecuente) → OneHotEncoder(handle_unknown="ignore")
├── 2. seleccionar  → filtro / envoltura / embebido (intercambiable)
└── 3. modelo       → LogisticRegression(class_weight="balanced")
```

Validación cruzada estratificada repetida con ROC-AUC, precisión promedio, F1 y *recall* (la clase
"capacitado" es minoritaria). `GridSearchCV` busca el método y su parámetro (k o alpha) y se aplica la
**regla de una desviación estándar** para quedarse con el modelo más simple de desempeño equivalente.

## Estructura

```
data/raw/            aquí va el .sav de la ENA (no se sube por su tamaño)
data/processed/      ena_puno_productores.csv y ena_puno_limpio.csv
notebooks/           seleccion_caracteristicas_puno.ipynb: teoría y análisis completo
src/
  carga.py           lee el .sav por bloques y extrae Puno
  union.py           una fila por productor
  limpieza.py        recodificación, nombres legibles, variable objetivo
  eda.py             gráficos exploratorios
  pipeline.py        ColumnTransformer y selectores de características
  modelado.py        fuga, comparación de métodos, número de variables, estabilidad, búsqueda final
  evaluacion.py      prueba final 2022, curva ROC, matriz de confusión, razones de momios
  diagramas.py       diagramas de la teoría
reports/figures/     gráficos (00a a 12)
reports/*.csv        tablas de resultados
entregables/         diapositivas, ficha de entrega y su código LaTeX
requirements.txt     dependencias
```

## Cómo reproducir

Requisitos: Python 3.11 o superior (probado con Python 3.13) y Git.

1. Clonar el repositorio:
   ```
   git clone https://github.com/YonhelMamaniCruz/seleccion-caracteristicas-puno.git
   cd seleccion-caracteristicas-puno
   ```
2. Crear un entorno virtual e instalar las dependencias:
   ```
   python -m venv .venv
   .venv\Scripts\activate          (Windows)
   source .venv/bin/activate       (macOS / Linux)
   pip install -r requirements.txt
   ```
3. Abrir la carpeta en **Positron**, abrir `notebooks/seleccion_caracteristicas_puno.ipynb`, elegir el
   intérprete de `.venv` y ejecutar **Run All**. Usa la base limpia incluida
   (`data/processed/ena_puno_limpio.csv`) y regenera los gráficos y tablas.

También se puede correr cada etapa desde la terminal, en la carpeta del proyecto:
```
python -m src.diagramas     # diagramas de la teoría
python -m src.eda           # gráficos exploratorios
python -m src.modelado      # experimentos de selección
python -m src.evaluacion    # prueba final con 2022
```

Para regenerar las bases desde cero se necesita `ENA_2014_2024.sav` en `data/raw/`:
```
python -m src.carga         # extrae Puno (tarda por el tamaño del archivo)
python -m src.union         # una fila por productor
python -m src.limpieza      # base limpia
```

Los resultados son reproducibles porque todas las particiones y modelos usan una semilla fija (42).
Se requiere scikit-learn 1.10 o superior (la penalización L1 se escribe con `l1_ratio=1` y `alpha`).

## Limitaciones

- Las razones de momios muestran **asociaciones, no causas** (por ejemplo, la capacitación también puede
  llevar a asociarse).
- Algunas preguntas cambian entre años de la encuesta; los vacíos se imputan dentro del pipeline.
- El modelo no usa los factores de expansión de la encuesta.

## Referencias

- Guyon, I. y Elisseeff, A. (2003). An introduction to variable and feature selection. *Journal of Machine
  Learning Research*, 3, 1157-1182.
- Guyon, I., Weston, J., Barnhill, S. y Vapnik, V. (2002). Gene selection for cancer classification using
  support vector machines. *Machine Learning*, 46, 389-422.
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical
  Society, Series B*, 58(1), 267-288.
- Hastie, T., Tibshirani, R. y Friedman, J. (2009). *The Elements of Statistical Learning* (2.ª ed.).
  Springer. Sección 7.10.2.
- scikit-learn. *Feature selection*. Guía de usuario, sección 1.13.
- INEI. *Encuesta Nacional Agropecuaria (ENA)*. Microdatos.
