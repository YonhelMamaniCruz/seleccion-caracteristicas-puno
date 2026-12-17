# Selección de características con pipelines

**Autor:** Yonhel Mamani Cruz (código 230327)  
**Curso:** Ciencia de Datos I – Universidad Nacional del Altiplano  
**Tema:** Selección de características con pipelines  
**Herramientas:** Python, scikit-learn, Positron

> Proyecto en desarrollo.

## Objetivo

Explicar y aplicar la **selección de características dentro de un pipeline** de scikit-learn:
elegir qué variables usa el modelo (métodos de filtro, envoltura y embebidos) aprendiendo
esa elección **solo con los datos de entrenamiento**, para evitar la fuga de datos.
El ejemplo usa datos reales de una encuesta oficial del INEI aplicados a una problemática de Puno.

## Datos

**Encuesta Nacional Agropecuaria (ENA)** del Instituto Nacional de Estadística e Informática (INEI).
Microdatos: https://proyectos.inei.gob.pe/microdatos/ → Consulta por encuestas → ENA.

Se usó el archivo consolidado `ENA_2014_2024.sav` (SPSS, 14.7 GB, 3.8 millones de filas y
1 679 variables). Por su tamaño **no se sube al repositorio**: se coloca en `data/raw/` y
`src/carga.py` extrae las filas de Puno (código de departamento `CCDD = 21`).

## Estructura

```
data/raw/            datos originales del INEI
data/processed/      bases procesadas
notebooks/           notebook principal del análisis
src/                 funciones por etapa
reports/figures/     gráficos
entregables/         ficha de entrega y diapositivas
requirements.txt     dependencias
```

## Cómo reproducir

Requisitos: Python 3.11 o superior y Git.

```
git clone https://github.com/YonhelMamaniCruz/seleccion-caracteristicas-puno.git
cd seleccion-caracteristicas-puno
python -m venv .venv
.venv\Scripts\activate          (Windows)
pip install -r requirements.txt
```
