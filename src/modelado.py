"""
Etapa 7: modelado y comparaciones (solo con los años de ENTRENAMIENTO 2015-2019).

El año 2022 se guarda aparte y no se mira hasta la evaluación final (Etapa 8).

Experimentos:
1. Fuga de datos con ruido puro: seleccionar variables FUERA vs DENTRO del pipeline.
2. Fuga con datos reales + columnas de ruido: ¿cuánto ruido se "cuela"?
3. Comparación de métodos de selección (filtro, envoltura, embebido).
4. Número de variables vs desempeño (GridSearchCV sobre el pipeline completo).
5. Estabilidad: ¿se eligen las mismas variables en cada partición?
6. Búsqueda final del mejor pipeline (método + número de variables).

Uso:  python -m src.modelado
"""

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_score, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.eda import AZUL, GRIS, GRIS_CLARO, NARANJA, TEXTO, estilo, guardar
from src.limpieza import CATEGORICAS, OBJETIVO, cargar_limpio, predictores
from src.pipeline import SEMILLA, crear_pipeline, lasso, selectores, variables_elegidas

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_REPORTES = RAIZ / "reports"

ANIOS_ENTRENAMIENTO = [2015, 2016, 2017, 2018, 2019]
ANIO_PRUEBA = 2022
METRICAS = ["roc_auc", "average_precision", "f1", "recall", "precision"]


def dividir_por_anio(datos):
    """Entrenamiento: 2015-2019. Prueba: 2022 (el año más reciente)."""
    entrenamiento = datos[datos["anio"].isin(ANIOS_ENTRENAMIENTO)]
    prueba = datos[datos["anio"] == ANIO_PRUEBA]
    return entrenamiento, prueba


def columnas(datos):
    x = predictores(datos)
    numericas = [c for c in x if c not in CATEGORICAS]
    return x, numericas


def validacion(repeticiones=2):
    """Validación cruzada estratificada de 5 particiones, repetida."""
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=repeticiones, random_state=SEMILLA)


# ---------------------------------------------------------------------------
# 1. Fuga de datos con ruido puro
# ---------------------------------------------------------------------------
def fuga_ruido_puro(entrenamiento, n_filas=300, n_ruido=2000, k=20, repeticiones=10):
    """Variables 100 % aleatorias: no pueden predecir nada (ROC-AUC real = 0.5).

    - FUERA del pipeline: se eligen las k "mejores" con TODAS las filas y luego se valida.
    - DENTRO del pipeline: la elección se repite en cada partición solo con su entrenamiento.
    """
    resultados = []
    for r in range(repeticiones):
        azar = np.random.default_rng(SEMILLA + r)
        muestra = entrenamiento.groupby(OBJETIVO, group_keys=False).sample(
            frac=n_filas / len(entrenamiento), random_state=SEMILLA + r)
        y = muestra[OBJETIVO].to_numpy()
        ruido = azar.normal(size=(len(y), n_ruido))
        particiones = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA + r)

        # Incorrecto: seleccionar con todas las filas antes de validar
        elegidas = SelectKBest(f_classif, k=k).fit(ruido, y).get_support()
        auc_fuera = cross_val_score(LogisticRegression(max_iter=2000), ruido[:, elegidas], y,
                                    cv=particiones, scoring="roc_auc").mean()
        # Correcto: la selección es un paso del pipeline
        pipe = Pipeline([("seleccionar", SelectKBest(f_classif, k=k)),
                         ("modelo", LogisticRegression(max_iter=2000))])
        auc_dentro = cross_val_score(pipe, ruido, y, cv=particiones, scoring="roc_auc").mean()
        resultados.append({"repeticion": r + 1, "fuera_del_pipeline": auc_fuera,
                           "dentro_del_pipeline": auc_dentro})
    return pd.DataFrame(resultados)


def grafico_fuga(tabla):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    grupos = [("fuera_del_pipeline", "Selección FUERA del pipeline\n(con todos los datos)", NARANJA),
              ("dentro_del_pipeline", "Selección DENTRO del pipeline\n(en cada partición)", AZUL)]
    for i, (col, etiqueta, color) in enumerate(grupos):
        valores = tabla[col]
        ax.barh(i, valores.mean(), color=color, height=0.55)
        jitter = np.linspace(-0.15, 0.15, len(valores))
        ax.scatter(valores, i + jitter, color="white", edgecolor=TEXTO, s=18, zorder=3, linewidth=0.8)
        ax.text(valores.max() + 0.03, i, f"ROC-AUC = {valores.mean():.2f}", va="center",
                fontsize=10, fontweight="bold")
    ax.axvline(0.5, color=TEXTO, linestyle="--", linewidth=1)
    ax.text(0.505, -0.42, "azar (0.50)", fontsize=8.5, color=GRIS)
    ax.set_yticks([0, 1], [g[1] for g in grupos])
    ax.set_xlim(0, 1.2)
    ax.set_ylim(-0.55, 1.45)
    ax.set_xlabel("ROC-AUC en validación cruzada (puntos: 10 repeticiones)")
    ax.set_title("2 000 variables de puro ruido: la fuga inventa un buen modelo")
    ax.grid(axis="y", visible=False)
    return guardar(fig, "06_fuga_ruido_puro.png")


# ---------------------------------------------------------------------------
# 2. Fuga con datos reales + ruido
# ---------------------------------------------------------------------------
def fuga_datos_reales(entrenamiento, n_ruido=300, k=20):
    """Se agregan columnas de ruido a la base real y se compara fuera vs dentro."""
    x, numericas = columnas(entrenamiento)
    azar = np.random.default_rng(SEMILLA)
    datos = entrenamiento.copy()
    nombres_ruido = [f"ruido_{i:03d}" for i in range(n_ruido)]
    datos = pd.concat([datos, pd.DataFrame(azar.normal(size=(len(datos), n_ruido)),
                                           columns=nombres_ruido, index=datos.index)], axis=1)
    x_total, num_total = x + nombres_ruido, numericas + nombres_ruido
    y = datos[OBJETIVO]
    particiones = validacion()

    # Incorrecto: preprocesar y seleccionar con toda la base, luego validar solo el modelo
    pre = crear_pipeline(num_total)[:-1]   # preprocesar + seleccionar (passthrough)
    matriz = pd.DataFrame(pre.fit_transform(datos[x_total]), columns=pre.get_feature_names_out())
    selector = SelectKBest(f_classif, k=k).fit(matriz, y)
    elegidas_fuera = matriz.columns[selector.get_support()]
    auc_fuera = cross_val_score(LogisticRegression(max_iter=5000, class_weight="balanced"),
                                matriz[elegidas_fuera], y, cv=particiones, scoring="roc_auc")

    # Correcto: todo dentro del pipeline
    pipe = crear_pipeline(num_total, SelectKBest(f_classif, k=k))
    auc_dentro = cross_val_score(pipe, datos[x_total], y, cv=particiones, scoring="roc_auc")

    return pd.DataFrame([
        {"enfoque": "Fuera del pipeline (incorrecto)", "roc_auc": auc_fuera.mean(),
         "de": auc_fuera.std(),
         "ruido_elegido": int(sum(c.startswith("ruido_") for c in elegidas_fuera))},
        {"enfoque": "Dentro del pipeline (correcto)", "roc_auc": auc_dentro.mean(),
         "de": auc_dentro.std(), "ruido_elegido": None},
    ])


# ---------------------------------------------------------------------------
# 3. Comparación de métodos
# ---------------------------------------------------------------------------
def comparar_metodos(entrenamiento):
    x, numericas = columnas(entrenamiento)
    y = entrenamiento[OBJETIVO]
    filas = []
    for nombre, (familia, selector) in selectores().items():
        umbral = 0.02 if "varianza" in nombre else 0.0
        pipe = crear_pipeline(numericas, selector, umbral)
        inicio = time.time()
        res = cross_validate(pipe, entrenamiento[x], y, cv=validacion(), scoring=METRICAS)
        segundos = time.time() - inicio
        n_vars = len(variables_elegidas(pipe.fit(entrenamiento[x], y)))
        fila = {"metodo": nombre, "familia": familia, "n_variables": n_vars,
                "segundos_validacion": round(segundos, 1)}
        for m in METRICAS:
            fila[m] = res[f"test_{m}"].mean()
            fila[m + "_de"] = res[f"test_{m}"].std()
        filas.append(fila)
    return pd.DataFrame(filas)


def grafico_metodos(tabla):
    tabla = tabla.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(tabla))
    colores = [GRIS if f == "Sin selección" else AZUL for f in tabla["familia"]]
    ax.errorbar(tabla["roc_auc"], y, xerr=tabla["roc_auc_de"], fmt="none", ecolor=GRIS_CLARO,
                elinewidth=2, capsize=0)
    ax.scatter(tabla["roc_auc"], y, color=colores, s=70, zorder=3, edgecolor="white", linewidth=1.5)
    for yi, (auc, de, n) in enumerate(zip(tabla["roc_auc"], tabla["roc_auc_de"], tabla["n_variables"])):
        ax.text(auc + de + 0.004, yi, f"{auc:.3f}  ·  {n} variables", va="center", fontsize=9)
    ax.set_yticks(y, tabla["metodo"])
    lim_inf = (tabla["roc_auc"] - tabla["roc_auc_de"]).min() - 0.02
    ax.set_xlim(lim_inf, (tabla["roc_auc"] + tabla["roc_auc_de"]).max() + 0.06)
    ax.set_xlabel("ROC-AUC en validación cruzada (media ± desviación estándar)")
    ax.set_title("Con 20 de 167 variables se pierde muy poco")
    ax.grid(axis="y", visible=False)
    return guardar(fig, "07_comparacion_metodos.png")


# ---------------------------------------------------------------------------
# 4. Número de variables vs desempeño
# ---------------------------------------------------------------------------
def curva_numero_variables(entrenamiento):
    """GridSearchCV sobre el pipeline: varía k (prueba F) y alpha (Lasso)."""
    x, numericas = columnas(entrenamiento)
    y = entrenamiento[OBJETIVO]
    filas = []

    pipe_f = crear_pipeline(numericas, SelectKBest(f_classif))
    malla_k = {"seleccionar__k": [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 60, 80, 120, "all"]}
    busqueda = GridSearchCV(pipe_f, malla_k, cv=validacion(), scoring="roc_auc").fit(entrenamiento[x], y)
    n_total = len(variables_elegidas(crear_pipeline(numericas).fit(entrenamiento[x], y)))
    for params, media, de in zip(busqueda.cv_results_["params"], busqueda.cv_results_["mean_test_score"],
                                 busqueda.cv_results_["std_test_score"]):
        k = params["seleccionar__k"]
        filas.append({"metodo": "Filtro: prueba F", "parametro": str(k),
                      "n_variables": n_total if k == "all" else k, "roc_auc": media, "de": de})

    pipe_l = crear_pipeline(numericas, SelectFromModel(lasso()))
    # Con alpha mayor a ~900 Lasso descarta todas las variables y el modelo no puede ajustarse
    alphas = [5, 20, 50, 100, 200, 300, 400, 500, 600, 700]
    for alpha in alphas:
        pipe_l.set_params(seleccionar__estimator__alpha=alpha)
        auc = cross_val_score(pipe_l, entrenamiento[x], y, cv=validacion(), scoring="roc_auc")
        n_vars = len(variables_elegidas(pipe_l.fit(entrenamiento[x], y)))
        filas.append({"metodo": "Embebido: Lasso (L1)", "parametro": str(alpha),
                      "n_variables": n_vars, "roc_auc": auc.mean(), "de": auc.std()})
    return pd.DataFrame(filas)


def grafico_curva(tabla):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for metodo, color in [("Filtro: prueba F", AZUL), ("Embebido: Lasso (L1)", NARANJA)]:
        t = tabla[tabla["metodo"] == metodo].sort_values("n_variables")
        ax.fill_between(t["n_variables"], t["roc_auc"] - t["de"], t["roc_auc"] + t["de"],
                        color=color, alpha=0.12, linewidth=0)
        ax.plot(t["n_variables"], t["roc_auc"], color=color, linewidth=2, marker="o",
                markersize=5, label=metodo)
    ax.set_xscale("log")
    ticks = [1, 2, 5, 10, 20, 40, 80, 160]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlabel("Número de variables que usa el modelo (escala logarítmica)")
    ax.set_ylabel("ROC-AUC (validación cruzada)")
    ax.set_title("Las primeras 10 a 20 variables dan casi toda la capacidad de predicción")
    ax.legend(frameon=False, loc="lower right")
    return guardar(fig, "08_numero_de_variables.png")


# ---------------------------------------------------------------------------
# 5. Estabilidad de la selección
# ---------------------------------------------------------------------------
def estabilidad(entrenamiento, repeticiones=4):
    """Cuenta en cuántas particiones (de 5 x repeticiones) se elige cada variable."""
    x, numericas = columnas(entrenamiento)
    y = entrenamiento[OBJETIVO]
    conteo = {}
    n_ajustes = 0
    for idx_entrenar, _ in validacion(repeticiones).split(entrenamiento[x], y):
        parte = entrenamiento.iloc[idx_entrenar]
        pipe = crear_pipeline(numericas, SelectFromModel(lasso())).fit(parte[x], parte[OBJETIVO])
        for v in variables_elegidas(pipe):
            conteo[v] = conteo.get(v, 0) + 1
        n_ajustes += 1
    tabla = (pd.Series(conteo, name="veces").sort_values(ascending=False).to_frame())
    tabla["porcentaje"] = tabla["veces"] / n_ajustes * 100
    return tabla.rename_axis("variable").reset_index()


def grafico_estabilidad(tabla, n=25):
    t = tabla.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    colores = [AZUL if p >= 80 else GRIS_CLARO for p in t["porcentaje"]]
    ax.barh(t["variable"], t["porcentaje"], color=colores, height=0.65)
    ax.axvline(80, color=TEXTO, linestyle="--", linewidth=1)
    ax.text(81, 3, "elegida en ≥ 80 %\nde las particiones\n(azul = estable)", fontsize=8.5, va="center")
    ax.set_xlim(0, 105)
    ax.set_xlabel("% de las 20 particiones en que Lasso eligió la variable")
    ax.set_title("Estabilidad: las variables confiables salen siempre")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="y", visible=False)
    return guardar(fig, "09_estabilidad_seleccion.png")


# ---------------------------------------------------------------------------
# 6. Búsqueda final: el método y su parámetro se eligen con GridSearchCV
# ---------------------------------------------------------------------------
def busqueda_final(entrenamiento):
    """GridSearchCV sobre el pipeline completo + regla de una desviación estándar.

    1. GridSearchCV prueba el método (prueba F o Lasso) y su parámetro (k o alpha).
    2. El mejor ROC-AUC casi siempre usa muchas variables. Por eso se aplica la
       "regla de una desviación estándar": entre los candidatos cuyo ROC-AUC está a
       menos de una desviación estándar del mejor, se elige el que usa MENOS variables.
    3. Ese pipeline se vuelve a entrenar con todos los años de entrenamiento.
    """
    x, numericas = columnas(entrenamiento)
    y = entrenamiento[OBJETIVO]
    pipe = crear_pipeline(numericas, SelectKBest(f_classif))
    malla = [
        {"seleccionar": [SelectKBest(f_classif)], "seleccionar__k": [10, 15, 20, 30, 40, 60]},
        {"seleccionar": [SelectFromModel(lasso())],
         "seleccionar__estimator__alpha": [50, 100, 200, 300, 400, 500]},
    ]
    busqueda = GridSearchCV(pipe, malla, cv=validacion(), scoring="roc_auc", refit=False)
    busqueda.fit(entrenamiento[x], y)

    filas = []
    for params, media, de in zip(busqueda.cv_results_["params"],
                                 busqueda.cv_results_["mean_test_score"],
                                 busqueda.cv_results_["std_test_score"]):
        candidato = clone(pipe).set_params(**params).fit(entrenamiento[x], y)
        es_lasso = "seleccionar__estimator__alpha" in params
        filas.append({
            "metodo": "Embebido: Lasso (L1)" if es_lasso else "Filtro: prueba F",
            "parametro": (f"alpha={params['seleccionar__estimator__alpha']}" if es_lasso
                          else f"k={params['seleccionar__k']}"),
            "n_variables": len(variables_elegidas(candidato)),
            "roc_auc": media, "de": de, "params": params,
        })
    tabla = pd.DataFrame(filas)
    mejor = tabla.loc[tabla["roc_auc"].idxmax()]
    umbral = mejor["roc_auc"] - mejor["de"]
    aceptables = tabla[tabla["roc_auc"] >= umbral]
    elegido = aceptables.sort_values(["n_variables", "roc_auc"], ascending=[True, False]).iloc[0]
    tabla["elegido"] = tabla.index == elegido.name

    final = clone(pipe).set_params(**elegido["params"]).fit(entrenamiento[x], y)
    resumen = {"mejor_roc_auc": mejor["roc_auc"], "mejor_parametro": mejor["parametro"],
               "mejor_n_variables": mejor["n_variables"], "umbral": umbral,
               "elegido_metodo": elegido["metodo"], "elegido_parametro": elegido["parametro"],
               "elegido_n_variables": elegido["n_variables"], "elegido_roc_auc": elegido["roc_auc"]}
    return final, tabla.drop(columns="params"), resumen


def ejecutar_todo():
    estilo()
    datos = cargar_limpio()
    entrenamiento, _ = dividir_por_anio(datos)
    CARPETA_REPORTES.mkdir(exist_ok=True)

    print("1. Fuga con ruido puro…")
    t1 = fuga_ruido_puro(entrenamiento)
    t1.to_csv(CARPETA_REPORTES / "resultados_fuga_ruido.csv", index=False)
    grafico_fuga(t1)
    print(t1.mean().round(3).to_string())

    print("2. Fuga con datos reales + ruido…")
    t2 = fuga_datos_reales(entrenamiento)
    t2.to_csv(CARPETA_REPORTES / "resultados_fuga_datos_reales.csv", index=False)
    print(t2.round(3).to_string())

    print("3. Comparación de métodos…")
    t3 = comparar_metodos(entrenamiento)
    t3.to_csv(CARPETA_REPORTES / "resultados_metodos.csv", index=False)
    grafico_metodos(t3)
    print(t3[["metodo", "n_variables", "roc_auc", "average_precision", "f1", "recall",
              "segundos_validacion"]].round(3).to_string())

    print("4. Número de variables…")
    t4 = curva_numero_variables(entrenamiento)
    t4.to_csv(CARPETA_REPORTES / "resultados_numero_variables.csv", index=False)
    grafico_curva(t4)
    print(t4.round(3).to_string())

    print("5. Estabilidad…")
    t5 = estabilidad(entrenamiento)
    t5.to_csv(CARPETA_REPORTES / "resultados_estabilidad.csv", index=False)
    grafico_estabilidad(t5)
    print(t5.head(30).round(1).to_string())

    print("6. Búsqueda final…")
    final, t6, resumen = busqueda_final(entrenamiento)
    t6.to_csv(CARPETA_REPORTES / "resultados_busqueda_final.csv", index=False)
    print(t6.round(3).to_string())
    print(resumen)
    return final


if __name__ == "__main__":
    ejecutar_todo()
