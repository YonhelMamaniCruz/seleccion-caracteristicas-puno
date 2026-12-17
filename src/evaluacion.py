"""
Etapa 8: evaluación final e interpretación.

- Se entrena con 2015-2019 y se evalúa UNA sola vez con 2022 (datos que el modelo
  nunca vio, ni para entrenar ni para elegir variables o parámetros).
- Se compara el pipeline elegido en la Etapa 7 (Lasso, regla de una desviación
  estándar) con el pipeline que usa todas las variables.
- Se interpretan las variables elegidas con razones de momios (odds ratios).

Uso:  python -m src.evaluacion
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_classif
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)

from src.eda import AZUL, GRIS, NARANJA, TEXTO, estilo, guardar
from src.limpieza import OBJETIVO, cargar_limpio
from src.modelado import CARPETA_REPORTES, columnas, dividir_por_anio
from src.pipeline import crear_pipeline, lasso, variables_elegidas

# Descripción sencilla de las variables que suelen quedar elegidas
DESCRIPCION = {
    "estado_informo_contaminacion": "El Estado le informó sobre contaminación de alimentos",
    "sabe_identificar_alimentos": "Sabe que sus alimentos deben estar identificados",
    "tiene_certificacion_calidad": "Sus productos tienen certificación de calidad",
    "pertenece_asociacion": "Pertenece a una asociación o cooperativa",
    "solicito_credito": "Solicitó crédito",
    "zona_selva": "Vive en la zona de selva de Puno",
    "semilla_donada": "Recibió semillas donadas por una institución",
    "cria_aves": "Cría aves de corral",
    "educacion": "Nivel educativo (1 = sin nivel … 10 = universitaria)",
    "miembros_hogar": "Número de miembros del hogar",
    "log_gasto_total": "Gasto total en la actividad agropecuaria (log)",
    "log_gasto_reproduccion": "Gasto en reproducción animal (log)",
    "log_gasto_otros_veterinarios": "Gasto en otros productos veterinarios (log)",
    "log_gasto_pecuario_total": "Gasto pecuario total (log)",
    "pec_suplementos": "Da suplementos a sus animales",
    "pec_vacunas": "Vacuna a sus animales",
    "vac_sigue_etiqueta": "Sigue la etiqueta al aplicar vacunas",
    "vac_recomienda_veterinario": "Un veterinario le recomienda las vacunas",
    "vac_compra_feria": "Compra vacunas en ferias informales",
    "usa_semen_certificado": "Usa semen o embriones certificados",
    "agr_rotacion_cultivos": "Rota sus cultivos",
    "agr_manejo_integrado_plagas": "Aplica manejo integrado de plagas",
    "plag_recomendado_especialista": "Un especialista le recomienda los plaguicidas",
}


def pipeline_elegido(numericas):
    """Reconstruye el pipeline elegido en la Etapa 7 a partir de su tabla de resultados."""
    tabla = pd.read_csv(CARPETA_REPORTES / "resultados_busqueda_final.csv")
    elegido = tabla[tabla["elegido"]].iloc[0]
    valor = elegido["parametro"].split("=")[1]
    if elegido["metodo"].startswith("Embebido"):
        selector = SelectFromModel(lasso(alpha=float(valor)))
    else:
        selector = SelectKBest(f_classif, k=int(valor))
    return crear_pipeline(numericas, selector), elegido


def metricas(y, probabilidad, umbral=0.5):
    prediccion = (probabilidad >= umbral).astype(int)
    return {
        "roc_auc": roc_auc_score(y, probabilidad),
        "average_precision": average_precision_score(y, probabilidad),
        "recall": recall_score(y, prediccion),
        "precision": precision_score(y, prediccion),
        "f1": f1_score(y, prediccion),
        "exactitud": accuracy_score(y, prediccion),
    }


def evaluar(datos):
    entrenamiento, prueba = dividir_por_anio(datos)
    x, numericas = columnas(datos)
    y_ent, y_pru = entrenamiento[OBJETIVO], prueba[OBJETIVO]

    elegido, fila = pipeline_elegido(numericas)
    modelos = {
        f"Con selección ({fila['n_variables']} variables, Lasso)": elegido,
        "Sin selección (todas las variables)": crear_pipeline(numericas),
    }
    filas, probabilidades = [], {}
    for nombre, pipe in modelos.items():
        pipe.fit(entrenamiento[x], y_ent)
        prob = pipe.predict_proba(prueba[x])[:, 1]
        probabilidades[nombre] = prob
        filas.append({"modelo": nombre, "n_variables": len(variables_elegidas(pipe)),
                      **metricas(y_pru, prob)})
    # Línea base: adivinar al azar respetando la proporción de capacitados
    azar = np.random.default_rng(42).random(len(y_pru))
    filas.append({"modelo": "Azar (línea base)", "n_variables": 0, **metricas(y_pru, azar)})
    return pd.DataFrame(filas), modelos, probabilidades, y_pru


def grafico_roc(probabilidades, y):
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for (nombre, prob), color in zip(probabilidades.items(), [AZUL, NARANJA]):
        fpr, tpr, _ = roc_curve(y, prob)
        ax.plot(fpr, tpr, color=color, linewidth=2,
                label=f"{nombre}\nROC-AUC = {roc_auc_score(y, prob):.3f}")
    ax.plot([0, 1], [0, 1], color=GRIS, linestyle="--", linewidth=1, label="Azar (0.50)")
    ax.set_xlabel("Falsos positivos (1 - especificidad)")
    ax.set_ylabel("Verdaderos positivos (sensibilidad)")
    ax.set_title("Prueba final con la ENA 2022")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_aspect("equal")
    return guardar(fig, "10_curva_roc_2022.png")


def grafico_confusion(pipe, prueba, x):
    pred = pipe.predict(prueba[x])
    matriz = confusion_matrix(prueba[OBJETIVO], pred)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    from matplotlib.colors import LinearSegmentedColormap
    ConfusionMatrixDisplay(matriz, display_labels=["No capacitado", "Capacitado"]).plot(
        ax=ax, cmap=LinearSegmentedColormap.from_list("azul", ["#f2f7fd", AZUL]), colorbar=False,
        values_format="d")
    ax.set_xlabel("Predicción del modelo")
    ax.set_ylabel("Realidad (ENA 2022)")
    ax.set_title("Matriz de confusión del modelo elegido")
    ax.grid(False)
    return guardar(fig, "11_matriz_confusion_2022.png")


def razones_de_momios(pipe):
    """exp(coeficiente): cuánto cambian las chances de estar capacitado
    cuando la variable sube una desviación estándar (o pasa de 0 a 1 escalado)."""
    tabla = pd.DataFrame({"variable": variables_elegidas(pipe),
                          "coeficiente": pipe.named_steps["modelo"].coef_[0]})
    tabla["razon_de_momios"] = np.exp(tabla["coeficiente"])
    tabla["descripcion"] = tabla["variable"].map(DESCRIPCION).fillna(tabla["variable"])
    return tabla.sort_values("razon_de_momios")


def grafico_momios(tabla):
    fig, ax = plt.subplots(figsize=(8, 6.6))
    colores = [AZUL if r >= 1 else NARANJA for r in tabla["razon_de_momios"]]
    ax.barh(tabla["descripcion"], tabla["razon_de_momios"] - 1, left=1, color=colores, height=0.65)
    ax.axvline(1, color=TEXTO, linewidth=1)
    ax.set_xscale("log")
    ticks = [0.75, 0.9, 1, 1.1, 1.25, 1.5]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(min(0.72, tabla["razon_de_momios"].min() * 0.95),
                max(1.6, tabla["razon_de_momios"].max() * 1.05))
    ax.set_xlabel("Razón de momios (por 1 desviación estándar; > 1 = más chance de capacitación)")
    ax.set_title("¿Qué se asocia con recibir capacitación?")
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="y", visible=False)
    return guardar(fig, "12_razones_de_momios.png")


def ejecutar_todo():
    estilo()
    datos = cargar_limpio()
    tabla, modelos, probabilidades, y_pru = evaluar(datos)
    tabla.to_csv(CARPETA_REPORTES / "resultados_prueba_2022.csv", index=False)
    print(tabla.round(3).to_string())

    _, prueba = dividir_por_anio(datos)
    x, _ = columnas(datos)
    elegido = list(modelos.values())[0]
    grafico_roc(probabilidades, y_pru)
    grafico_confusion(elegido, prueba, x)
    momios = razones_de_momios(elegido)
    momios.to_csv(CARPETA_REPORTES / "razones_de_momios.csv", index=False)
    grafico_momios(momios)
    print(momios[["variable", "razon_de_momios"]].round(2).to_string())
    print(confusion_matrix(prueba[OBJETIVO], elegido.predict(prueba[x])))


if __name__ == "__main__":
    ejecutar_todo()
