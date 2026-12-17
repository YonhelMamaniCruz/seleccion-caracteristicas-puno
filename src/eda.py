"""
Etapa 5: análisis exploratorio (EDA).

Gráficos que describen la base y que justifican la selección de características:
1. % de productores capacitados por año.
2. % de capacitados por provincia.
3. % de capacitados según algunas características (sí / no).
4. Muchas variables casi no cambian (casi todos responden lo mismo).
5. Muchas variables están correlacionadas entre sí (información repetida).

Uso:  python -m src.eda
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.limpieza import OBJETIVO, cargar_limpio, predictores

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_FIGURAS = RAIZ / "reports" / "figures"

# Paleta (validada para daltonismo): azul = serie principal, naranja = segunda serie
AZUL, NARANJA = "#257de0", "#f47230"
GRIS, GRIS_CLARO = "#666666", "#d9d9d9"
TEXTO = "#191919"


def estilo():
    """Estilo común: fondo blanco, cuadrícula suave, sin bordes superiores."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
        "axes.edgecolor": GRIS_CLARO, "axes.labelcolor": TEXTO, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8,
        "xtick.color": GRIS, "ytick.color": GRIS, "text.color": TEXTO,
    })


def guardar(fig, nombre):
    CARPETA_FIGURAS.mkdir(parents=True, exist_ok=True)
    ruta = CARPETA_FIGURAS / nombre
    fig.savefig(ruta, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return ruta


def capacitacion_por_anio(datos):
    tasa = datos.groupby("anio")[OBJETIVO].mean() * 100
    fig, ax = plt.subplots(figsize=(7, 3.6))
    barras = ax.bar(tasa.index.astype(str), tasa.values, color=AZUL, width=0.6)
    ax.bar_label(barras, fmt="%.1f %%", padding=3, color=TEXTO, fontsize=9)
    ax.set_ylabel("% de productores capacitados")
    ax.set_title("Productores de Puno que recibieron capacitación (últimos 3 años)")
    ax.set_ylim(0, tasa.max() * 1.25)
    ax.grid(axis="x", visible=False)
    return guardar(fig, "01_capacitacion_por_anio.png")


def capacitacion_por_provincia(datos):
    tasa = (datos.groupby("provincia")[OBJETIVO].mean() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    barras = ax.barh(tasa.index, tasa.values, color=AZUL, height=0.6)
    ax.bar_label(barras, fmt="%.1f %%", padding=3, color=TEXTO, fontsize=9)
    ax.set_xlabel("% de productores capacitados")
    ax.set_title("Capacitación por provincia de Puno (2015-2022)")
    ax.set_xlim(0, tasa.max() * 1.2)
    ax.grid(axis="y", visible=False)
    return guardar(fig, "02_capacitacion_por_provincia.png")


def capacitacion_segun_factores(datos):
    factores = {
        "pertenece_asociacion": "Pertenece a una asociación",
        "solicito_credito": "Solicitó crédito",
        "tiene_cuenta_ahorro": "Tiene cuenta de ahorro",
        "produce_fibra": "Produce fibra (alpaca/llama)",
        "cultivo_con_riego": "Tiene cultivos con riego",
        "pec_vacunas": "Vacuna a sus animales",
        "sexo_mujer": "Productora mujer",
    }
    filas = []
    for col, etiqueta in factores.items():
        si = datos.loc[datos[col] == 1, OBJETIVO].mean() * 100
        no = datos.loc[datos[col] == 0, OBJETIVO].mean() * 100
        filas.append((etiqueta, si, no))
    tabla = pd.DataFrame(filas, columns=["factor", "si", "no"]).sort_values("si")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    y = np.arange(len(tabla))
    ax.hlines(y, tabla["no"], tabla["si"], color=GRIS_CLARO, linewidth=2)
    ax.scatter(tabla["no"], y, color=NARANJA, s=60, zorder=3, label="No", edgecolor="white", linewidth=1.5)
    ax.scatter(tabla["si"], y, color=AZUL, s=60, zorder=3, label="Sí", edgecolor="white", linewidth=1.5)
    # Etiqueta a la derecha del punto más alejado, para no tapar la línea
    for yi, si, no in zip(y, tabla["si"], tabla["no"]):
        ax.text(max(si, no) + 1, yi, f"sí {si:.0f} % · no {no:.0f} %", va="center",
                fontsize=8.5, color=TEXTO)
    ax.set_yticks(y, tabla["factor"])
    ax.set_xlabel("% de productores capacitados")
    ax.set_xlim(0, tabla[["si", "no"]].max().max() + 22)
    ax.set_title("¿Quiénes reciben más capacitación?")
    ax.legend(title="El productor…", loc="lower right", frameon=False)
    ax.grid(axis="y", visible=False)
    return guardar(fig, "03_capacitacion_segun_factores.png")


def variables_casi_constantes(datos):
    """Para cada variable 0/1: % de productores que responden lo más común."""
    columnas = [c for c in predictores(datos) if set(datos[c].dropna().unique()) <= {0, 1}]
    mayoria = datos[columnas].apply(lambda s: s.value_counts(normalize=True).max() * 100)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.hist(mayoria, bins=np.arange(50, 101, 2.5), color=AZUL, edgecolor="white", linewidth=2)
    ax.axvline(97.5, color=TEXTO, linestyle="--", linewidth=1)
    n_casi = int((mayoria >= 97.5).sum())
    ax.text(96.5, ax.get_ylim()[1] * 0.92, f"{n_casi} variables: más del 97.5 %\nresponde lo mismo",
            ha="right", va="top", fontsize=9)
    ax.set_xlabel("% de productores que da la respuesta más común")
    ax.set_ylabel("Número de variables sí/no")
    ax.set_title(f"Muchas de las {len(columnas)} variables sí/no casi no cambian")
    ax.grid(axis="x", visible=False)
    return guardar(fig, "04_variables_casi_constantes.png")


def correlaciones(datos):
    """Mapa de calor de correlaciones entre prácticas de uso de plaguicidas y vacunas."""
    cols = ["usa_plaguicidas", "agr_usa_plaguicidas", "plag_quimicos", "plag_lee_envase",
            "plag_cumple_dosis", "plag_respeta_tiempo", "plag_almacena_seguro",
            "vacuna_animales", "pec_vacunas", "vac_lee_etiqueta", "vac_guarda_seguro",
            "edad", "educacion"]
    corr = datos[cols].corr()
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    from matplotlib.colors import LinearSegmentedColormap
    mapa = LinearSegmentedColormap.from_list("div", ["#f47230", "#f2f2f2", "#257de0"])
    im = ax.imshow(corr, cmap=mapa, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            valor = corr.iloc[i, j]
            if abs(valor) >= 0.5 and i != j:
                ax.text(j, i, f"{valor:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(valor) > 0.75 else TEXTO)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Correlación")
    ax.set_title("Variables que repiten la misma información")
    return guardar(fig, "05_correlaciones.png")


def generar_todo(datos):
    estilo()
    return [capacitacion_por_anio(datos), capacitacion_por_provincia(datos),
            capacitacion_segun_factores(datos), variables_casi_constantes(datos),
            correlaciones(datos)]


if __name__ == "__main__":
    for ruta in generar_todo(cargar_limpio()):
        print("Guardado:", ruta)
