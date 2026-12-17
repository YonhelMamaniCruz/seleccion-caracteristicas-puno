"""
Diagramas explicativos de la teoría (para el notebook y las diapositivas).

1. Las tres familias de selección de características.
2. Selección fuera vs dentro del pipeline en la validación cruzada.
3. Estructura del pipeline del proyecto.

Uso:  python -m src.diagramas
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.eda import AZUL, GRIS, GRIS_CLARO, NARANJA, TEXTO, guardar

AZUL_SUAVE = "#e3effc"
NARANJA_SUAVE = "#fde8dc"


def caja(ax, x, y, ancho, alto, texto, fondo="white", borde=GRIS_CLARO, tam=10, negrita=False):
    ax.add_patch(FancyBboxPatch((x, y), ancho, alto, boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=fondo, edgecolor=borde, linewidth=1.5))
    ax.text(x + ancho / 2, y + alto / 2, texto, ha="center", va="center", fontsize=tam,
            color=TEXTO, fontweight="bold" if negrita else "normal", wrap=True)


def flecha(ax, x1, y1, x2, y2, color=GRIS):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
                                 color=color, linewidth=1.5))


def lienzo(ancho=10, alto=5):
    fig, ax = plt.subplots(figsize=(ancho, alto))
    ax.set_xlim(0, ancho)
    ax.set_ylim(0, alto)
    ax.axis("off")
    return fig, ax


def familias():
    fig, ax = lienzo(11, 5.2)
    columnas = [
        ("FILTRO", "Puntúa cada variable\nsola, sin el modelo",
         "Varianza\nPrueba F (ANOVA)\nChi-cuadrado\nInformación mutua",
         "Rápido · no ve\ninteracciones", 0.3),
        ("ENVOLTURA (wrapper)", "Prueba subconjuntos\nentrenando el modelo",
         "RFE / RFECV\nSelección secuencial\n(hacia adelante / atrás)",
         "Preciso · lento con\nmuchas variables", 3.95),
        ("EMBEBIDO", "El modelo elige\nmientras aprende",
         "Lasso (L1)\nImportancia de árboles\n(bosque aleatorio)",
         "Equilibrio entre\nvelocidad y precisión", 7.6),
    ]
    for titulo, idea, ejemplos, nota, x in columnas:
        caja(ax, x, 4.0, 3.1, 0.8, titulo, fondo=AZUL, borde=AZUL, tam=11, negrita=True)
        ax.texts[-1].set_color("white")
        caja(ax, x, 2.85, 3.1, 0.95, idea, fondo=AZUL_SUAVE, borde=AZUL_SUAVE, tam=10)
        caja(ax, x, 1.15, 3.1, 1.5, ejemplos, tam=9.5)
        ax.text(x + 1.55, 0.6, nota, ha="center", va="center", fontsize=9, color=GRIS, style="italic")
    ax.text(5.5, 5.05, "Tres familias de métodos de selección de características", ha="center",
            fontsize=13, fontweight="bold", color=TEXTO)
    return guardar(fig, "00a_familias_seleccion.png")


def fuera_vs_dentro():
    fig, ax = lienzo(11, 5.6)
    ax.text(2.7, 5.25, "INCORRECTO: seleccionar antes de validar", ha="center", fontsize=11.5,
            fontweight="bold", color=NARANJA)
    ax.text(8.3, 5.25, "CORRECTO: seleccionar dentro del pipeline", ha="center", fontsize=11.5,
            fontweight="bold", color=AZUL)
    # Izquierda
    caja(ax, 0.6, 4.0, 4.2, 0.75, "Todos los datos (entrenamiento + validación)", fondo=NARANJA_SUAVE,
         borde=NARANJA_SUAVE, tam=9.5)
    flecha(ax, 2.7, 4.0, 2.7, 3.55)
    caja(ax, 0.6, 2.8, 4.2, 0.75, "Elegir las k mejores variables\n(el selector VE las respuestas de validación)",
         tam=9)
    flecha(ax, 2.7, 2.8, 2.7, 2.35)
    caja(ax, 0.6, 1.6, 4.2, 0.75, "Validación cruzada solo del modelo", tam=9.5)
    flecha(ax, 2.7, 1.6, 2.7, 1.15)
    caja(ax, 0.6, 0.35, 4.2, 0.8, "Resultado demasiado optimista\n(fuga de datos)", fondo=NARANJA,
         borde=NARANJA, tam=10, negrita=True)
    ax.texts[-1].set_color("white")
    # Derecha
    caja(ax, 6.2, 4.0, 4.2, 0.75, "Validación cruzada: en cada partición…", fondo=AZUL_SUAVE,
         borde=AZUL_SUAVE, tam=9.5)
    flecha(ax, 8.3, 4.0, 8.3, 3.55)
    caja(ax, 6.2, 1.55, 4.2, 2.0, "", tam=9)
    caja(ax, 6.45, 2.75, 1.75, 0.6, "Entrenamiento\nde la partición", fondo=AZUL_SUAVE, borde=AZUL_SUAVE, tam=8.5)
    caja(ax, 8.4, 2.75, 1.75, 0.6, "Validación\n(no se toca)", tam=8.5)
    ax.text(8.3, 2.2, "pipeline.fit(): imputar → escalar →\nSELECCIONAR → modelo  (solo con entrenamiento)",
            ha="center", va="center", fontsize=8.8)
    ax.text(8.3, 1.75, "pipeline.predict(): misma selección en validación", ha="center", fontsize=8.8,
            color=GRIS)
    flecha(ax, 8.3, 1.55, 8.3, 1.15)
    caja(ax, 6.2, 0.35, 4.2, 0.8, "Resultado honesto", fondo=AZUL, borde=AZUL, tam=10, negrita=True)
    ax.texts[-1].set_color("white")
    return guardar(fig, "00b_fuera_vs_dentro.png")


def estructura_pipeline():
    fig, ax = lienzo(11, 3.6)
    caja(ax, 0.2, 1.3, 1.7, 1.0, "Datos del\nproductor\n(150 variables)", tam=9)
    flecha(ax, 1.9, 1.8, 2.3, 1.8)
    caja(ax, 2.3, 0.35, 3.3, 2.9, "", fondo=AZUL_SUAVE, borde=AZUL_SUAVE)
    ax.text(3.95, 2.95, "1. ColumnTransformer", ha="center", fontsize=10, fontweight="bold")
    caja(ax, 2.45, 1.75, 3.0, 0.95, "Numéricas: imputar (mediana)\n→ filtro de varianza → escalar", tam=8.5)
    caja(ax, 2.45, 0.55, 3.0, 0.95, "Categóricas: imputar (moda)\n→ one-hot", tam=8.5)
    flecha(ax, 5.6, 1.8, 6.0, 1.8)
    caja(ax, 6.0, 1.05, 2.3, 1.5, "2. Selección\nde características\n(filtro / envoltura /\nembebido)",
         fondo=AZUL, borde=AZUL, tam=9, negrita=True)
    ax.texts[-1].set_color("white")
    flecha(ax, 8.3, 1.8, 8.7, 1.8)
    caja(ax, 8.7, 1.2, 2.1, 1.2, "3. Regresión\nlogística\n(balanceada)", tam=9)
    ax.text(5.5, 3.45, "Un solo objeto: se ajusta (fit) solo con datos de entrenamiento",
            ha="center", fontsize=11, fontweight="bold")
    return guardar(fig, "00c_estructura_pipeline.png")


def generar_todo():
    return [familias(), fuera_vs_dentro(), estructura_pipeline()]


if __name__ == "__main__":
    for ruta in generar_todo():
        print("Guardado:", ruta)
