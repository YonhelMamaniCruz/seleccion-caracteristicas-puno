"""
Etapa 6: pipeline con selección de características.

    Pipeline
    ├── 1. preprocesar  -> ColumnTransformer
    │      ├── numéricas:   SimpleImputer(mediana) -> VarianceThreshold -> StandardScaler
    │      └── categóricas: SimpleImputer(más frecuente) -> OneHotEncoder
    ├── 2. seleccionar  -> el método de selección de características (intercambiable)
    └── 3. modelo       -> LogisticRegression(class_weight="balanced")

La selección va DENTRO del pipeline: así, en cada partición de la validación
cruzada, el selector "aprende" qué variables elegir solo con los datos de
entrenamiento de esa partición. Si se eligiera con toda la base, la evaluación
estaría contaminada (fuga de datos).

Tres familias de métodos:
- Filtro:    puntúa cada variable por separado, sin usar el modelo
             (varianza, prueba F de ANOVA, información mutua).
- Envoltura: prueba subconjuntos de variables con el propio modelo
             (RFE: eliminación recursiva de las variables más débiles).
- Embebido:  el modelo elige mientras aprende
             (regresión logística con penalización L1 / Lasso, bosque aleatorio).
"""

from functools import partial

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import (RFE, SelectFromModel, SelectKBest, VarianceThreshold,
                                       f_classif, mutual_info_classif)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.limpieza import CATEGORICAS

SEMILLA = 42
K_VARIABLES = 20   # número de variables que se pide a los métodos que necesitan un número
ALPHA_LASSO = 200  # con este valor Lasso deja alrededor de 20 variables (se probó 5 a 200)


def preprocesador(numericas, categoricas=CATEGORICAS, umbral_varianza=0.0):
    """ColumnTransformer: imputación, filtro de varianza, escalado y one-hot.

    umbral_varianza = 0 solo quita las columnas constantes. Para una variable sí/no,
    la varianza es p(1-p): un umbral de 0.02 quita las que tienen menos de 2 % de "sí".
    El filtro de varianza va ANTES del escalado (después del escalado todas valen 1).
    """
    rama_numerica = Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("varianza", VarianceThreshold(threshold=umbral_varianza)),
        ("escalar", StandardScaler()),
    ])
    rama_categorica = Pipeline([
        ("imputar", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", rama_numerica, numericas),
        ("cat", rama_categorica, categoricas),
    ], verbose_feature_names_out=False)


def modelo_logistico():
    """Modelo final: regresión logística con pesos balanceados (la clase sí es de 14 %)."""
    return LogisticRegression(max_iter=5000, class_weight="balanced")


def lasso(alpha=None):
    """Regresión logística con penalización L1 pura (l1_ratio = 1).

    En scikit-learn 1.10 la fuerza de la penalización se da con `alpha`:
    cuanto más grande, más coeficientes quedan exactamente en 0 (más variables descartadas).
    """
    return LogisticRegression(l1_ratio=1.0, alpha=alpha if alpha is not None else ALPHA_LASSO,
                              class_weight="balanced", max_iter=5000, random_state=SEMILLA)


def selectores(k=K_VARIABLES):
    """Diccionario nombre -> (familia, selector). 'passthrough' = sin selección."""
    informacion_mutua = partial(mutual_info_classif, random_state=SEMILLA)
    return {
        "Todas las variables": ("Sin selección", "passthrough"),
        "Filtro: varianza": ("Filtro", "passthrough"),  # el filtro se hace en el preprocesador
        "Filtro: prueba F (ANOVA)": ("Filtro", SelectKBest(f_classif, k=k)),
        "Filtro: información mutua": ("Filtro", SelectKBest(informacion_mutua, k=k)),
        "Envoltura: RFE": ("Envoltura", RFE(modelo_logistico(), n_features_to_select=k, step=5)),
        "Embebido: Lasso (L1)": ("Embebido", SelectFromModel(
            lasso(alpha=ALPHA_LASSO))),
        "Embebido: bosque aleatorio": ("Embebido", SelectFromModel(
            RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                   class_weight="balanced", random_state=SEMILLA),
            max_features=k, threshold=-float("inf"))),
    }


def crear_pipeline(numericas, selector="passthrough", umbral_varianza=0.0):
    """Arma el pipeline completo: preprocesar -> seleccionar -> modelo."""
    return Pipeline([
        ("preprocesar", preprocesador(numericas, umbral_varianza=umbral_varianza)),
        ("seleccionar", selector),
        ("modelo", modelo_logistico()),
    ])


def variables_elegidas(pipeline_ajustado):
    """Nombres de las variables que quedaron después del paso de selección."""
    return list(pipeline_ajustado[:-1].get_feature_names_out())
