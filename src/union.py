"""
Etapa 3: integración de datos.

En el archivo de la ENA cada productor ocupa muchas filas: una por parcela,
por cultivo, por especie de animal y por miembro del hogar. Este script deja
UNA FILA POR PRODUCTOR de Puno, con:

1. Variables propias del productor (se repiten igual en todas sus filas):
   prácticas agrícolas y pecuarias, asociación, crédito, gastos, etc.
2. Datos personales del productor (de la fila del hogar donde P1102 = 1).
3. Resúmenes de sus parcelas, cultivos y crianzas (conteos y "alguna vez sí").

Se usan las encuestas 2015, 2016, 2017, 2018, 2019 y 2022:
- 2014: faltan muchas preguntas (inventario de animales, gastos, superficie).
- 2020: no hubo ENA (pandemia).
- 2021: encuesta reducida por la pandemia; no tiene la mitad de las preguntas.
- 2023 y 2024: el archivo no trae el identificador del productor en Puno.

Uso:  python -m src.union
"""

from pathlib import Path

import pandas as pd

from src.carga import cargar_puno

RAIZ = Path(__file__).resolve().parent.parent
ARCHIVO_UNIDO = RAIZ / "data" / "processed" / "ena_puno_productores.csv"

ANIOS = [2015, 2016, 2017, 2018, 2019, 2022]
LLAVE = ["ANIO", "CONGLOMERADO", "NSELUA", "UA"]

# Variable objetivo: ¿recibió capacitación en los últimos 3 años? (1 = sí, 2 = no)
OBJETIVO = "P701"

# Variables que tienen un solo valor por productor (se toma el primero no vacío).
# No se incluye ninguna del bloque 700 (capacitación, asistencia técnica,
# información), porque describen el mismo servicio que queremos predecir,
# ni los gastos en asistencia técnica (P1001A_4 y P1002B_9).
VARIABLES_PRODUCTOR = (
    ["DOMINIO", "P102_1", "P102_2", "P410A", "P418"]
    # Prácticas agrícolas
    + [f"P301A_{i}" for i in range(1, 18)]
    + ["P303B", "P304B", "P309B", "P310B", "P311B", "P312B", "P315B", "P316B",
       "P317B", "P318B", "P319B", "P320B", "P321B", "P322B", "P323B", "P324B"]
    # Prácticas pecuarias y uso de vacunas
    + [f"P501A_{i}" for i in range(1, 23) if i != 16]  # P501A_16 no está en 2022
    + [f"P502B_{i}" for i in range(1, 7)] + [f"P503B_{i}" for i in range(1, 7)]
    + ["P504B", "P505B", "P507B", "P509B", "P511B"]
    # Residuos, inocuidad y certificación
    + [f"P601_{i}" for i in range(1, 7)] + [f"P602_{i}" for i in range(1, 8)]
    + ["P603", "P604"] + [f"P606_{i}" for i in range(1, 6)] + ["P607", "P608"]
    # Organización y finanzas
    + ["P801", "P810", "P901", "P905", "P907"]
    # Gastos (soles, últimos 12 meses). P1002B_1 no está en 2022
    + ["P1001A_1", "P1001A_3", "P1001A_5", "P1001A_TOTAL",
       "P1002B_2", "P1002B_3", "P1002B_4", "P1002B_5", "P1002B_6",
       "P1002B_8", "P1002B_TOTAL", "P1000_TOTAL"]
    # Limitaciones, autoidentificación y vivienda en la parcela
    + [f"P1108_{i}" for i in range(1, 7)] + ["P1109", "P1110"]
)


def primer_valor(grupo):
    """Primer valor no vacío de cada columna dentro de un productor."""
    return grupo.groupby("id_productor", sort=False).first()


def alguna_vez(datos, condicion, nombre):
    """1 si alguna fila del productor cumple la condición, si no 0."""
    return condicion.groupby(datos["id_productor"]).max().astype(int).rename(nombre)


def unir_productores(datos):
    """Convierte las filas de la ENA en una fila por productor."""
    datos = datos[datos["ANIO"].isin(ANIOS)].copy()
    for c in ["CONGLOMERADO", "NSELUA", "UA", "CCPP"]:
        datos[c] = datos[c].astype(str).str.strip()
    datos = datos[datos["CONGLOMERADO"] != ""]
    datos["id_productor"] = datos[LLAVE].astype(str).agg("-".join, axis=1)

    # 1. Variables propias del productor
    base = primer_valor(datos[["id_productor", "ANIO", "CCPP", "FACTOR", OBJETIVO]
                              + VARIABLES_PRODUCTOR])

    # 2. Datos personales del productor (fila del hogar con P1102 = 1)
    persona = datos[datos["P1102"] == 1].groupby("id_productor").first()
    base["sexo_mujer"] = (persona["P1103"] == 2).astype(float).reindex(base.index)
    base["edad"] = persona["P1104_A"].reindex(base.index)
    base["educacion"] = persona["P1105"].reindex(base.index)
    base["lengua_materna"] = persona["P1106"].reindex(base.index)
    base["miembros_hogar"] = datos[datos["P1100"].notna()].groupby("id_productor").size()

    # 3. Resúmenes de parcelas, cultivos y crianzas
    base["n_parcelas"] = datos.groupby("id_productor")["P105_N"].nunique()
    base["n_cultivos"] = datos.groupby("id_productor")["P204_COD"].nunique()
    resumenes = [
        alguna_vez(datos, datos["P111"].isin([1, 2]), "parcela_con_titulo"),
        alguna_vez(datos, datos["P110_2"] == 1, "parcela_comunal"),
        alguna_vez(datos, datos["P110_3"] == 1, "parcela_alquilada"),
        alguna_vez(datos, datos["P212"].between(2, 7), "cultivo_con_riego"),
        alguna_vez(datos, datos["P236"] == 1, "usa_abono"),
        alguna_vez(datos, datos["P238"] == 1, "usa_fertilizantes"),
        alguna_vez(datos, datos["P240"] == 1, "usa_plaguicidas"),
        alguna_vez(datos, (datos["P221_1"] == 1) | (datos["P221_2"] == 1), "vende_cultivos"),
        alguna_vez(datos, datos["P235A_3"].eq(1) | datos["P235A_9"].eq(1), "compra_semilla"),
        alguna_vez(datos, datos["P235A_7"] == 1, "semilla_donada"),
        alguna_vez(datos, datos["P405A"] == 1, "cria_vacunos"),
        alguna_vez(datos, datos["P405A"] == 2, "cria_ovinos"),
        alguna_vez(datos, datos["P405A"] == 4, "cria_porcinos"),
        alguna_vez(datos, datos["P405A"] == 5, "cria_camelidos"),
        alguna_vez(datos, datos["P405A"] == 6, "cria_cuyes"),
        alguna_vez(datos, datos["P405A"] == 7, "cria_aves"),
        alguna_vez(datos, datos["P407A"] == 1, "vacuna_animales"),
        alguna_vez(datos, datos["P411B"] == 1, "produce_leche"),
        alguna_vez(datos, datos["P411B"].isin([4, 5]), "produce_fibra"),
        alguna_vez(datos, datos["P403A_1"] > 0, "vende_animales"),
    ]
    base = base.join(pd.concat(resumenes, axis=1))

    # Número de animales por especie (suma del inventario P402A)
    for codigo, nombre in [(1, "n_vacunos"), (2, "n_ovinos"), (5, "n_camelidos")]:
        filas = datos[datos["P405A"] == codigo]
        base[nombre] = filas.groupby("id_productor")["P402A"].sum().reindex(base.index).fillna(0)

    # Solo productores con la variable objetivo respondida
    base = base[base[OBJETIVO].isin([1, 2])]
    return base.reset_index()


if __name__ == "__main__":
    unidos = unir_productores(cargar_puno())
    ARCHIVO_UNIDO.parent.mkdir(parents=True, exist_ok=True)
    unidos.to_csv(ARCHIVO_UNIDO, index=False)
    print(f"{len(unidos):,} productores y {unidos.shape[1]} columnas -> {ARCHIVO_UNIDO}")
    print(unidos.groupby("ANIO")[OBJETIVO].apply(lambda s: f"{(s == 1).mean():.1%} capacitados"))
