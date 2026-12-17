"""
Etapa 4: limpieza de datos.

Toma la base de una fila por productor (Etapa 3) y:
1. Crea la variable objetivo `capacitado` (1 = recibió capacitación en los últimos 3 años).
2. Pone nombres legibles a las variables (el código del INEI se ve en NOMBRES).
3. Recodifica las preguntas sí/no: 1 = sí, 2 = no -> 1 y 0; "no sabe" -> vacío.
4. Rellena con 0 las preguntas que no se hicieron porque no aplicaban
   (por ejemplo, prácticas pecuarias a quien no cría animales). Solo se hace
   en los años en que la pregunta sí existía; si un año no la tenía, queda vacía
   y la imputará el pipeline.
5. Aplica logaritmo a gastos y número de animales (tienen valores muy extremos).
6. Da nombre a las categorías de provincia, lengua materna y autoidentificación.

Todas estas reglas son fijas (no se "aprenden" de los datos), por eso pueden ir
antes de dividir la base sin causar fuga de datos.

Uso:  python -m src.limpieza
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
ARCHIVO_UNIDO = RAIZ / "data" / "processed" / "ena_puno_productores.csv"
ARCHIVO_LIMPIO = RAIZ / "data" / "processed" / "ena_puno_limpio.csv"

OBJETIVO = "capacitado"

# Código del INEI -> nombre legible
NOMBRES = {
    "P102_1": "actividad_agricola", "P102_2": "actividad_pecuaria",
    "P410A": "usa_semen_certificado", "P418": "elabora_derivados",
    # Prácticas agrícolas
    "P301A_1": "agr_analisis_suelo", "P301A_2": "agr_materia_organica",
    "P301A_3": "agr_rotacion_cultivos", "P301A_4": "agr_terrazas_andenes",
    "P301A_5": "agr_arar_tierra", "P301A_6": "agr_desterronar",
    "P301A_7": "agr_nivelar_terreno", "P301A_8": "agr_surcos_contorno",
    "P301A_9": "agr_riego_cantidad", "P301A_10": "agr_riego_frecuencia",
    "P301A_11": "agr_mide_agua", "P301A_12": "agr_mantiene_riego",
    "P301A_13": "agr_usa_abonos", "P301A_14": "agr_usa_fertilizantes",
    "P301A_15": "agr_usa_plaguicidas", "P301A_16": "agr_control_biologico",
    "P301A_17": "agr_manejo_integrado_plagas",
    "P303B": "abono_cantidad_adecuada", "P304B": "abono_buena_calidad",
    "P309B": "fertil_cantidad_adecuada", "P310B": "fertil_buena_calidad",
    "P311B": "fertil_registra_uso", "P312B": "fertil_recomendado_especialista",
    "P315B": "plag_cantidad_adecuada", "P316B": "plag_buena_calidad",
    "P317B": "plag_registra_uso", "P318B": "plag_recomendado_especialista",
    "P319B": "plag_quimicos", "P320B": "plag_lee_envase",
    "P321B": "plag_cumple_dosis", "P322B": "plag_cultivos_indicados",
    "P323B": "plag_respeta_tiempo", "P324B": "plag_almacena_seguro",
    # Prácticas pecuarias
    "P501A_1": "pec_desinfecta", "P501A_2": "pec_area_desinfeccion",
    "P501A_3": "pec_aisla_nuevos", "P501A_4": "pec_aisla_enfermos",
    "P501A_5": "pec_pide_registro_vacunas", "P501A_6": "pec_medicamentos",
    "P501A_7": "pec_vacunas", "P501A_8": "pec_maneja_excrementos",
    "P501A_9": "pec_certificado_transito", "P501A_10": "pec_identifica_ganado",
    "P501A_11": "pec_alimenta_segun_edad", "P501A_12": "pec_analiza_agua_alimento",
    "P501A_13": "pec_controla_pastos", "P501A_14": "pec_suplementos",
    "P501A_15": "pec_almacena_forraje", "P501A_17": "pec_rota_canchas",
    "P501A_18": "pec_clausura_praderas", "P501A_19": "pec_rota_corrales",
    "P501A_20": "pec_siembra_forraje", "P501A_21": "pec_resiembra_pastos",
    "P501A_22": "pec_pastos_con_arboles",
    "P502B_1": "vac_recomienda_tienda", "P502B_2": "vac_recomienda_veterinario",
    "P502B_3": "vac_recomienda_zootecnista", "P502B_4": "vac_recomienda_senasa",
    "P502B_5": "vac_recomienda_el_mismo", "P502B_6": "vac_recomienda_otro",
    "P503B_1": "vac_compra_tienda", "P503B_2": "vac_programa_estatal",
    "P503B_3": "vac_compra_ambulante", "P503B_4": "vac_ong",
    "P503B_5": "vac_compra_feria", "P503B_6": "vac_compra_otro",
    "P505B": "vac_lee_etiqueta", "P507B": "vac_sigue_etiqueta",
    "P509B": "vac_respeta_tiempo", "P511B": "vac_guarda_seguro",
    # Residuos, inocuidad y certificación
    "P601_1": "res_cultivo_quema", "P601_2": "res_cultivo_alimento_animal",
    "P601_3": "res_cultivo_bota", "P601_4": "res_cultivo_abono", "P601_5": "res_cultivo_otro",
    "P602_1": "res_animal_quema", "P602_2": "res_animal_entierra", "P602_3": "res_animal_bota",
    "P602_4": "res_animal_abono", "P602_5": "res_animal_otro",
    "P603": "minas_cerca", "P604": "estado_informo_contaminacion",
    "P606_1": "guarda_refrigerado", "P606_2": "guarda_intemperie",
    "P606_3": "guarda_cuarto_seguro", "P606_4": "guarda_otro", "P606_5": "guarda_venta_inmediata",
    "P607": "sabe_identificar_alimentos", "P608": "tiene_certificacion_calidad",
    # Organización y finanzas
    "P801": "pertenece_asociacion", "P810": "comite_regantes", "P901": "solicito_credito",
    "P905": "tiene_seguro_agrario", "P907": "tiene_cuenta_ahorro",
    # Gastos
    "P1001A_1": "gasto_alquiler_tierras", "P1001A_3": "gasto_agua_riego",
    "P1001A_5": "gasto_derivados_agricolas", "P1001A_TOTAL": "gasto_agricola_total",
    "P1002B_2": "gasto_servicios_veterinarios", "P1002B_3": "gasto_vacunas",
    "P1002B_4": "gasto_medicamentos", "P1002B_5": "gasto_otros_veterinarios",
    "P1002B_6": "gasto_reproduccion", "P1002B_8": "gasto_derivados_pecuarios",
    "P1002B_TOTAL": "gasto_pecuario_total", "P1000_TOTAL": "gasto_total",
    # Productor
    "P1108_1": "limitacion_moverse", "P1108_2": "limitacion_ver", "P1108_3": "limitacion_hablar",
    "P1108_4": "limitacion_oir", "P1108_5": "limitacion_entender",
    "P1108_6": "limitacion_relacionarse", "P1110": "vive_en_parcela",
}

# Preguntas con códigos 1 = sí, 2 = no (3 = no sabe)
# (las de los bloques P502B, P503B, P601, P602 y P606 ya vienen como 0/1).
SI_NO = (["P410A", "P418", "P505B", "P507B", "P509B", "P511B", "P603", "P604",
          "P607", "P608", "P801", "P810", "P901", "P905", "P907", "P1110"]
         + [c for c in NOMBRES if c.startswith(("P301A_", "P501A_", "P1108_"))]
         + [c for c in NOMBRES if c.startswith("P3") and c.endswith("B")])

PROVINCIAS = {
    1: "Puno", 2: "Azángaro", 3: "Carabaya", 4: "Chucuito", 5: "El Collao",
    6: "Huancané", 7: "Lampa", 8: "Melgar", 9: "Moho", 10: "San Antonio de Putina",
    11: "San Román", 12: "Sandia", 13: "Yunguyo",
}
LENGUAS = {1: "quechua", 2: "aimara", 4: "castellano"}       # el resto -> "otra"
AUTOIDENTIFICACION = {1: "quechua", 2: "aimara"}             # el resto -> "otra"

VARIABLES_LOG = ["gasto_alquiler_tierras", "gasto_agua_riego", "gasto_derivados_agricolas",
                 "gasto_agricola_total", "gasto_servicios_veterinarios", "gasto_vacunas",
                 "gasto_medicamentos", "gasto_otros_veterinarios", "gasto_reproduccion",
                 "gasto_derivados_pecuarios", "gasto_pecuario_total", "gasto_total",
                 "n_vacunos", "n_ovinos", "n_camelidos"]

CATEGORICAS = ["provincia", "lengua_materna", "autoidentificacion"]


def recodificar_si_no(serie):
    """1 = sí -> 1, 2 = no -> 0, cualquier otro código (no sabe) -> vacío."""
    return serie.map({1: 1.0, 2: 0.0})


def rellenar_no_aplica(datos, columnas):
    """Pone 0 en los vacíos de los años en que la pregunta sí se hizo."""
    for col in columnas:
        existe_en_anio = datos.groupby("anio")[col].transform(lambda s: s.notna().any())
        datos.loc[existe_en_anio & datos[col].isna(), col] = 0.0
    return datos


def limpiar(unidos):
    # Se juntan todas las columnas en un diccionario y luego se arma la tabla
    columnas = {
        "id_productor": unidos["id_productor"],
        "anio": unidos["ANIO"].astype(int),
        "factor": unidos["FACTOR"],
        OBJETIVO: (unidos["P701"] == 1).astype(int),
    }

    # Variables del INEI con nombre legible (sí/no recodificadas a 1/0)
    for codigo, nombre in NOMBRES.items():
        serie = unidos[codigo]
        columnas[nombre] = recodificar_si_no(serie) if codigo in SI_NO else serie

    # Variables construidas en la Etapa 3 (ya están en 0/1 o son números)
    construidas = ["sexo_mujer", "edad", "educacion", "miembros_hogar", "n_parcelas",
                   "n_cultivos", "parcela_con_titulo", "parcela_comunal", "parcela_alquilada",
                   "cultivo_con_riego", "usa_abono", "usa_fertilizantes", "usa_plaguicidas",
                   "vende_cultivos", "compra_semilla", "semilla_donada", "cria_vacunos",
                   "cria_ovinos", "cria_porcinos", "cria_camelidos", "cria_cuyes", "cria_aves",
                   "vacuna_animales", "produce_leche", "produce_fibra", "vende_animales",
                   "n_vacunos", "n_ovinos", "n_camelidos"]
    for col in construidas:
        columnas[col] = unidos[col]
    columnas["zona_selva"] = (unidos["DOMINIO"] == 7).astype(int)

    # Categóricas con nombres ("otra" si tiene un código distinto a los nombrados)
    columnas["provincia"] = unidos["CCPP"].astype(int).map(PROVINCIAS)
    columnas["lengua_materna"] = unidos["lengua_materna"].map(LENGUAS).where(
        unidos["lengua_materna"].isna() | unidos["lengua_materna"].isin(list(LENGUAS)), "otra")
    columnas["autoidentificacion"] = unidos["P1109"].map(AUTOIDENTIFICACION).where(
        unidos["P1109"].isna() | unidos["P1109"].isin(list(AUTOIDENTIFICACION)), "otra")

    datos = pd.DataFrame(columnas)

    # Preguntas que no aplicaban -> 0 (solo en los años en que existían)
    binarias = [c for c in datos.columns
                if c not in ["id_productor", "anio", "factor", OBJETIVO] + CATEGORICAS
                and set(datos[c].dropna().unique()) <= {0, 1}]
    datos = rellenar_no_aplica(datos, binarias)

    # Logaritmo de gastos y número de animales: log(1 + x)
    for col in VARIABLES_LOG:
        datos[col] = np.log1p(datos[col].clip(lower=0))
        datos = datos.rename(columns={col: "log_" + col})

    return datos


def predictores(datos):
    """Nombres de las columnas que se pueden usar para predecir."""
    return [c for c in datos.columns if c not in ["id_productor", "anio", "factor", OBJETIVO]]


def cargar_limpio(ruta=ARCHIVO_LIMPIO):
    return pd.read_csv(ruta)


if __name__ == "__main__":
    limpio = limpiar(pd.read_csv(ARCHIVO_UNIDO))
    limpio.to_csv(ARCHIVO_LIMPIO, index=False)
    print(f"{len(limpio):,} productores, {len(predictores(limpio))} predictores -> {ARCHIVO_LIMPIO}")
    print(f"Capacitados: {limpio[OBJETIVO].mean():.1%}")
