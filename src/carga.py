"""
Etapa 2: carga de datos.

Lee el archivo de la Encuesta Nacional Agropecuaria (ENA) 2014-2024 del INEI
(formato SPSS .sav, unos 14.7 GB) y guarda solo las filas del departamento de Puno.

Detalles importantes del archivo:
- Tiene 3.8 millones de filas y 1 679 variables, así que se lee por bloques
  de 100 000 filas para no llenar la memoria.
- Su texto está en codificación ISO-8859-1 (latin-1).
- Algunas columnas de texto libre (nombres, respuestas "otro") tienen bytes
  dañados y hacen fallar la lectura. Por eso se leen solo las columnas numéricas
  y los códigos de ubicación, que son las que necesita el análisis.

Uso desde la terminal (en la carpeta del proyecto):
    python -m src.carga "ruta/al/ENA_2014_2024.sav"
"""

import sys
import time
from pathlib import Path

import pandas as pd
import pyreadstat

RAIZ = Path(__file__).resolve().parent.parent
ARCHIVO_SAV = RAIZ / "data" / "raw" / "ENA_2014_2024.sav"
ARCHIVO_PUNO = RAIZ / "data" / "interim" / "ena_puno_2014_2024.pkl"

CODIFICACION = "ISO-8859-1"
CODIGO_PUNO = "21"
# Códigos de texto que sí necesitamos (identifican al productor y su ubicación)
CODIGOS_TEXTO = ["CCDD", "CCPP", "CCDI", "CONGLOMERADO", "NSELUA", "UA", "UBIGEO"]


def columnas_a_leer(ruta_sav):
    """Devuelve las columnas numéricas más los códigos de ubicación."""
    _, meta = pyreadstat.read_sav(ruta_sav, metadataonly=True, encoding=CODIFICACION)
    tipos = meta.readstat_variable_types
    numericas = [c for c in meta.column_names if tipos[c] == "double"]
    return numericas + CODIGOS_TEXTO, meta.number_rows


def extraer_puno(ruta_sav=ARCHIVO_SAV, destino=ARCHIVO_PUNO, tam_bloque=100_000):
    """Recorre el .sav por bloques y guarda solo las filas de Puno."""
    columnas, total = columnas_a_leer(ruta_sav)
    inicio_reloj = time.time()
    partes = []

    for inicio in range(0, total, tam_bloque):
        bloque, _ = pyreadstat.read_sav(
            ruta_sav, usecols=columnas, encoding=CODIFICACION,
            row_offset=inicio, row_limit=tam_bloque,
        )
        puno = bloque[bloque["CCDD"].astype(str).str.strip() == CODIGO_PUNO]
        if len(puno) > 0:
            partes.append(puno)
        leidas = min(inicio + tam_bloque, total)
        print(f"{leidas:,} de {total:,} filas leídas "
              f"({time.time() - inicio_reloj:.0f} s)", flush=True)

    datos = pd.concat(partes, ignore_index=True)
    Path(destino).parent.mkdir(parents=True, exist_ok=True)
    datos.to_pickle(destino)
    print(f"Puno: {len(datos):,} filas y {datos.shape[1]:,} columnas -> {destino}")
    return datos


def cargar_puno(ruta=ARCHIVO_PUNO):
    """Lee las filas de Puno ya extraídas."""
    return pd.read_pickle(ruta)


if __name__ == "__main__":
    ruta = Path(sys.argv[1]) if len(sys.argv) > 1 else ARCHIVO_SAV
    extraer_puno(ruta)
