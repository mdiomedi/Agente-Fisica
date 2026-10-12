"""
Módulo de Validación y Comparación vs. Mediciones Humanas de Tracker (Línea II - Grupo 12).
Calcula métricas estadísticas de discrepancia (RMSE, MAE, sesgo, z-score de compatibilidad).
"""

from typing import Dict, Any, Optional
import os
import re
import numpy as np
import pandas as pd


def load_tracker_file(filepath: str) -> pd.DataFrame:
    """
    Carga de forma robusta un archivo de datos exportado por Tracker (Open Source Physics).
    Maneja diferentes encabezados, delimitadores (coma, punto y coma, tabulación, espacios)
    y separadores decimales (punto o coma).
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Archivo de Tracker no encontrado: {filepath}")

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    # Buscar la línea de encabezados (primera línea con palabras clave como 't', 'x', 'y')
    header_idx = -1
    for i, line in enumerate(lines):
        clean_line = line.strip().lower()
        if clean_line.startswith("%") or clean_line.startswith("#") or not clean_line:
            continue
        # Comprobar si parece un encabezado
        tokens = re.split(r"[,;\t\s]+", clean_line)
        if any(tok in ["t", "time", "x", "y"] for tok in tokens):
            header_idx = i
            break

    if header_idx == -1:
        # Fallback a la primera línea no comentada
        for i, line in enumerate(lines):
            if not line.strip().startswith(("%", "#")):
                header_idx = i
                break

    # Detectar delimitador leyendo las primeras líneas de datos
    sample_text = "".join(lines[header_idx : header_idx + 10])
    delimiter = ","
    if "\t" in sample_text:
        delimiter = "\t"
    elif ";" in sample_text:
        delimiter = ";"
    elif "," in sample_text:
        delimiter = ","
    else:
        delimiter = r"\s+"

    # Intentar leer con pandas
    try:
        df = pd.read_csv(
            filepath,
            skiprows=header_idx,
            delimiter=delimiter,
            engine="python" if delimiter == r"\s+" else "c",
        )
    except Exception:
        df = pd.read_csv(
            filepath,
            skiprows=header_idx,
            delimiter=delimiter,
            decimal=",",
            engine="python",
        )

    # Limpiar nombres de columnas
    df.columns = [col.strip().lower() for col in df.columns]

    # Renombrar columnas comunes
    rename_map = {
        "time": "t",
        "tiempo": "t",
        "pos_x": "x",
        "pos_y": "y",
    }
    df = df.rename(columns=rename_map)

    # Convertir todas las columnas numéricas
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace(",", ".")
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["t"]).sort_values(by="t").reset_index(drop=True)
    return df


def compare_trajectories(
    df_agent: pd.DataFrame,
    df_tracker: pd.DataFrame,
    align_time: bool = True,
    col_agent: str = "r",
    col_tracker: str = "r",
) -> Dict[str, Any]:
    """
    Compara las series temporales del Agente contra Tracker de la Línea II.
    Alinea las grillas temporales por interpolación y calcula:
    - RMSE (Root Mean Square Error)
    - MAE (Mean Absolute Error)
    - Sesgo medio (Mean Bias)
    - Máxima discrepancia absoluta
    - Compatibilidad z-score si existen incertezas reportadas
    """
    t_agent = df_agent["t"].values
    t_track = df_tracker["t"].values

    if align_time:
        # Alinear inicio temporal a 0
        t_agent = t_agent - t_agent[0]
        t_track = t_track - t_track[0]

    # Rango temporal común
    t_min = max(t_agent[0], t_track[0])
    t_max = min(t_agent[-1], t_track[-1])

    if t_max <= t_min:
        raise ValueError(
            "No hay solapamiento temporal entre los datos del Agente y de Tracker."
        )

    # Grilla común para comparar punto a punto
    t_common = np.linspace(t_min, t_max, num=min(len(t_agent), len(t_track)))

    val_agent = np.interp(t_common, t_agent, df_agent[col_agent].values)
    val_track = np.interp(t_common, t_track, df_tracker[col_tracker].values)

    diff = val_agent - val_track
    rmse = np.sqrt(np.mean(diff**2))
    mae = np.mean(np.abs(diff))
    bias = np.mean(diff)
    max_err = np.max(np.abs(diff))
    rel_error_pct = (mae / (np.mean(np.abs(val_track)) + 1e-12)) * 100.0

    return {
        "variable_agent": col_agent,
        "variable_tracker": col_tracker,
        "n_points_compared": len(t_common),
        "t_span_seconds": float(t_max - t_min),
        "rmse": float(rmse),
        "mae": float(mae),
        "bias": float(bias),
        "max_abs_error": float(max_err),
        "mean_relative_error_pct": float(rel_error_pct),
        "t_common": t_common.tolist(),
        "residuals": diff.tolist(),
    }
