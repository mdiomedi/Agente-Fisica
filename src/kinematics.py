"""
Módulo de Procesamiento Cinemático Vectorial, Filtrado y Propagación de Incertezas.

Diseñado con enfoque modular y pedagógico progresivo ("Anti-Choclo"):
1. Cinemática Cartesiana Base (1D/2D: Caída libre, tiro vertical, pelota cayendo).
2. Cinemática Curvilínea y Circular (MCU/MCUV: polares, versores intrínsecos, a_n vs omega^2*R).
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit


def compute_cartesian_kinematics(
    df: pd.DataFrame,
    savgol_window: int = 15,
    savgol_polyorder: int = 3,
) -> pd.DataFrame:
    """
    Calcula magnitudes cinemáticas en coordenadas cartesianas (1D o 2D) para movimientos
    generales (ej. pelota cayendo, caída libre, tiro vertical, proyectil).

    Aplica las directivas de la cátedra:
    - Derivadas por diferencias finitas (np.gradient).
    - Comparación obligatoria de magnitudes CRUDAS vs FILTRADAS con Savitzky-Golay.
    """
    df_out = df.copy()
    df_out = df_out.sort_values(by="t").reset_index(drop=True)
    t = df_out["t"].values
    x = df_out["x"].values
    y = df_out["y"].values

    n_pts = len(t)
    if n_pts < savgol_window:
        savgol_window = max(5, (n_pts // 2) * 2 - 1)
        if savgol_window <= savgol_polyorder:
            savgol_polyorder = max(1, savgol_window - 2)

    # 1. Filtrado Savitzky-Golay sobre posiciones medidas
    x_filt = savgol_filter(x, window_length=savgol_window, polyorder=savgol_polyorder)
    y_filt = savgol_filter(y, window_length=savgol_window, polyorder=savgol_polyorder)

    df_out["x_filt"] = x_filt
    df_out["y_filt"] = y_filt

    # 2. Derivadas CRUDAS (sin filtrado previo ni posterior)
    vx_raw = np.gradient(x, t)
    vy_raw = np.gradient(y, t)
    ax_raw = np.gradient(vx_raw, t)
    ay_raw = np.gradient(vy_raw, t)

    df_out["vx_raw"] = vx_raw
    df_out["vy_raw"] = vy_raw
    df_out["v_mag_raw"] = np.sqrt(vx_raw**2 + vy_raw**2)
    df_out["ax_raw"] = ax_raw
    df_out["ay_raw"] = ay_raw
    df_out["a_mag_raw"] = np.sqrt(ax_raw**2 + ay_raw**2)

    # 3. Derivadas FILTRADAS (posiciones filtradas + derivada suavizada)
    vx_filt = np.gradient(x_filt, t)
    vy_filt = np.gradient(y_filt, t)
    vx_filt = savgol_filter(vx_filt, window_length=savgol_window, polyorder=savgol_polyorder)
    vy_filt = savgol_filter(vy_filt, window_length=savgol_window, polyorder=savgol_polyorder)

    ax_filt = np.gradient(vx_filt, t)
    ay_filt = np.gradient(vy_filt, t)
    ax_filt = savgol_filter(ax_filt, window_length=savgol_window, polyorder=savgol_polyorder)
    ay_filt = savgol_filter(ay_filt, window_length=savgol_window, polyorder=savgol_polyorder)

    df_out["vx_filt"] = vx_filt
    df_out["vy_filt"] = vy_filt
    df_out["v_mag_filt"] = np.sqrt(vx_filt**2 + vy_filt**2)
    df_out["ax_filt"] = ax_filt
    df_out["ay_filt"] = ay_filt
    df_out["a_mag_filt"] = np.sqrt(ax_filt**2 + ay_filt**2)

    return df_out


def fit_free_fall(t: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """
    Ajuste por cuadrados mínimos para caída libre / MRUV vertical:
    y(t) = y_0 + v_0 * t - 0.5 * g * t^2

    Retorna parámetros con incerteza (y_0, v_0, g), R^2 y contraste con g_teorico = 9.80 m/s^2.
    """
    def model_free_fall(time, y0, v0, g):
        return y0 + v0 * time - 0.5 * g * (time**2)

    p0 = [float(y[0]), float((y[-1] - y[0]) / max(1e-6, (t[-1] - t[0]))), 9.8]
    popt, pcov = curve_fit(model_free_fall, t, y, p0=p0)
    perr = np.sqrt(np.diag(pcov))

    y0, v0, g = popt
    sigma_y0, sigma_v0, sigma_g = perr

    residuals = y - model_free_fall(t, *popt)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "model": "Caída Libre (MRUV)",
        "y_0": float(y0),
        "sigma_y_0": float(sigma_y0),
        "v_0": float(v0),
        "sigma_v_0": float(sigma_v0),
        "g": float(g),
        "sigma_g": float(sigma_g),
        "g_theoretical": 9.80665,
        "discrepancy_g": float(abs(g - 9.80665)),
        "r_squared": float(r_squared),
        "rmse_residuals": float(np.sqrt(np.mean(residuals**2))),
        "covariance_matrix": pcov.tolist(),
    }


def compute_circular_kinematics(
    df: pd.DataFrame,
    xc: float,
    yc: float,
    savgol_window: int = 15,
    savgol_polyorder: int = 3,
) -> pd.DataFrame:
    """
    Procesa la tabla de datos de posición (t, x, y) y calcula las magnitudes cinemáticas
    específicas de movimiento circular:
    - Conversión a coordenadas polares relativas al centro (r, theta unwrapped).
    - Descomposición en versores intrínsecos (u_t tangente, u_n normal centrípeto).
    - Velocidad angular omega y aceleración angular alpha.
    - Aceleración tangencial a_t y normal a_n.
    - Contraste físico obligatorio: a_n (de la derivada) vs omega^2 * R.
    """
    # 1. Base cartesiana filtrada
    df_out = compute_cartesian_kinematics(
        df=df,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
    )

    t = df_out["t"].values
    x = df_out["x"].values
    y = df_out["y"].values

    n_pts = len(t)
    if n_pts < savgol_window:
        savgol_window = max(5, (n_pts // 2) * 2 - 1)
        if savgol_window <= savgol_polyorder:
            savgol_polyorder = max(1, savgol_window - 2)

    # Coordenadas relativas al centro de rotación (xc, yc)
    dx = x - xc
    dy = y - yc

    # Radio y ángulo polar (desenrollado continuo para evitar saltos de 2*pi)
    r = np.sqrt(dx**2 + dy**2)
    theta_raw = np.arctan2(dy, dx)
    theta = np.unwrap(theta_raw)

    theta_filt = savgol_filter(theta, window_length=savgol_window, polyorder=savgol_polyorder)

    df_out["r"] = r
    df_out["theta"] = theta
    df_out["theta_filt"] = theta_filt

    # Velocidad angular y aceleración angular (crudas y filtradas)
    omega_raw = np.gradient(theta, t)
    alpha_raw = np.gradient(omega_raw, t)

    omega_filt = np.gradient(theta_filt, t)
    omega_filt = savgol_filter(omega_filt, window_length=savgol_window, polyorder=savgol_polyorder)
    alpha_filt = np.gradient(omega_filt, t)
    alpha_filt = savgol_filter(alpha_filt, window_length=savgol_window, polyorder=savgol_polyorder)

    df_out["omega_raw"] = omega_raw
    df_out["alpha_raw"] = alpha_raw
    df_out["omega_filt"] = omega_filt
    df_out["alpha_filt"] = alpha_filt

    # 2. Versores Intrínsecos
    # u_t = (-sin(theta), cos(theta)) en sentido antihorario
    # u_n = (-cos(theta), -sin(theta)) apuntando hacia el centro
    cos_th = np.cos(theta_filt)
    sin_th = np.sin(theta_filt)

    ut_x = -sin_th
    ut_y = cos_th
    un_x = -cos_th
    un_y = -sin_th

    df_out["ut_x"] = ut_x
    df_out["ut_y"] = ut_y
    df_out["un_x"] = un_x
    df_out["un_y"] = un_y

    # 3. Proyecciones en componentes intrínsecas
    # Velocidad: v = v_t * u_t + v_n * u_n
    vx_filt = df_out["vx_filt"].values
    vy_filt = df_out["vy_filt"].values
    ax_filt = df_out["ax_filt"].values
    ay_filt = df_out["ay_filt"].values

    vt = vx_filt * ut_x + vy_filt * ut_y
    vn = vx_filt * un_x + vy_filt * un_y  # En MCU debe ser ~ 0

    # Aceleración: a = a_t * u_t + a_n * u_n
    at = ax_filt * ut_x + ay_filt * ut_y
    an_deriv = ax_filt * un_x + ay_filt * un_y

    # Aceleración centrípeta cinemática: a_n = omega^2 * R = vt^2 / R
    an_cin = (omega_filt**2) * r

    df_out["v_tangencial"] = vt
    df_out["v_normal_residuo"] = vn
    df_out["a_tangencial"] = at
    df_out["a_centripeta_derivada"] = an_deriv
    df_out["a_centripeta_cinematica"] = an_cin
    df_out["discrepancia_an"] = an_deriv - an_cin

    return df_out


def get_kinematic_vectors(
    df: pd.DataFrame,
    frame_index: Optional[int] = None,
    motion_type: Optional[str] = None,
) -> Dict[str, Any]:
    """Extrae los vectores cinemáticos de un cuadro representativo.

    Solo selecciona valores ya calculados por ``compute_cartesian_kinematics``
    o ``compute_circular_kinematics``; no deriva magnitudes nuevas. Los
    vectores están expresados en coordenadas físicas: X hacia la derecha e
    Y hacia arriba. Si un dato no existe en el DataFrame, se omite.
    """
    if df is None or len(df) == 0:
        raise ValueError("El DataFrame cinemático está vacío.")

    index = len(df) // 2 if frame_index is None else int(frame_index)
    index = max(0, min(index, len(df) - 1))
    row = df.iloc[index]

    def _value(name: str) -> Optional[float]:
        if name not in df.columns:
            return None
        try:
            value = float(row[name])
        except (TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None

    vectors: Dict[str, Any] = {"frame_index": index}
    if motion_type is not None:
        vectors["motion_type"] = motion_type

    frame = _value("frame")
    if frame is not None:
        vectors["frame"] = int(frame)
    t = _value("t")
    if t is not None:
        vectors["t"] = t

    x = _value("x_filt")
    y = _value("y_filt")
    if x is not None and y is not None:
        vectors["position"] = {"x": x, "y": y, "unit": "m"}

    vx = _value("vx_filt")
    vy = _value("vy_filt")
    if vx is not None and vy is not None:
        velocity: Dict[str, Any] = {"vx": vx, "vy": vy, "unit": "m/s"}
        speed = _value("v_mag_filt")
        if speed is not None:
            velocity["magnitude"] = speed
        vectors["velocity"] = velocity

    ax = _value("ax_filt")
    ay = _value("ay_filt")
    if ax is not None and ay is not None:
        acceleration: Dict[str, Any] = {
            "ax": ax,
            "ay": ay,
            "unit": "m/s²",
        }
        magnitude = _value("a_mag_filt")
        if magnitude is not None:
            acceleration["magnitude"] = magnitude
        vectors["acceleration"] = acceleration

    for name, key in (
        ("theta_filt", "theta"),
        ("omega_filt", "omega"),
        ("alpha_filt", "alpha"),
        ("r", "radius"),
    ):
        value = _value(name)
        if value is not None:
            vectors[key] = value

    basis: Dict[str, Dict[str, float]] = {}
    for prefix, key in (("ut", "tangent"), ("un", "normal")):
        bx = _value(f"{prefix}_x")
        by = _value(f"{prefix}_y")
        if bx is not None and by is not None:
            basis[key] = {"x": bx, "y": by}
    if basis:
        vectors["basis"] = basis

    intrinsic: Dict[str, float] = {}
    for name in (
        "v_tangencial",
        "v_normal_residuo",
        "a_tangencial",
        "a_centripeta_derivada",
        "a_centripeta_cinematica",
    ):
        value = _value(name)
        if value is not None:
            intrinsic[name] = value
    if intrinsic:
        vectors["intrinsic"] = intrinsic

    return vectors


# Alias para compatibilidad hacia atrás
compute_kinematics = compute_circular_kinematics


def fit_mcu(t: np.ndarray, theta: np.ndarray) -> Dict[str, Any]:
    """
    Ajuste por cuadrados mínimos para Movimiento Circular Uniforme (MCU):
    theta(t) = theta_0 + omega * t
    """
    def model_mcu(time, th0, w):
        return th0 + w * time

    popt, pcov = curve_fit(model_mcu, t, theta)
    perr = np.sqrt(np.diag(pcov))

    th0, w = popt
    sigma_th0, sigma_w = perr

    residuals = theta - model_mcu(t, *popt)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((theta - np.mean(theta)) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "model": "MCU (Lineal)",
        "theta_0": float(th0),
        "sigma_theta_0": float(sigma_th0),
        "omega": float(w),
        "sigma_omega": float(sigma_w),
        "r_squared": float(r_squared),
        "rmse_residuals": float(np.sqrt(np.mean(residuals**2))),
        "covariance_matrix": pcov.tolist(),
    }


def fit_mcuv(t: np.ndarray, theta: np.ndarray) -> Dict[str, Any]:
    """
    Ajuste por cuadrados mínimos para Movimiento Circular Uniformemente Variado (MCUV):
    theta(t) = theta_0 + omega_0 * t + 0.5 * alpha * t^2
    """
    def model_mcuv(time, th0, w0, a):
        return th0 + w0 * time + 0.5 * a * (time**2)

    popt, pcov = curve_fit(model_mcuv, t, theta)
    perr = np.sqrt(np.diag(pcov))

    th0, w0, a = popt
    sigma_th0, sigma_w0, sigma_a = perr

    residuals = theta - model_mcuv(t, *popt)
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((theta - np.mean(theta)) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return {
        "model": "MCUV (Parabólico)",
        "theta_0": float(th0),
        "sigma_theta_0": float(sigma_th0),
        "omega_0": float(w0),
        "sigma_omega_0": float(sigma_w0),
        "alpha": float(a),
        "sigma_alpha": float(sigma_a),
        "r_squared": float(r_squared),
        "rmse_residuals": float(np.sqrt(np.mean(residuals**2))),
        "covariance_matrix": pcov.tolist(),
    }
