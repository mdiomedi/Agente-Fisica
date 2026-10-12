"""
Módulo de Procesamiento Cinemático Vectorial, Filtrado y Propagación de Incertezas.
Cálculo en coordenadas polares e intrínsecas (versor tangente y normal centrípeto).
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit


def compute_kinematics(
    df: pd.DataFrame,
    xc: float,
    yc: float,
    savgol_window: int = 15,
    savgol_polyorder: int = 3,
) -> pd.DataFrame:
    """
    Procesa la tabla de datos de posición (t, x, y) y calcula las magnitudes cinemáticas:
    - Coordenadas polares (r, theta unwrapped)
    - Velocidades y aceleraciones cartesianas (crudas y filtradas)
    - Descomposición en versores intrínsecos (u_t, u_n)
    - Velocidad angular omega y aceleración angular alpha
    - Aceleración tangencial a_t y aceleración centrípeta a_n
    - Contraste obligatorio: a_n (de la derivada) vs omega^2 * R
    """
    df_out = df.copy()

    # Asegurar orden temporal
    df_out = df_out.sort_values(by="t").reset_index(drop=True)
    t = df_out["t"].values
    x = df_out["x"].values
    y = df_out["y"].values

    if len(t) < savgol_window:
        # Ajustar ventana si hay menos puntos que la ventana pedida
        savgol_window = max(5, (len(t) // 2) * 2 - 1)
        if savgol_window <= savgol_polyorder:
            savgol_polyorder = max(1, savgol_window - 2)

    # Coordenadas relativas al centro
    dx = x - xc
    dy = y - yc

    # Radio y ángulo polar (desenrollado continuo para evitar discontinuidades de 2pi)
    r = np.sqrt(dx**2 + dy**2)
    theta_raw = np.arctan2(dy, dx)
    theta = np.unwrap(theta_raw)

    df_out["r"] = r
    df_out["theta"] = theta

    # 1. Filtro Savitzky-Golay sobre posiciones
    x_filt = savgol_filter(x, window_length=savgol_window, polyorder=savgol_polyorder)
    y_filt = savgol_filter(y, window_length=savgol_window, polyorder=savgol_polyorder)
    theta_filt = savgol_filter(theta, window_length=savgol_window, polyorder=savgol_polyorder)

    df_out["x_filt"] = x_filt
    df_out["y_filt"] = y_filt
    df_out["theta_filt"] = theta_filt

    # 2. Derivadas numéricas CRUDAS (diferencias finitas)
    dt = np.gradient(t)
    vx_raw = np.gradient(x, t)
    vy_raw = np.gradient(y, t)
    ax_raw = np.gradient(vx_raw, t)
    ay_raw = np.gradient(vy_raw, t)
    omega_raw = np.gradient(theta, t)
    alpha_raw = np.gradient(omega_raw, t)

    df_out["vx_raw"] = vx_raw
    df_out["vy_raw"] = vy_raw
    df_out["ax_raw"] = ax_raw
    df_out["ay_raw"] = ay_raw
    df_out["v_mag_raw"] = np.sqrt(vx_raw**2 + vy_raw**2)
    df_out["omega_raw"] = omega_raw
    df_out["alpha_raw"] = alpha_raw

    # 3. Derivadas numéricas FILTRADAS (usando posiciones filtradas + filtro en derivadas)
    vx_filt = np.gradient(x_filt, t)
    vy_filt = np.gradient(y_filt, t)
    vx_filt = savgol_filter(vx_filt, window_length=savgol_window, polyorder=savgol_polyorder)
    vy_filt = savgol_filter(vy_filt, window_length=savgol_window, polyorder=savgol_polyorder)

    ax_filt = np.gradient(vx_filt, t)
    ay_filt = np.gradient(vy_filt, t)
    ax_filt = savgol_filter(ax_filt, window_length=savgol_window, polyorder=savgol_polyorder)
    ay_filt = savgol_filter(ay_filt, window_length=savgol_window, polyorder=savgol_polyorder)

    omega_filt = np.gradient(theta_filt, t)
    omega_filt = savgol_filter(omega_filt, window_length=savgol_window, polyorder=savgol_polyorder)
    alpha_filt = np.gradient(omega_filt, t)
    alpha_filt = savgol_filter(alpha_filt, window_length=savgol_window, polyorder=savgol_polyorder)

    df_out["vx_filt"] = vx_filt
    df_out["vy_filt"] = vy_filt
    df_out["ax_filt"] = ax_filt
    df_out["ay_filt"] = ay_filt
    df_out["v_mag_filt"] = np.sqrt(vx_filt**2 + vy_filt**2)
    df_out["omega_filt"] = omega_filt
    df_out["alpha_filt"] = alpha_filt

    # 4. Versores Intrínsecos
    # u_t = (-sin(theta), cos(theta)) en sentido antihorario estándar
    # u_n = (-cos(theta), -sin(theta)) apuntando hacia el centro de rotación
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

    # 5. Proyecciones en componentes intrínsecas
    # Velocidad: v = v_t * u_t + v_n * u_n
    vt = vx_filt * ut_x + vy_filt * ut_y
    vn = vx_filt * un_x + vy_filt * un_y  # Debería ser ~ 0 para movimiento circular

    # Aceleración: a = a_t * u_t + a_n * u_n
    at = ax_filt * ut_x + ay_filt * ut_y
    an_deriv = ax_filt * un_x + ay_filt * un_y

    # 6. Aceleración centrípeta teórica cinemática: a_n = omega^2 * R = vt^2 / R
    an_cin = (omega_filt**2) * r

    df_out["v_tangencial"] = vt
    df_out["v_normal_residuo"] = vn
    df_out["a_tangencial"] = at
    df_out["a_centripeta_derivada"] = an_deriv
    df_out["a_centripeta_cinematica"] = an_cin
    df_out["discrepancia_an"] = an_deriv - an_cin

    return df_out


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
