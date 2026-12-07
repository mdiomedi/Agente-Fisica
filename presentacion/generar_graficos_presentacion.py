"""
Genera gráficos limpios, grandes y anotados para la presentación HTML
a partir de los videos reales y sintéticos del repositorio.

Uso:
    python presentacion/generar_graficos_presentacion.py
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.tracking import VideoTracker
from src.calibration import fit_circle_kasa
from src.kinematics import compute_circular_kinematics, fit_mcu, fit_mcuv

OUT_DIR = os.path.join(os.path.dirname(__file__), "img")
os.makedirs(OUT_DIR, exist_ok=True)

# Estilo limpio y muy legible para proyector
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 1.1,
    "grid.color": "#cbd5e1",
    "grid.linestyle": "--",
    "grid.alpha": 0.65,
    "font.family": "sans-serif",
    "font.size": 11.5,
    "axes.titlesize": 13.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.labelweight": "bold",
    "legend.fontsize": 10.5,
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#cbd5e1",
})


def build_synthetic_chart():
    video_path = os.path.join(ROOT, "data", "videos", "movimiento_circular_sintetico.mp4")
    scale = 1200.0
    tracker = VideoTracker(video_path=video_path, scale_px_per_m=scale, sigma_scale=15.62)
    df_pos = tracker.process_with_hsv(color_preset="orange")
    xc, yc, r_mean, sigma_r = fit_circle_kasa(df_pos["x"].values, df_pos["y"].values)
    df_kin = compute_circular_kinematics(df_pos, xc=xc, yc=yc, savgol_window=15, savgol_polyorder=3)
    mcu = fit_mcu(df_kin["t"].values, df_kin["theta"].values)

    t = df_kin["t"].values
    omega_raw = df_kin["omega_raw"].values
    omega_filt = df_kin["omega_filt"].values
    an_deriv = df_kin["a_centripeta_derivada"].values
    an_cin = df_kin["a_centripeta_cinematica"].values
    disc_pct = float(np.mean(np.abs(an_deriv - an_cin)) / np.mean(an_cin) * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=180)
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.15, left=0.07, right=0.97)
    fig.suptitle(
        f"Video Sintético (MCU controlado: R = 0.250 m, ω = 3.50 rad/s) — Ajuste R² = {mcu['r_squared']:.4f}",
        fontsize=14.5, fontweight="bold", color="#0f172a", y=0.96,
    )

    # --- Panel 1: Omega crudo vs filtrado ---
    ax1.plot(t, omega_raw, color="#94a3b8", lw=1.2, alpha=0.85, label="Sin filtrar (cuadro a cuadro)")
    ax1.plot(t, omega_filt, color="#0284c7", lw=2.8, label="Suavizada (Savitzky-Golay)")
    ax1.axhline(3.50, color="#0f172a", ls="--", lw=1.6, label="Valor real del video (3.50 rad/s)")
    ax1.set_title("1. Velocidad angular ω(t): ¿por qué filtramos?", color="#0f172a", pad=10)
    ax1.set_xlabel("Tiempo t [s]")
    ax1.set_ylabel("Velocidad angular ω [rad/s]")
    ax1.set_ylim(3.22, 3.80)
    ax1.grid(True)
    ax1.legend(loc="upper right")

    ax1.annotate(
        "Ruido píxel a píxel\n(±0.15 rad/s)",
        xy=(1.55, 3.63),
        xytext=(0.12, 3.69),
        fontsize=9.5, fontweight="bold", color="#475569",
        bbox=dict(boxstyle="round,pad=0.32", fc="#ffffff", ec="#94a3b8", lw=1),
        arrowprops=dict(arrowstyle="->", color="#64748b", lw=1.4),
    )
    ax1.text(
        0.50, 0.06,
        f"Conclusión: ω constante ({mcu['omega']:.3f} rad/s)  ⇒  MCU (a_T ≈ 0)",
        transform=ax1.transAxes, ha="center", va="bottom",
        fontsize=10.2, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.38", fc="#d1fae5", ec="#10b981", lw=1.1),
    )

    # --- Panel 2: a_n derivada vs omega^2 * R ---
    ax2.plot(t, an_cin, color="#059669", ls="--", lw=2.6, label="Fórmula de Física I: ω² · R")
    ax2.plot(t, an_deriv, color="#e11d48", lw=2.4, label="Midiendo la curva (2da derivada)")
    ax2.fill_between(t, an_deriv, an_cin, color="#fb7185", alpha=0.14, label="Diferencia (residuo)")
    ax2.axhline(3.0625, color="#0f172a", ls=":", lw=1.3, alpha=0.75, label="Teórico exacto (3.06 m/s²)")
    ax2.set_title("2. Validación física: a_n medida vs. fórmula ω²·R", color="#0f172a", pad=10)
    ax2.set_xlabel("Tiempo t [s]")
    ax2.set_ylabel("Aceleración centrípeta a_n [m/s²]")
    ax2.set_ylim(2.82, 3.24)
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=9.6)

    ax2.annotate(
        "Efecto de borde\nal inicio/fin del filtro",
        xy=(0.06, an_deriv[2]),
        xytext=(0.75, 2.86),
        fontsize=9.5, fontweight="bold", color="#9f1239",
        bbox=dict(boxstyle="round,pad=0.32", fc="#fff1f2", ec="#fb7185", lw=1),
        arrowprops=dict(arrowstyle="->", color="#e11d48", lw=1.4),
    )
    ax2.text(
        0.50, 0.90,
        f"Ambas formas coinciden (diferencia media {disc_pct:.2f}%)",
        transform=ax2.transAxes, ha="center", va="top",
        fontsize=10.2, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.38", fc="#d1fae5", ec="#10b981", lw=1.1),
    )

    out_path = os.path.join(OUT_DIR, "grafico_sintetico_mcu.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[OK] {out_path} | omega={mcu['omega']:.4f}, R={r_mean:.4f}, disc={disc_pct:.2f}%")


def build_torno_chart():
    video_path = os.path.join(ROOT, "data", "videos", "uploads", "Torno Ceramicarda.mp4")
    # Escala usada en el dashboard previo del torno (xc≈0.129 m, R≈0.089 m -> ~6140 px/m)
    scale = 6140.0
    tracker = VideoTracker(video_path=video_path, scale_px_per_m=scale, sigma_scale=60.0)
    df_pos = tracker.process_with_hsv(color_preset="red")
    xc, yc, r_mean, sigma_r = fit_circle_kasa(df_pos["x"].values, df_pos["y"].values)
    df_kin = compute_circular_kinematics(df_pos, xc=xc, yc=yc, savgol_window=15, savgol_polyorder=3)

    # Tramo limpio de giro libre tras el impulso manual (t >= 1.65 s)
    mask_clean = (df_kin["t"] >= 1.65) & (df_kin["t"] <= 4.90)
    df_clean = df_kin.loc[mask_clean].copy()
    t_all = df_kin["t"].values
    w_abs_all = np.abs(df_kin["omega_filt"].values)

    t_c = df_clean["t"].values
    # Ajuste MCUV en el tramo limpio de frenado
    mcuv = fit_mcuv(t_c - t_c[0], df_clean["theta"].values)
    w_abs_c = np.abs(df_clean["omega_filt"].values)
    w_fit_c = np.abs(mcuv["omega_0"] + mcuv["alpha"] * (t_c - t_c[0]))
    alpha_mag = abs(mcuv["alpha"])

    an_deriv_c = df_clean["a_centripeta_derivada"].values
    an_cin_c = df_clean["a_centripeta_cinematica"].values
    disc_c_pct = float(np.mean(np.abs(an_deriv_c - an_cin_c)) / np.mean(an_cin_c) * 100.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), dpi=180)
    fig.subplots_adjust(wspace=0.25, top=0.84, bottom=0.15, left=0.07, right=0.97)
    fig.suptitle(
        f"Filmación Real — Torno Cerámico (Disco girando y frenando · R = {r_mean*100:.1f} cm)",
        fontsize=14.5, fontweight="bold", color="#0f172a", y=0.96,
    )

    # --- Panel 1: Rapidez angular |omega(t)| mostrando arranque + frenado MCUV ---
    ax1.axvspan(0.0, 1.65, color="#fef3c7", alpha=0.65, label="Impulso manual / oclusión")
    ax1.plot(t_all, w_abs_all, color="#94a3b8", lw=1.6, alpha=0.8)
    ax1.plot(t_c, w_abs_c, color="#0284c7", lw=3.0, label="Rapidez angular medida |ω(t)|")
    ax1.plot(t_c, w_fit_c, color="#d97706", ls="--", lw=2.2, label=f"Ajuste MCUV (|α| = {alpha_mag:.2f} rad/s²)")
    ax1.set_title("1. Frenado real del disco: |ω(t)| disminuye", color="#0f172a", pad=10)
    ax1.set_xlabel("Tiempo t [s]")
    ax1.set_ylabel("Rapidez angular |ω| [rad/s]")
    ax1.set_xlim(0, 5.0)
    ax1.set_ylim(0, 11.5)
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=9.5)

    ax1.annotate(
        "Mano impulsando el torno\n(tapa brevemente la marca)",
        xy=(1.2, 8.8),
        xytext=(0.12, 9.6),
        fontsize=9.2, fontweight="bold", color="#92400e",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fffbeb", ec="#f59e0b", lw=1),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.3),
    )
    ax1.text(
        0.50, 0.05,
        "Giro libre (1.65–4.9 s): |ω| baja lineal ⇒ MCUV (a_T ≠ 0)",
        transform=ax1.transAxes, ha="center", va="bottom",
        fontsize=9.3, fontweight="bold", color="#92400e",
        bbox=dict(boxstyle="round,pad=0.32", fc="#fef3c7", ec="#f59e0b", lw=1.1),
    )

    # --- Panel 2: Contraste a_n derivada vs omega^2*R en el tramo limpio ---
    ax2.plot(t_c, an_cin_c, color="#059669", ls="--", lw=2.8, label="Fórmula de Física I: ω(t)² · R")
    ax2.plot(t_c, an_deriv_c, color="#e11d48", lw=2.5, label="Midiendo la curva (2da derivada)")
    ax2.fill_between(t_c, an_deriv_c, an_cin_c, color="#fb7185", alpha=0.14)
    ax2.set_title("2. Tramo de frenado: a_n medida vs. ω(t)²·R", color="#0f172a", pad=10)
    ax2.set_xlabel("Tiempo t [s]")
    ax2.set_ylabel("Aceleración centrípeta a_n [m/s²]")
    ax2.set_xlim(1.60, 4.95)
    ax2.set_ylim(0, 5.4)
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=10)

    ax2.annotate(
        "Como ω baja al frenar,\na_n = ω²R también cae\n(de ~4.5 a ~0.8 m/s²)",
        xy=(3.2, an_cin_c[len(t_c) // 2]),
        xytext=(1.75, 1.05),
        fontsize=9.6, fontweight="bold", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", fc="#ffffff", ec="#0284c7", lw=1),
        arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.4),
    )
    ax2.text(
        0.50, 0.06,
        f"Ambas curvas se superponen (diferencia media {disc_c_pct:.1f}%)",
        transform=ax2.transAxes, ha="center", va="bottom",
        fontsize=10.1, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.35", fc="#d1fae5", ec="#10b981", lw=1.1),
    )

    out_path = os.path.join(OUT_DIR, "grafico_torno_real_mcuv.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"[OK] {out_path} | R={r_mean:.4f} m, |alpha|={alpha_mag:.3f} rad/s², R2_mcuv={mcuv['r_squared']:.5f}, disc_clean={disc_c_pct:.2f}%")


if __name__ == "__main__":
    build_synthetic_chart()
    build_torno_chart()
