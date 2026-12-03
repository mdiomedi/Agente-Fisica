"""
Módulo de Visualización Gráfica y Renderizado de Video con Overlay Cinemático Vectorial.
Soporta tanto movimientos 1D/2D simples (pelota cayendo / caída libre) como movimiento circular.
"""

from typing import Optional, Dict, Any, Tuple
from math import sqrt
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.report_contract import (
    CIRCULAR_DASHBOARD_BASE_PANELS,
    CIRCULAR_DASHBOARD_FORCE_PANELS,
    FREE_FALL_DASHBOARD_BASE_PANELS,
    FREE_FALL_DASHBOARD_FORCE_PANELS,
)


def ensure_h264_web_video(video_path: str) -> str:
    """
    Convierte el video generado por OpenCV al códec H.264 (yuv420p)
    utilizando imageio-ffmpeg para reproducción nativa en navegadores web (Chrome, Firefox, Streamlit).
    """
    if not os.path.exists(video_path) or os.path.getsize(video_path) == 0:
        return video_path

    try:
        import subprocess
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        temp_h264_path = video_path.replace(".mp4", "_h264_temp.mp4")

        cmd = [
            ffmpeg_exe,
            "-y",
            "-i", video_path,
            "-vcodec", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-loglevel", "error",
            temp_h264_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and os.path.exists(temp_h264_path) and os.path.getsize(temp_h264_path) > 0:
            os.replace(temp_h264_path, video_path)
    except Exception as exc:
        print(f"[ADVERTENCIA] No se pudo re-codificar a H.264 ({exc}).")

    return video_path


# Colores por tipo de fuerza para el esquema de cuerpo libre.
_FORCE_COLORS = {
    "resultante": "#8e44ad",
    "peso": "#000000",
    "normal": "#2471a3",
    "friccion": "#e67e22",
    "tension": "#1e8449",
    "restriccion": "#c0392b",
    "arrastre": "#17a589",
}


def _force_columns(df_forces: pd.DataFrame) -> Tuple[str, str, str, str, str]:
    """Devuelve (unidad, columnas F_n, F_t, F_restr_n, F_restr_t)."""
    if "f_n_N" in df_forces.columns:
        return (
            "N",
            "f_n_N",
            "f_t_N",
            "f_restriccion_n_N",
            "f_restriccion_t_N",
        )
    return (
        "N/kg",
        "f_especifica_n_N_por_kg",
        "f_especifica_t_N_por_kg",
        "f_restriccion_n_N_por_kg",
        "f_restriccion_t_N_por_kg",
    )


def _summary_lines(
    force_summary: Optional[Dict[str, Dict[str, Any]]],
) -> str:
    """Texto compacto con valor ± incerteza de las fuerzas calculadas."""
    if not force_summary:
        return ""
    labels = (
        ("f_neta", "F resultante"),
        ("f_restriccion", "F restricción req."),
        ("f_peso", "Peso"),
        ("f_tension", "Tensión req."),
        ("f_normal_contacto", "Normal (contacto)"),
        ("f_friccion_requerida", "Fricción req."),
        ("f_friccion_max", "Fricción máx. μN"),
        ("margen_friccion", "Margen μN - Fric."),
        ("f_arrastre", "Arrastre inferido"),
    )
    lines = []
    for key, label in labels:
        metric = force_summary.get(key)
        if not metric:
            continue
        lines.append(
            f"{label}: {metric['value']:.3g} ± {metric['uncertainty']:.3g} "
            f"{metric['unit']}"
        )
    return "\n".join(lines)


def _draw_force_arrows(
    ax: Axes,
    diagram: Dict[str, Any],
) -> None:
    """Dibuja en ``ax`` las flechas del esquema de cuerpo libre."""
    arrows = diagram.get("arrows", [])
    point = diagram.get("point") or (0.0, 0.0)
    px, py = float(point[0]), float(point[1])

    ax.plot(px, py, "ko", markersize=7, zorder=5)

    for arrow in arrows:
        fx = float(arrow.get("fx", 0.0))
        fy = float(arrow.get("fy", 0.0))
        color = _FORCE_COLORS.get(arrow.get("kind", ""), "#555555")
        ax.annotate(
            "",
            xy=(px + fx, py + fy),
            xytext=(px, py),
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 2.2,
                "color": color,
                "mutation_scale": 16,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        magnitude = sqrt(fx ** 2 + fy ** 2)
        unit = arrow.get("unit", "")
        ax.text(
            px + fx * 1.10,
            py + fy * 1.10,
            f"{arrow.get('label', '')}\n{magnitude:.3g} {unit}",
            color=color,
            fontsize=8,
            ha="center",
            va="center",
        )

    xs = [px] + [px + float(a.get("fx", 0.0)) for a in arrows]
    ys = [py] + [py + float(a.get("fy", 0.0)) for a in arrows]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    margin = 0.45 * span
    ax.set_xlim(min(xs) - margin, max(xs) + margin)
    ax.set_ylim(min(ys) - margin, max(ys) + margin)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.set_xlabel("Fx [fuerza por unidad de masa o N]")
    ax.set_ylabel("Fy [fuerza por unidad de masa o N]")


def plot_force_diagram(
    diagram: Dict[str, Any],
    save_path: Optional[str] = None,
    title: Optional[str] = None,
) -> Figure:
    """Genera el diagrama de cuerpo libre en PNG a partir de los vectores."""
    fig, ax = plt.subplots(figsize=(7, 7))
    _draw_force_arrows(ax, diagram)

    if title is None:
        motion = diagram.get("motion_type", "movimiento")
        model = diagram.get("contact_model", "generico")
        title = f"Diagrama de cuerpo libre - {motion} ({model})"
    ax.set_title(title, fontweight="bold", fontsize=12)

    note = (
        "Fuerzas inferidas del modelo de contacto; "
        "la resultante proviene de la aceleración medida."
    )
    fig.text(0.5, 0.01, note, ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))

    if save_path:
        directory = os.path.dirname(save_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return fig


def plot_free_fall_dashboard(
    df: pd.DataFrame,
    fit_result: Optional[Dict[str, Any]] = None,
    save_path: Optional[str] = None,
    df_forces: Optional[pd.DataFrame] = None,
    force_summary: Optional[Dict[str, Dict[str, Any]]] = None,
    force_diagram: Optional[Dict[str, Any]] = None,
) -> Figure:
    """
    Genera el panel de gráficos de cinemática 1D/2D (Pelota cayendo):
    1. Altura y(t) vs tiempo con curva de ajuste cuadrático (g +- sigma_g).
    2. Velocidad vertical vy(t): cruda vs. filtrada vs. recta del ajuste.
    3. Aceleración vertical ay(t): cruda vs. filtrada vs. valor teórico -g.
    4. Trayectoria en el plano (x, y) confirmando movimiento vertical puro.
    Si se pasan datos de fuerzas se agregan dos paneles: fuerza vertical y
    diagrama de cuerpo libre con el resumen de fuerzas.
    """
    has_forces = df_forces is not None and any(
        col in df_forces.columns
        for col in ("f_neta_y_N", "f_neta_y_N_por_kg")
    )
    n_cols = 3 if has_forces else 2
    fig, axes = plt.subplots(2, n_cols, figsize=(18 if has_forces else 14, 11))
    plt.subplots_adjust(hspace=0.3, wspace=0.25)

    t = df["t"].values
    y = df["y"].values
    y_filt = df["y_filt"].values

    # 1. Posición y(t) vs t
    ax1 = axes[0, 0]
    ax1.plot(t, y, "b.", markersize=4, alpha=0.6, label="y medido (crudo)")
    ax1.plot(t, y_filt, "b-", linewidth=2, label="y filtrado (Savitzky-Golay)")

    if fit_result:
        y0 = fit_result["y_0"]
        v0 = fit_result["v_0"]
        g = fit_result["g"]
        sig_g = fit_result["sigma_g"]
        y_fit_vals = y0 + v0 * t - 0.5 * g * (t**2)
        ax1.plot(
            t,
            y_fit_vals,
            "r--",
            linewidth=2,
            label=f"Ajuste MRUV: g = ({g:.2f} +- {sig_g:.2f}) m/s² (R²={fit_result['r_squared']:.4f})",
        )

    ax1.set_xlabel("Tiempo t [s]")
    ax1.set_ylabel("Posición vertical y [m]")
    ax1.set_title(FREE_FALL_DASHBOARD_BASE_PANELS[0], fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=9)

    # 2. Velocidad vy(t) vs t
    ax2 = axes[0, 1]
    ax2.plot(t, df["vy_raw"], "gray", alpha=0.45, linewidth=1, label="vy cruda (diferencias finitas)")
    ax2.plot(t, df["vy_filt"], "g-", linewidth=2, label="vy filtrada")

    if fit_result:
        v0 = fit_result["v_0"]
        g = fit_result["g"]
        ax2.plot(t, v0 - g * t, "r--", linewidth=1.8, label=f"Recta v(t) = v₀ - g·t")

    ax2.set_xlabel("Tiempo t [s]")
    ax2.set_ylabel("Velocidad vertical vy [m/s]")
    ax2.set_title(FREE_FALL_DASHBOARD_BASE_PANELS[1], fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="lower left", fontsize=9)

    # 3. Aceleración ay(t) vs t (Efecto del ruido de derivación)
    ax3 = axes[1, 0]
    ax3.plot(t, df["ay_raw"], "gray", alpha=0.35, linewidth=1, label="ay cruda (ruido de cuantización)")
    ax3.plot(t, df["ay_filt"], "m-", linewidth=2, label="ay filtrada")
    ax3.axhline(-9.80665, color="k", linestyle=":", linewidth=2, label="g estándar (-9.81 m/s²)")

    if fit_result:
        g = fit_result["g"]
        ax3.axhline(-g, color="r", linestyle="--", linewidth=1.5, label=f"-g ajustado ({-g:.2f} m/s²)")

    ax3.set_xlabel("Tiempo t [s]")
    ax3.set_ylabel("Aceleración vertical ay [m/s²]")
    ax3.set_title(FREE_FALL_DASHBOARD_BASE_PANELS[2], fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.6)
    ax3.legend(loc="lower right", fontsize=9)

    # 4. Trayectoria espacial (x, y)
    ax4 = axes[1, 1]
    ax4.plot(df["x"], df["y"], "bo", markersize=3, alpha=0.5, label="Posiciones medidas")
    ax4.plot(df["x_filt"], df["y_filt"], "b-", linewidth=1.8, label="Trayectoria filtrada")
    x_mean = float(np.mean(df["x"]))
    ax4.axvline(x_mean, color="gray", linestyle=":", label=f"x medio = {x_mean:.3f} m")

    ax4.set_xlabel("Posición horizontal x [m]")
    ax4.set_ylabel("Posición vertical y [m]")
    ax4.set_title(FREE_FALL_DASHBOARD_BASE_PANELS[3], fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.6)
    ax4.legend(loc="upper right", fontsize=9)

    if has_forces:
        t_f = (
            df_forces["t"].values
            if "t" in df_forces.columns
            else t[: len(df_forces)]
        )
        unit = "N" if "f_neta_y_N" in df_forces.columns else "N/kg"
        neta_col = "f_neta_y_N" if unit == "N" else "f_neta_y_N_por_kg"
        peso_col = "f_peso_y_N" if unit == "N" else "f_peso_y_N_por_kg"
        arrastre_col = (
            "f_arrastre_y_N" if unit == "N" else "f_arrastre_y_N_por_kg"
        )

        ax5 = axes[0, 2]
        ax5.plot(
            t_f,
            df_forces[neta_col],
            "m-",
            linewidth=1.8,
            label="Resultante medida",
        )
        ax5.axhline(
            float(df_forces[peso_col].iloc[0]),
            color="k",
            linestyle="--",
            linewidth=1.5,
            label="Peso (g de referencia)",
        )
        if arrastre_col in df_forces.columns:
            ax5.plot(
                t_f,
                df_forces[arrastre_col],
                "c--",
                linewidth=1.5,
                label="Arrastre inferido",
            )
        ax5.axhline(0, color="gray", linestyle=":", alpha=0.7)
        ax5.set_xlabel("Tiempo t [s]")
        ax5.set_ylabel(f"Fuerza vertical [{unit}]")
        ax5.set_title(FREE_FALL_DASHBOARD_FORCE_PANELS[0], fontweight="bold")
        ax5.grid(True, linestyle="--", alpha=0.6)
        ax5.legend(loc="lower right", fontsize=8)

        ax6 = axes[1, 2]
        if force_diagram:
            _draw_force_arrows(ax6, force_diagram)
        ax6.set_title(
            FREE_FALL_DASHBOARD_FORCE_PANELS[1], fontweight="bold"
        )
        summary = _summary_lines(force_summary)
        if summary:
            ax6.text(
                0.5,
                -0.22,
                summary,
                transform=ax6.transAxes,
                ha="center",
                va="top",
                fontsize=8,
                bbox={
                    "boxstyle": "round",
                    "facecolor": "white",
                    "edgecolor": "#888888",
                    "alpha": 0.9,
                },
            )

    plt.suptitle("Familiarización de Cinemática: Análisis de Caída Libre (1D/2D)", fontsize=16, fontweight="bold")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return fig


def render_annotated_video_cartesian(
    video_input_path: str,
    video_output_path: str,
    df_kinematics: pd.DataFrame,
    scale_px_per_m: float,
    vector_scale_v: float = 25.0,
    vector_scale_a: float = 6.0,
    df_forces: Optional[pd.DataFrame] = None,
    vector_scale_f: float = 3.0,
) -> str:
    """
    Renderiza un video MP4 anotado para caída libre / movimiento 1D-2D:
    - Trazo de la trayectoria histórica (cyan).
    - Vector velocidad v(t) (verde).
    - Vector aceleración a(t) (rojo).
    - Si se pasan fuerzas: peso (gris) y arrastre inferido (turquesa).
    - HUD con tiempo t, posición y, vy, ay y fuerzas.
    """
    cap = cv2.VideoCapture(video_input_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(video_output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_output_path, fourcc, fps, (width, height))

    records_by_frame = {int(row["frame"]): row for _, row in df_kinematics.iterrows()}
    forces_by_frame = (
        {int(row["frame"]): row for _, row in df_forces.iterrows()}
        if df_forces is not None and "frame" in df_forces.columns
        else {}
    )
    trail = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in records_by_frame:
            row = records_by_frame[frame_idx]
            px = int(round(row["x_px"]))
            py = int(round(row["y_px"]))

            trail.append((px, py))
            if len(trail) > 40:
                trail.pop(0)

            for i in range(1, len(trail)):
                cv2.line(frame, trail[i - 1], trail[i], (255, 255, 0), 2)

            cv2.circle(frame, (px, py), 7, (0, 165, 255), -1)

            # Vector velocidad (verde)
            vx_filt = row.get("vx_filt", 0.0)
            vy_filt = row.get("vy_filt", 0.0)
            vx_px = vx_filt * scale_px_per_m * (vector_scale_v / 100.0)
            vy_px = -vy_filt * scale_px_per_m * (vector_scale_v / 100.0)
            tip_v = (int(round(px + vx_px)), int(round(py + vy_px)))
            cv2.arrowedLine(frame, (px, py), tip_v, (0, 255, 0), 3, tipLength=0.25)

            # Vector aceleración (rojo)
            ax_filt = row.get("ax_filt", 0.0)
            ay_filt = row.get("ay_filt", 0.0)
            ax_px = ax_filt * scale_px_per_m * (vector_scale_a / 100.0)
            ay_px = -ay_filt * scale_px_per_m * (vector_scale_a / 100.0)
            tip_a = (int(round(px + ax_px)), int(round(py + ay_px)))
            cv2.arrowedLine(frame, (px, py), tip_a, (0, 0, 255), 3, tipLength=0.25)

            # Vectores de fuerza: peso y arrastre inferido
            hud_3 = ""
            if frame_idx in forces_by_frame and vector_scale_f > 0:
                frow = forces_by_frame[frame_idx]
                unit = "N" if "f_peso_y_N" in df_forces.columns else "N/kg"
                peso_col = "f_peso_y_N" if unit == "N" else "f_peso_y_N_por_kg"
                arrastre_col = (
                    "f_arrastre_y_N" if unit == "N" else "f_arrastre_y_N_por_kg"
                )
                k = scale_px_per_m * (vector_scale_f / 100.0)

                peso_y = float(frow.get(peso_col, 0.0))
                tip_w = (px, int(round(py - peso_y * k)))
                cv2.arrowedLine(frame, (px, py), tip_w, (210, 210, 210), 2, tipLength=0.22)

                arrastre_y = float(frow.get(arrastre_col, 0.0)) if arrastre_col in df_forces.columns else 0.0
                tip_d = (px, int(round(py - arrastre_y * k)))
                cv2.arrowedLine(frame, (px, py), tip_d, (64, 224, 208), 2, tipLength=0.22)

                hud_3 = f"Peso: {abs(peso_y):.2f} {unit}"
                if arrastre_col in df_forces.columns:
                    hud_3 += f" | Arrastre: {arrastre_y:.3f} {unit}"

            # Telemetría HUD
            hud_1 = f"t: {row['t']:.2f} s | y: {row['y']:.3f} m | vy: {vy_filt:.2f} m/s"
            hud_2 = f"ay: {ay_filt:.2f} m/s2 | |v|: {row.get('v_mag_filt', 0.0):.2f} m/s"
            hud_height = 110 if hud_3 else 80
            cv2.rectangle(frame, (10, 10), (width - 10, hud_height), (0, 0, 0), -1)
            cv2.putText(frame, hud_1, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, hud_2, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            if hud_3:
                cv2.putText(frame, hud_3, (20, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 255, 230), 2)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    return ensure_h264_web_video(video_output_path)


def plot_kinematics_dashboard(
    df: pd.DataFrame,
    xc: float,
    yc: float,
    fit_result: Optional[Dict[str, Any]] = None,
    save_path: Optional[str] = None,
    df_forces: Optional[pd.DataFrame] = None,
    force_summary: Optional[Dict[str, Dict[str, Any]]] = None,
    force_diagram: Optional[Dict[str, Any]] = None,
) -> Figure:
    """
    Genera el panel de gráficos de movimiento circular:
    1. Trayectoria (x, y) con círculo y centro ajustados.
    2. Radio R(t) vs tiempo (control de perspectiva).
    3. Posición angular theta(t) vs tiempo con ajuste por cuadrados mínimos.
    4. Velocidad angular omega(t) cruda vs filtrada.
    5. Aceleración centrípeta: derivada vs formula cinematica omega^2 * R.
    6. Discrepancia residual de la aceleración centrípeta.
    7. Posición horizontal x(t) vs tiempo (cruda vs filtrada).
    8. Posición vertical y(t) vs tiempo (cruda vs filtrada).
    Si se pasan datos de fuerzas se agregan dos paneles: componentes F_n/F_t
    y diagrama de cuerpo libre con el resumen de fuerzas.
    """
    has_forces = df_forces is not None and "f_especifica_n_N_por_kg" in df_forces.columns
    n_rows = 5 if has_forces else 4
    fig, axes = plt.subplots(n_rows, 2, figsize=(15, 23 if has_forces else 20))
    plt.subplots_adjust(hspace=0.32, wspace=0.25)

    t = df["t"].values

    # 1. Trayectoria espacial (x, y)
    ax1 = axes[0, 0]
    ax1.plot(df["x"], df["y"], "b.", markersize=3, alpha=0.5, label="Posición medida")
    ax1.plot(df["x_filt"], df["y_filt"], "b-", linewidth=2, label="Trayectoria filtrada")
    ax1.plot(xc, yc, "ro", markersize=8, label=f"Centro ({xc:.3f}, {yc:.3f}) m")

    # Dibujar círculo teórico
    r_mean = float(np.mean(df["r"]))
    angles = np.linspace(0, 2 * np.pi, 200)
    circle_x = xc + r_mean * np.cos(angles)
    circle_y = yc + r_mean * np.sin(angles)
    ax1.plot(circle_x, circle_y, "r--", linewidth=1.5, label=f"Círculo ajustado (R={r_mean:.3f} m)")

    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[0], fontweight="bold")
    ax1.set_aspect("equal", adjustable="box")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=9)

    # 2. Radio instantáneo R(t) (Chequeo de perspectiva)
    ax2 = axes[0, 1]
    ax2.plot(t, df["r"], "b-", linewidth=1.5, label="R(t) medido")
    ax2.axhline(r_mean, color="r", linestyle="--", label=f"R medio = {r_mean:.4f} m")
    ax2.fill_between(
        t,
        r_mean - np.std(df["r"]),
        r_mean + np.std(df["r"]),
        color="red",
        alpha=0.15,
        label=f"+-1 sigma ({np.std(df['r']):.4f} m)",
    )
    ax2.set_xlabel("Tiempo t [s]")
    ax2.set_ylabel("Radio R [m]")
    ax2.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[1], fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=9)

    # 3. Ángulo polar theta(t) y ajuste
    ax3 = axes[1, 0]
    ax3.plot(t, df["theta"], "k.", markersize=2, alpha=0.4, label="theta(t) desenrollado")
    ax3.plot(t, df["theta_filt"], "b-", linewidth=1.8, label="theta(t) filtrado")

    if fit_result:
        if fit_result.get("model") == "MCU (Lineal)":
            th0 = fit_result["theta_0"]
            w = fit_result["omega"]
            ax3.plot(
                t,
                th0 + w * t,
                "r--",
                linewidth=2,
                label=f"Ajuste MCU: w = {w:.3f} +- {fit_result['sigma_omega']:.3f} rad/s",
            )
        elif fit_result.get("model") == "MCUV (Parabólico)":
            th0 = fit_result["theta_0"]
            w0 = fit_result["omega_0"]
            a = fit_result["alpha"]
            ax3.plot(
                t,
                th0 + w0 * t + 0.5 * a * (t**2),
                "r--",
                linewidth=2,
                label=f"Ajuste MCUV: a = {a:.3f} rad/s²",
            )

    ax3.set_xlabel("Tiempo t [s]")
    ax3.set_ylabel("Ángulo theta [rad]")
    ax3.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[2], fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.6)
    ax3.legend(loc="upper left", fontsize=9)

    # 4. Velocidad angular omega(t)
    ax4 = axes[1, 1]
    ax4.plot(t, df["omega_raw"], "gray", alpha=0.4, linewidth=1, label="omega crudo")
    ax4.plot(t, df["omega_filt"], "b-", linewidth=2, label="omega filtrado (Savitzky-Golay)")
    ax4.set_xlabel("Tiempo t [s]")
    ax4.set_ylabel("Velocidad angular omega [rad/s]")
    ax4.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[3], fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.6)
    ax4.legend(loc="upper right", fontsize=9)

    # 5. Aceleración centrípeta: Derivada vs. Cinemática
    ax5 = axes[2, 0]
    ax5.plot(t, df["a_centripeta_derivada"], "r-", linewidth=1.8, label="a_n (Proyección derivada cartesiana)")
    ax5.plot(t, df["a_centripeta_cinematica"], "g--", linewidth=1.8, label="a_n = omega^2 * R (Cinemática)")
    ax5.set_xlabel("Tiempo t [s]")
    ax5.set_ylabel("Aceleración centrípeta a_n [m/s²]")
    ax5.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[4], fontweight="bold")
    ax5.grid(True, linestyle="--", alpha=0.6)
    ax5.legend(loc="upper right", fontsize=9)

    # 6. Discrepancia residual a_n
    ax6 = axes[2, 1]
    disc = df["discrepancia_an"]
    ax6.plot(t, disc, "m-", linewidth=1.5, label="Delta a_n = a_n(deriv) - omega²·R")
    ax6.axhline(0, color="k", linestyle=":", alpha=0.8)
    ax6.set_xlabel("Tiempo t [s]")
    ax6.set_ylabel("Error residual [m/s²]")
    ax6.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[5], fontweight="bold")
    ax6.grid(True, linestyle="--", alpha=0.6)
    ax6.legend(loc="upper right", fontsize=9)

    ax7 = axes[3, 0]
    ax7.plot(t, df["x"], "b.", markersize=3, alpha=0.5, label="x medido (crudo)")
    ax7.plot(t, df["x_filt"], "b-", linewidth=2, label="x filtrado (Savitzky-Golay)")
    ax7.set_xlabel("Tiempo t [s]")
    ax7.set_ylabel("Posición horizontal x [m]")
    ax7.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[6], fontweight="bold")
    ax7.grid(True, linestyle="--", alpha=0.6)
    ax7.legend(loc="upper right", fontsize=9)

    ax8 = axes[3, 1]
    ax8.plot(t, df["y"], "b.", markersize=3, alpha=0.5, label="y medido (crudo)")
    ax8.plot(t, df["y_filt"], "b-", linewidth=2, label="y filtrado (Savitzky-Golay)")
    ax8.set_xlabel("Tiempo t [s]")
    ax8.set_ylabel("Posición vertical y [m]")
    ax8.set_title(CIRCULAR_DASHBOARD_BASE_PANELS[7], fontweight="bold")
    ax8.grid(True, linestyle="--", alpha=0.6)
    ax8.legend(loc="upper right", fontsize=9)

    if has_forces:
        unit, fn_col, ft_col, _, _ = _force_columns(df_forces)
        t_f = (
            df_forces["t"].values
            if "t" in df_forces.columns
            else t[: len(df_forces)]
        )

        ax9 = axes[4, 0]
        ax9.plot(t_f, df_forces[fn_col], "b-", linewidth=1.8, label="F normal (centrípeta)")
        ax9.plot(t_f, df_forces[ft_col], "g-", linewidth=1.8, label="F tangencial")
        ax9.axhline(0, color="k", linestyle=":", alpha=0.7)
        ax9.set_xlabel("Tiempo t [s]")
        ax9.set_ylabel(f"Fuerza [{unit}]")
        ax9.set_title(
            CIRCULAR_DASHBOARD_FORCE_PANELS[0],
            fontweight="bold",
        )
        ax9.grid(True, linestyle="--", alpha=0.6)
        ax9.legend(loc="upper right", fontsize=8)

        ax10 = axes[4, 1]
        if force_diagram:
            _draw_force_arrows(ax10, force_diagram)
        ax10.set_title(CIRCULAR_DASHBOARD_FORCE_PANELS[1], fontweight="bold")
        summary = _summary_lines(force_summary)
        if summary:
            ax10.text(
                0.5,
                -0.22,
                summary,
                transform=ax10.transAxes,
                ha="center",
                va="top",
                fontsize=7.5,
                bbox={
                    "boxstyle": "round",
                    "facecolor": "white",
                    "edgecolor": "#888888",
                    "alpha": 0.9,
                },
            )

    plt.suptitle("Línea III (Grupo 6) - Análisis Cinemático y Dinámico de Movimiento Circular", fontsize=16, fontweight="bold")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

    return fig


def render_annotated_video(
    video_input_path: str,
    video_output_path: str,
    df_kinematics: pd.DataFrame,
    scale_px_per_m: float,
    xc_px: float,
    yc_px: float,
    vector_scale_v: float = 30.0,
    vector_scale_a: float = 8.0,
    df_forces: Optional[pd.DataFrame] = None,
    vector_scale_f: float = 3.0,
    force_label: Optional[str] = None,
    force_weight: Optional[float] = None,
) -> str:
    """
    Renderiza un video MP4 anotado con vectores cinemáticos y, si se pasan
    datos de fuerzas, el esquema dinámico por cuadro:
    - Vector velocidad tangencial (verde).
    - Vector aceleración centrípeta (rojo).
    - Resultante (violeta), restricción/fuerza individual inferida (naranja)
      y peso (negro).
    - Trazo de la trayectoria histórica (estela cyan) y centro de giro.
    - Panel de telemetría en la parte superior.
    """
    cap = cv2.VideoCapture(video_input_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    os.makedirs(os.path.dirname(video_output_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_output_path, fourcc, fps, (width, height))

    records_by_frame = {int(row["frame"]): row for _, row in df_kinematics.iterrows()}
    forces_by_frame = (
        {int(row["frame"]): row for _, row in df_forces.iterrows()}
        if df_forces is not None and "frame" in df_forces.columns
        else {}
    )
    trail = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Centro de rotación
        cx_int, cy_int = int(round(xc_px)), int(round(yc_px))
        cv2.drawMarker(frame, (cx_int, cy_int), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)

        if frame_idx in records_by_frame:
            row = records_by_frame[frame_idx]
            px = int(round(row["x_px"]))
            py = int(round(row["y_px"]))

            trail.append((px, py))
            if len(trail) > 60:
                trail.pop(0)

            for i in range(1, len(trail)):
                cv2.line(frame, trail[i - 1], trail[i], (255, 255, 0), 2)

            cv2.circle(frame, (px, py), 6, (0, 165, 255), -1)

            # Vector velocidad tangencial (verde)
            vx_filt = row.get("vx_filt", 0.0)
            vy_filt = row.get("vy_filt", 0.0)
            vx_px = vx_filt * scale_px_per_m * (vector_scale_v / 100.0)
            vy_px = -vy_filt * scale_px_per_m * (vector_scale_v / 100.0)
            tip_v = (int(round(px + vx_px)), int(round(py + vy_px)))
            cv2.arrowedLine(frame, (px, py), tip_v, (0, 255, 0), 3, tipLength=0.2)

            # Vector aceleración centrípeta (rojo)
            an_val = row.get("a_centripeta_cinematica", 0.0)
            un_x = row.get("un_x", 0.0)
            un_y = row.get("un_y", 0.0)
            ax_px = an_val * un_x * scale_px_per_m * (vector_scale_a / 100.0)
            ay_px = -an_val * un_y * scale_px_per_m * (vector_scale_a / 100.0)
            tip_a = (int(round(px + ax_px)), int(round(py + ay_px)))
            cv2.arrowedLine(frame, (px, py), tip_a, (0, 0, 255), 3, tipLength=0.2)

            # Vectores de fuerza (resultante, inferida y peso)
            hud_text_3 = ""
            if frame_idx in forces_by_frame and vector_scale_f > 0:
                frow = forces_by_frame[frame_idx]
                unit = "N" if "f_neta_x_N" in df_forces.columns else "N/kg"
                fx_col = "f_neta_x_N" if unit == "N" else "f_especifica_x_N_por_kg"
                fy_col = "f_neta_y_N" if unit == "N" else "f_especifica_y_N_por_kg"
                rn_col = "f_restriccion_n_N" if unit == "N" else "f_restriccion_n_N_por_kg"
                rt_col = "f_restriccion_t_N" if unit == "N" else "f_restriccion_t_N_por_kg"

                fx = float(frow.get(fx_col, 0.0))
                fy = float(frow.get(fy_col, 0.0))
                k = scale_px_per_m * (vector_scale_f / 100.0)

                tip_f = (int(round(px + fx * k)), int(round(py - fy * k)))
                cv2.arrowedLine(frame, (px, py), tip_f, (142, 68, 173), 2, tipLength=0.22)

                rn = float(frow.get(rn_col, 0.0))
                rt = float(frow.get(rt_col, 0.0))
                un_x = float(frow.get("un_x", 0.0))
                un_y = float(frow.get("un_y", 0.0))
                ut_x = float(frow.get("ut_x", 0.0))
                ut_y = float(frow.get("ut_y", 0.0))
                rx = rn * un_x + rt * ut_x
                ry = rn * un_y + rt * ut_y
                tip_r = (int(round(px + rx * k)), int(round(py - ry * k)))
                cv2.arrowedLine(frame, (px, py), tip_r, (30, 144, 255), 2, tipLength=0.22)

                if force_weight and force_weight > 0:
                    tip_w = (px, int(round(py + force_weight * k)))
                    cv2.arrowedLine(frame, (px, py), tip_w, (210, 210, 210), 2, tipLength=0.22)

                magnitude = sqrt(fx ** 2 + fy ** 2)
                hud_text_3 = f"F_res: {magnitude:.2f} {unit}"
                if force_label:
                    hud_text_3 += f" | modelo: {force_label}"

            # Telemetría HUD en pantalla
            hud_text_1 = f"t: {row['t']:.2f} s | theta: {row.get('theta', 0.0):.2f} rad | omega: {row.get('omega_filt', 0.0):.2f} rad/s"
            hud_text_2 = f"v_t: {row.get('v_tangencial', 0.0):.2f} m/s | a_n: {an_val:.2f} m/s2 | R: {row.get('r', 0.0):.3f} m"

            hud_height = 110 if hud_text_3 else 80
            cv2.rectangle(frame, (10, 10), (width - 10, hud_height), (0, 0, 0), -1)
            cv2.putText(frame, hud_text_1, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, hud_text_2, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            if hud_text_3:
                cv2.putText(frame, hud_text_3, (20, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 255), 2)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    return ensure_h264_web_video(video_output_path)
