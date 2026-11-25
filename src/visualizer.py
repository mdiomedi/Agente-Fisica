"""
Módulo de Visualización Gráfica y Renderizado de Video con Overlay Cinemático Vectorial.
Soporta tanto movimientos 1D/2D simples (pelota cayendo / caída libre) como movimiento circular.
"""

from typing import Optional, Dict, Any
import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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


def plot_free_fall_dashboard(
    df: pd.DataFrame,
    fit_result: Optional[Dict[str, Any]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Genera un panel de 4 gráficos para familiarización con cinemática 1D/2D (Pelota cayendo):
    1. Altura y(t) vs tiempo con curva de ajuste cuadrático (g +- sigma_g).
    2. Velocidad vertical vy(t): cruda vs. filtrada vs. recta del ajuste.
    3. Aceleración vertical ay(t): cruda vs. filtrada vs. valor teórico -g (demostración de ruido).
    4. Trayectoria en el plano (x, y) confirmando movimiento vertical puro (x ~ cte).
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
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
    ax1.set_title("1. Altura y(t) vs. Tiempo (Pelota Cayendo)", fontweight="bold")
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
    ax2.set_title("2. Velocidad Vertical vy(t) vs. Tiempo", fontweight="bold")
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
    ax3.set_title("3. Aceleración ay(t) y Demostración de Ruido", fontweight="bold")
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
    ax4.set_title("4. Trayectoria Espacial en el Plano (x, y)", fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.6)
    ax4.legend(loc="upper right", fontsize=9)

    plt.suptitle("Familiarización de Cinemática: Análisis de Caída Libre (1D/2D)", fontsize=16, fontweight="bold")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def render_annotated_video_cartesian(
    video_input_path: str,
    video_output_path: str,
    df_kinematics: pd.DataFrame,
    scale_px_per_m: float,
    vector_scale_v: float = 25.0,
    vector_scale_a: float = 6.0,
) -> str:
    """
    Renderiza un video MP4 anotado para caída libre / movimiento 1D-2D:
    - Trazo de la trayectoria histórica (cyan).
    - Vector velocidad v(t) (verde).
    - Vector aceleración a(t) (rojo).
    - HUD con tiempo t, posición y, vy y ay.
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

            # Telemetría HUD
            hud_1 = f"t: {row['t']:.2f} s | y: {row['y']:.3f} m | vy: {vy_filt:.2f} m/s"
            hud_2 = f"ay: {ay_filt:.2f} m/s2 | |v|: {row.get('v_mag_filt', 0.0):.2f} m/s"
            cv2.rectangle(frame, (10, 10), (width - 10, 80), (0, 0, 0), -1)
            cv2.putText(frame, hud_1, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, hud_2, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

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
) -> plt.Figure:
    """
    Genera un panel de 8 gráficos de alta resolución con las magnitudes cinemáticas de movimiento circular:
    1. Trayectoria (x, y) con círculo y centro ajustados.
    2. Radio R(t) vs tiempo (control de perspectiva).
    3. Posición angular theta(t) vs tiempo con ajuste por cuadrados mínimos.
    4. Velocidad angular omega(t) cruda vs filtrada.
    5. Aceleración centrípeta: derivada vs formula cinematica omega^2 * R.
    6. Discrepancia residual de la aceleración centrípeta.
    7. Posición horizontal x(t) vs tiempo (cruda vs filtrada).
    8. Posición vertical y(t) vs tiempo (cruda vs filtrada).
    """
    fig, axes = plt.subplots(4, 2, figsize=(15, 20))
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
    ax1.set_title("1. Trayectoria en el Plano (x, y)", fontweight="bold")
    ax1.set_aspect("equal", "datalim")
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
    ax2.set_title("2. Constancia del Radio R(t) (Chequeo de Perspectiva)", fontweight="bold")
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
    ax3.set_title("3. Posición Angular theta(t) vs. Tiempo", fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.6)
    ax3.legend(loc="upper left", fontsize=9)

    # 4. Velocidad angular omega(t)
    ax4 = axes[1, 1]
    ax4.plot(t, df["omega_raw"], "gray", alpha=0.4, linewidth=1, label="omega crudo")
    ax4.plot(t, df["omega_filt"], "b-", linewidth=2, label="omega filtrado (Savitzky-Golay)")
    ax4.set_xlabel("Tiempo t [s]")
    ax4.set_ylabel("Velocidad angular omega [rad/s]")
    ax4.set_title("4. Velocidad Angular omega(t)", fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.6)
    ax4.legend(loc="upper right", fontsize=9)

    # 5. Aceleración centrípeta: Derivada vs. Cinemática
    ax5 = axes[2, 0]
    ax5.plot(t, df["a_centripeta_derivada"], "r-", linewidth=1.8, label="a_n (Proyección derivada cartesiana)")
    ax5.plot(t, df["a_centripeta_cinematica"], "g--", linewidth=1.8, label="a_n = omega^2 * R (Cinemática)")
    ax5.set_xlabel("Tiempo t [s]")
    ax5.set_ylabel("Aceleración centrípeta a_n [m/s²]")
    ax5.set_title("5. Contraste Físico: a_n(derivada) vs. omega²·R", fontweight="bold")
    ax5.grid(True, linestyle="--", alpha=0.6)
    ax5.legend(loc="upper right", fontsize=9)

    # 6. Discrepancia residual a_n
    ax6 = axes[2, 1]
    disc = df["discrepancia_an"]
    ax6.plot(t, disc, "m-", linewidth=1.5, label="Delta a_n = a_n(deriv) - omega²·R")
    ax6.axhline(0, color="k", linestyle=":", alpha=0.8)
    ax6.set_xlabel("Tiempo t [s]")
    ax6.set_ylabel("Error residual [m/s²]")
    ax6.set_title("6. Residuos del Contraste Físico de Aceleración", fontweight="bold")
    ax6.grid(True, linestyle="--", alpha=0.6)
    ax6.legend(loc="upper right", fontsize=9)

    ax7 = axes[3, 0]
    ax7.plot(t, df["x"], "b.", markersize=3, alpha=0.5, label="x medido (crudo)")
    ax7.plot(t, df["x_filt"], "b-", linewidth=2, label="x filtrado (Savitzky-Golay)")
    ax7.set_xlabel("Tiempo t [s]")
    ax7.set_ylabel("Posición horizontal x [m]")
    ax7.set_title("7. Posición Horizontal x(t) vs. Tiempo", fontweight="bold")
    ax7.grid(True, linestyle="--", alpha=0.6)
    ax7.legend(loc="upper right", fontsize=9)

    ax8 = axes[3, 1]
    ax8.plot(t, df["y"], "b.", markersize=3, alpha=0.5, label="y medido (crudo)")
    ax8.plot(t, df["y_filt"], "b-", linewidth=2, label="y filtrado (Savitzky-Golay)")
    ax8.set_xlabel("Tiempo t [s]")
    ax8.set_ylabel("Posición vertical y [m]")
    ax8.set_title("8. Posición Vertical y(t) vs. Tiempo", fontweight="bold")
    ax8.grid(True, linestyle="--", alpha=0.6)
    ax8.legend(loc="upper right", fontsize=9)

    plt.suptitle("Línea III (Grupo 6) - Análisis Cinemático de Movimiento Circular", fontsize=16, fontweight="bold")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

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
) -> str:
    """
    Renderiza un video MP4 anotado con los vectores cinemáticos en tiempo real para movimiento circular:
    - Vector velocidad tangencial (verde).
    - Vector aceleración centrípeta (rojo).
    - Trazo de la trayectoria histórica (estela cyan).
    - Centro de giro marcado (cruz roja).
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

            # Telemetría HUD en pantalla
            hud_text_1 = f"t: {row['t']:.2f} s | theta: {row.get('theta', 0.0):.2f} rad | omega: {row.get('omega_filt', 0.0):.2f} rad/s"
            hud_text_2 = f"v_t: {row.get('v_tangencial', 0.0):.2f} m/s | a_n: {an_val:.2f} m/s2 | R: {row.get('r', 0.0):.3f} m"
            
            cv2.rectangle(frame, (10, 10), (width - 10, 80), (0, 0, 0), -1)
            cv2.putText(frame, hud_text_1, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(frame, hud_text_2, (20, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
    return ensure_h264_web_video(video_output_path)
