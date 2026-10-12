"""
Script generador de video sintético de movimiento circular y archivo de referencia (ground truth).
Permite verificar y validar matemáticamente todo el pipeline antes de recibir las filmaciones de Línea II.
"""

import os
import cv2
import numpy as np
import pandas as pd


def generate_synthetic_circular_video(
    output_video_path: str = "data/videos/movimiento_circular_sintetico.mp4",
    output_csv_path: str = "data/tracker/sintetico_ground_truth.csv",
    duration_sec: float = 6.0,
    fps: float = 30.0,
    width: int = 1280,
    height: int = 720,
    radius_meters: float = 0.25,
    omega_rad_s: float = 3.5,
    alpha_rad_s2: float = 0.0,
    scale_px_per_m: float = 1200.0,
    noise_std_px: float = 0.8,
) -> None:
    """
    Genera un video sintético con un objeto de alto contraste girando en MCU/MCUV
    y exporta el archivo de datos teóricos con ruido simulado.
    """
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

    total_frames = int(duration_sec * fps)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    xc_px = width / 2.0
    yc_px = height / 2.0
    radius_px = radius_meters * scale_px_per_m

    records = []

    for frame_idx in range(total_frames):
        t = frame_idx / fps
        theta_true = omega_rad_s * t + 0.5 * alpha_rad_s2 * (t**2)

        # Posición verdadera en píxeles (sentido antihorario, eje Y de OpenCV invertido)
        px_true = xc_px + radius_px * np.cos(theta_true)
        py_true = yc_px - radius_px * np.sin(theta_true)

        # Ruido de medición
        px_noisy = px_true + np.random.normal(0, noise_std_px)
        py_noisy = py_true + np.random.normal(0, noise_std_px)

        # Crear cuadro con fondo gris claro
        frame = np.full((height, width, 3), 240, dtype=np.uint8)

        # Dibujar escala de referencia (ej. barra de 20 cm = 0.20 m * 1200 px/m = 240 px)
        bar_len_px = int(0.20 * scale_px_per_m)
        bar_x1 = 50
        bar_x2 = bar_x1 + bar_len_px
        bar_y = height - 50
        cv2.line(frame, (bar_x1, bar_y), (bar_x2, bar_y), (0, 0, 0), 4)
        cv2.putText(
            frame,
            "Patron de Calibracion: 0.20 m",
            (bar_x1, bar_y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
        )

        # Dibujar centro de giro
        cv2.circle(frame, (int(round(xc_px)), int(round(yc_px))), 4, (80, 80, 80), -1)

        # Dibujar disco de fondo sutil
        cv2.circle(
            frame,
            (int(round(xc_px)), int(round(yc_px))),
            int(round(radius_px)),
            (210, 210, 210),
            1,
        )

        # Dibujar marcador naranja de alto contraste (BGR: 0, 140, 255)
        # HSV para este color: H ~ 15-25, S ~ 200-255, V ~ 240-255
        marker_color_bgr = (0, 140, 255)
        cv2.circle(
            frame,
            (int(round(px_noisy)), int(round(py_noisy))),
            14,
            marker_color_bgr,
            -1,
        )

        out.write(frame)

        # Guardar ground truth
        x_m_true = (px_true - xc_px) / scale_px_per_m
        y_m_true = (yc_px - py_true) / scale_px_per_m
        records.append({
            "frame": frame_idx,
            "t": t,
            "x": x_m_true,
            "y": y_m_true,
            "theta": theta_true,
            "omega": omega_rad_s + alpha_rad_s2 * t,
            "r": radius_meters,
            "a_n": (omega_rad_s + alpha_rad_s2 * t) ** 2 * radius_meters,
        })

    out.release()

    df_truth = pd.DataFrame(records)
    df_truth.to_csv(output_csv_path, index=False)
    print(f"[OK] Video sintético generado: {output_video_path}")
    print(f"[OK] Ground Truth exportado: {output_csv_path}")


if __name__ == "__main__":
    generate_synthetic_circular_video()
