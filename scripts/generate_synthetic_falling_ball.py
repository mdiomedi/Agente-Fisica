"""
Script generador de video sintético de una Pelota Cayendo (Caída Libre / Movimiento 1D-2D).
Permite familiarizarse con OpenCV, calibración, derivación numérica, filtrado Savitzky-Golay
y ajuste de g antes de abordar el movimiento circular.
"""

import os
import cv2
import numpy as np
import pandas as pd


def generate_synthetic_falling_ball(
    output_video_path: str = "data/videos/pelota_cayendo_sintetica.mp4",
    output_csv_path: str = "data/tracker/caida_libre_ground_truth.csv",
    fps: float = 30.0,
    width: int = 720,
    height: int = 1280,
    scale_px_per_m: float = 650.0,  # 650 px/m -> 1.5 m son ~975 px
    y0_meters: float = 1.60,
    v0_meters_s: float = 0.0,
    g_accel: float = 9.80665,
    ball_radius_px: int = 18,
    noise_std_px: float = 0.7,
    simulate_motion_blur: bool = True,
) -> None:
    """
    Genera un video sintético vertical de una pelota cayendo con física exacta,
    patrón métrico de calibración y archivo de verdad de terreno (ground truth).
    """
    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # Tiempo de caída hasta el fondo (~ 0.2 m del piso)
    # y(t) = y0 - 0.5 * g * t^2 >= 0.15
    t_impact = np.sqrt(2 * (y0_meters - 0.15) / g_accel)
    total_frames = int(np.ceil((t_impact + 0.3) * fps))

    x0_px = width / 2.0
    # En OpenCV, py = height - (y_m * scale)
    records = []

    for frame_idx in range(total_frames):
        t = frame_idx / fps

        if t <= t_impact:
            # En caída libre pura
            y_m = y0_meters + v0_meters_s * t - 0.5 * g_accel * (t**2)
            vy_m = v0_meters_s - g_accel * t
            ay_m = -g_accel
        else:
            # Detenida en el suelo tras el impacto
            y_m = 0.15
            vy_m = 0.0
            ay_m = 0.0

        x_m = 0.0
        vx_m = 0.0
        ax_m = 0.0

        # Coordenadas exactas en píxeles
        px_true = x0_px
        py_true = height - (y_m * scale_px_per_m)

        # Ruido instrumental de medición
        px_noisy = px_true + np.random.normal(0, noise_std_px)
        py_noisy = py_true + np.random.normal(0, noise_std_px)

        # Crear cuadro con fondo de laboratorio gris suave
        frame = np.full((height, width, 3), 245, dtype=np.uint8)

        # 1. Dibujar regla / patrón métrico de calibración (ej. barra de 0.50 m = 325 px)
        calib_m = 0.50
        calib_len_px = int(round(calib_m * scale_px_per_m))
        calib_x = 80
        calib_y2 = height - 100
        calib_y1 = calib_y2 - calib_len_px

        cv2.line(frame, (calib_x, calib_y1), (calib_x, calib_y2), (40, 40, 40), 5)
        cv2.line(frame, (calib_x - 12, calib_y1), (calib_x + 12, calib_y1), (40, 40, 40), 3)
        cv2.line(frame, (calib_x - 12, calib_y2), (calib_x + 12, calib_y2), (40, 40, 40), 3)
        cv2.putText(
            frame,
            f"Patron: {calib_m:.2f} m ({calib_len_px} px)",
            (calib_x + 20, (calib_y1 + calib_y2) // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (40, 40, 40),
            2,
        )

        # 2. Dibujar línea del piso
        ground_py = int(round(height - (0.15 * scale_px_per_m)))
        cv2.line(frame, (20, ground_py), (width - 20, ground_py), (100, 100, 100), 2)
        cv2.putText(
            frame,
            "Suelo de referencia",
            (width - 260, ground_py - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (100, 100, 100),
            1,
        )

        # 3. Dibujar pelota naranja de alto contraste
        marker_color = (0, 140, 255)  # BGR naranja
        center_pt = (int(round(px_noisy)), int(round(py_noisy)))

        if simulate_motion_blur and abs(vy_m) > 1.0 and t <= t_impact:
            # Simular desenfoque vertical por velocidad
            blur_len = int(min(25, round(abs(vy_m) * 3.5)))
            axes_len = (ball_radius_px, ball_radius_px + blur_len)
            cv2.ellipse(frame, center_pt, axes_len, 0, 0, 360, marker_color, -1)
        else:
            cv2.circle(frame, center_pt, ball_radius_px, marker_color, -1)

        out.write(frame)

        if t <= t_impact:
            records.append({
                "frame": frame_idx,
                "t": t,
                "x_px": px_true,
                "y_px": py_true,
                "x": x_m,
                "y": y_m,
                "vx": vx_m,
                "vy": vy_m,
                "ax": ax_m,
                "ay": ay_m,
            })

    out.release()

    df_gt = pd.DataFrame(records)
    df_gt.to_csv(output_csv_path, index=False)
    print(f"[OK] Video generado: {output_video_path} ({len(records)} cuadros utiles)")
    print(f"[OK] Ground truth exportado: {output_csv_path}")


if __name__ == "__main__":
    generate_synthetic_falling_ball()
