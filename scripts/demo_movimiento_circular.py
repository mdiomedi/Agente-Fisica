"""
Demo Ejecutable: Cinemática de Movimiento Circular (MCU / MCUV)
Pipeline completo de la Línea III (Grupo 6).

Ejecución:
    python scripts/demo_movimiento_circular.py
"""

import sys
import os
import numpy as np

# Asegurar importación de src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.generate_synthetic_video import generate_synthetic_circular_video
from src.calibration import calculate_scale, fit_circle_kasa, check_perspective_distortion
from src.tracking import VideoTracker
from src.kinematics import compute_circular_kinematics, fit_mcu
from src.tracker_comparison import load_tracker_file, compare_trajectories
from src.visualizer import plot_kinematics_dashboard, render_annotated_video


def main():
    print("=" * 75)
    print(" LÍNEA III (GRUPO 6) - DEMO DE MOVIMIENTO CIRCULAR (MCU / MCUV)")
    print("=" * 75)

    video_path = "data/videos/movimiento_circular_sintetico.mp4"
    ground_truth_path = "data/tracker/sintetico_ground_truth.csv"
    dashboard_path = "data/output/dashboard_cinematico.png"
    annotated_video_path = "data/output/video_anotado_movimiento_circular.mp4"

    # 1. Generar video sintético si no existe o regenerarlo
    print("\n[1/6] Generando video sintético (R = 0.25 m, omega = 3.50 rad/s)...")
    generate_synthetic_circular_video(
        output_video_path=video_path,
        output_csv_path=ground_truth_path,
        duration_sec=6.0,
        fps=30.0,
        radius_meters=0.25,
        omega_rad_s=3.50,
        scale_px_per_m=1200.0,
        noise_std_px=0.8,
    )

    # 2. Calibración espacial
    print("\n[2/6] Calibración espacial del patrón...")
    scale, sigma_scale = calculate_scale(
        pixel_distance=240.0,
        real_distance_meters=0.20,
        pixel_uncertainty=2.0,
        real_uncertainty_meters=0.002,
    )
    print(f"      Factor de escala S = ({scale:.2f} ± {sigma_scale:.2f}) px/m")

    # 3. Detección y Seguimiento Offline (OpenCV HSV)
    print("\n[3/6] Procesando video con OpenCV HSV Tracking...")
    tracker = VideoTracker(
        video_path=video_path,
        scale_px_per_m=scale,
        sigma_scale=sigma_scale,
    )
    df_pos = tracker.process_with_hsv(
        hsv_lower=(10, 100, 100),
        hsv_upper=(35, 255, 255),
    )
    print(f"      Cuadros trackeados: {len(df_pos)} de {tracker.total_frames}.")

    # 4. Ajuste del centro de giro y chequeo de perspectiva
    print("\n[4/6] Estimando centro de rotación y chequeo de perspectiva...")
    xc, yc, r_fit, sigma_r = fit_circle_kasa(df_pos["x"].values, df_pos["y"].values)
    print(f"      Centro ajustado: xc = {xc:.4f} m, yc = {yc:.4f} m")
    print(f"      Radio medio:     R = ({r_fit:.4f} ± {sigma_r:.4f}) m")

    persp_check = check_perspective_distortion(df_pos["x"].values, df_pos["y"].values, xc, yc)
    print(f"      Relación r_min / r_max = {persp_check['ellipticity_ratio']:.3f}")
    print(f"      Chequeo de perspectiva: {'VALIDO (Circulo plano)' if persp_check['is_perspective_valid'] else 'ADVERTENCIA DE PERSPECTIVA'}")

    # 5. Motor cinemático polar e intrínseco
    print("\n[5/6] Calculando magnitudes cinemáticas (polares e intrínsecas)...")
    df_kin = compute_circular_kinematics(
        df=df_pos,
        xc=xc,
        yc=yc,
        savgol_window=15,
        savgol_polyorder=3,
    )
    mcu_res = fit_mcu(df_kin["t"].values, df_kin["theta"].values)

    an_deriv_mean = float(np.mean(df_kin["a_centripeta_derivada"]))
    an_cin_mean = float(np.mean(df_kin["a_centripeta_cinematica"]))
    disc_an = float(np.mean(np.abs(df_kin["discrepancia_an"])))

    print("\n" + "-" * 55)
    print(" RESULTADOS CINEMÁTICOS - MOVIMIENTO CIRCULAR")
    print("-" * 55)
    print(f"  Velocidad angular ajustada: omega = ({mcu_res['omega']:.4f} ± {mcu_res['sigma_omega']:.4f}) rad/s")
    print(f"  Coeficiente R² de theta(t): {mcu_res['r_squared']:.6f}")
    print(f"  a_n proyectada (derivada):   {an_deriv_mean:.3f} m/s²")
    print(f"  a_n cinemática (omega²·R):   {an_cin_mean:.3f} m/s²")
    print(f"  Discrepancia media Delta a_n: {disc_an:.3f} m/s² ({disc_an / an_cin_mean * 100:.2f}%)")
    print("-" * 55)

    # 6. Validación contra archivo de referencia
    print("\n[6/6] Validación estadística vs. Ground Truth / Tracker...")
    df_tracker = load_tracker_file(ground_truth_path)
    comp_r = compare_trajectories(df_kin, df_tracker, col_agent="r", col_tracker="r")
    comp_omega = compare_trajectories(df_kin, df_tracker, col_agent="omega_filt", col_tracker="omega")
    print(f"      Puntos comparados: N = {comp_r['n_points_compared']}")
    print(f"      RMSE en Radio R:       {comp_r['rmse']:.4f} m ({comp_r['mean_relative_error_pct']:.2f}%)")
    print(f"      RMSE en Velocidad w:   {comp_omega['rmse']:.4f} rad/s ({comp_omega['mean_relative_error_pct']:.2f}%)")

    # Renderizados
    plot_kinematics_dashboard(df_kin, xc, yc, fit_result=mcu_res, save_path=dashboard_path)
    print(f"      Dashboard guardado en: {dashboard_path}")

    xc_px = xc * scale
    yc_px = tracker.height - (yc * scale)
    render_annotated_video(
        video_input_path=video_path,
        video_output_path=annotated_video_path,
        df_kinematics=df_kin,
        scale_px_per_m=scale,
        xc_px=xc_px,
        yc_px=yc_px,
    )
    print(f"      Video con overlay guardado en: {annotated_video_path}")

    print("\n[OK] DEMO CIRCULAR FINALIZADA CON EXITO.")
    print("=" * 75)


if __name__ == "__main__":
    main()
