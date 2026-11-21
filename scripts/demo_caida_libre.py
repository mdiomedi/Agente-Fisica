"""
Demo Ejecutable: Cinemática de Caída Libre (Pelota Cayendo)
Paso inicial de familiarización con Computer Vision y Cinemática Vectorial.

Ejecución:
    python scripts/demo_caida_libre.py
"""

import sys
import os

# Asegurar importación de src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.generate_synthetic_falling_ball import generate_synthetic_falling_ball
from src.calibration import calculate_scale
from src.tracking import VideoTracker
from src.kinematics import compute_cartesian_kinematics, fit_free_fall
from src.visualizer import plot_free_fall_dashboard, render_annotated_video_cartesian


def main():
    print("=" * 70)
    print(" LÍNEA III (GRUPO 6) - DEMO DE FAMILIARIZACIÓN: PELOTA CAYENDO (1D/2D)")
    print("=" * 70)

    video_path = "data/videos/pelota_cayendo_sintetica.mp4"
    ground_truth_path = "data/tracker/caida_libre_ground_truth.csv"
    dashboard_path = "data/output/dashboard_caida_libre.png"
    annotated_video_path = "data/output/video_anotado_caida_libre.mp4"

    # 1. Generar video sintético si no existe o regenerarlo
    print("\n[1/5] Generando video sintético con física real (g = 9.81 m/s²)...")
    generate_synthetic_falling_ball(
        output_video_path=video_path,
        output_csv_path=ground_truth_path,
        fps=30.0,
        scale_px_per_m=650.0,
        y0_meters=1.60,
        simulate_motion_blur=True,
    )

    # 2. Calibración espacial
    print("\n[2/5] Calibración espacial a partir del patrón de referencia...")
    # Patrón de 0.50 m mide 325 px en el video generado
    scale, sigma_scale = calculate_scale(
        pixel_distance=325.0,
        real_distance_meters=0.50,
        pixel_uncertainty=2.0,
        real_uncertainty_meters=0.002,
    )
    print(f"      Factor de escala S = ({scale:.2f} ± {sigma_scale:.2f}) px/m")

    # 3. Detección y Tracking por color HSV
    print("\n[3/5] Procesando video con OpenCV (detección HSV y momentos subpíxel)...")
    tracker = VideoTracker(
        video_path=video_path,
        scale_px_per_m=scale,
        sigma_scale=sigma_scale,
    )
    df_pos = tracker.process_with_hsv(
        hsv_lower=(10, 100, 100),
        hsv_upper=(35, 255, 255),
    )
    print(f"      Detecciones obtenidas: {len(df_pos)} cuadros.")

    # Filtrar etapa de vuelo (antes de reposar en el suelo, y > 0.20 m)
    df_vuelo = df_pos[df_pos["y"] > 0.20].copy()

    # 4. Cinemática cartesiana y ajuste de gravedad
    print("\n[4/5] Calculando cinemática cartesiana y ajuste cuadrático...")
    df_kin = compute_cartesian_kinematics(
        df=df_vuelo,
        savgol_window=9,
        savgol_polyorder=2,
    )
    fit_res = fit_free_fall(df_kin["t"].values, df_kin["y"].values)

    print("\n" + "-" * 50)
    print(" RESULTADOS FÍSICOS - CAÍDA LIBRE")
    print("-" * 50)
    print(f"  y_0 ajustado:       ({fit_res['y_0']:.3f} ± {fit_res['sigma_y_0']:.3f}) m")
    print(f"  v_0 ajustado:       ({fit_res['v_0']:.3f} ± {fit_res['sigma_v_0']:.3f}) m/s")
    print(f"  g experimental:     ({fit_res['g']:.3f} ± {fit_res['sigma_g']:.3f}) m/s²")
    print(f"  g teórico local:    {fit_res['g_theoretical']:.3f} m/s²")
    print(f"  Discrepancia Delta g: {fit_res['discrepancy_g']:.3f} m/s²")
    print(f"  Coeficiente R²:     {fit_res['r_squared']:.5f}")
    print(f"  RMSE de residuos:   {fit_res['rmse_residuals']:.4f} m")

    # Chequeo de compatibilidad z-score
    z_score = fit_res["discrepancy_g"] / fit_res["sigma_g"] if fit_res["sigma_g"] > 0 else 0
    print(f"  Test de z-score:    z = {z_score:.2f} (criterio z <= 2: {'COMPATIBLE' if z_score <= 2 else 'DESVIO'})")
    print("-" * 50)

    # 5. Generar dashboard y video anotado
    print("\n[5/5] Renderizando productos visuales...")
    plot_free_fall_dashboard(df_kin, fit_result=fit_res, save_path=dashboard_path)
    print(f"      Dashboard guardado en: {dashboard_path}")

    render_annotated_video_cartesian(
        video_input_path=video_path,
        video_output_path=annotated_video_path,
        df_kinematics=df_kin,
        scale_px_per_m=scale,
    )
    print(f"      Video anotado exportado en: {annotated_video_path}")

    print("\n[OK] DEMO FINALIZADA CON EXITO.")
    print("=" * 70)


if __name__ == "__main__":
    main()
