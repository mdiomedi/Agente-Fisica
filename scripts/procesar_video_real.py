"""
Script CLI Llave en Mano para Procesar Videos Reales Filmados en Laboratorio.
Ejecuta de principio a fin la calibración, tracking, filtrado y renderizado con overlay.

Uso:
    python scripts/procesar_video_real.py --video data/videos/mi_video.mp4 --pixel-dist 320 --real-dist 0.25
"""

import sys
import os
import argparse
import numpy as np

# Asegurar importación de src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.calibration import calculate_scale, calibrate_scale_interactive, fit_circle_kasa, check_perspective_distortion
from src.tracking import VideoTracker
from src.kinematics import compute_circular_kinematics, fit_mcu, fit_mcuv
from src.visualizer import plot_kinematics_dashboard, render_annotated_video
from src.tracker_comparison import load_tracker_file, compare_trajectories


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pipeline automatizado para procesar videos reales de laboratorio (Línea III - Grupo 6)."
    )
    parser.add_argument("--video", type=str, required=True, help="Ruta al video filmado (.mp4, .avi, .mov).")
    parser.add_argument("--pixel-dist", type=float, default=None, help="Longitud en píxeles del patrón de calibración (si se omite, se activa la calibración interactiva de 2 clicks).")
    parser.add_argument("--real-dist", type=float, default=0.10, help="Longitud real del patrón en metros (default: 0.10 m = 10 cm).")
    parser.add_argument("--pixel-uncert", type=float, default=2.0, help="Incerteza en píxeles del patrón (default: 2.0 px).")
    parser.add_argument("--real-uncert", type=float, default=0.002, help="Incerteza instrumental de la regla en metros (default: 0.002 m).")
    parser.add_argument("--mode", choices=["hsv", "yolo"], default="hsv", help="Método de tracking: 'hsv' o 'yolo' (default: hsv).")
    parser.add_argument("--color", choices=["red", "orange", "green", "blue", "custom"], default="red", help="Color de la marca giratoria: 'red' (por defecto), 'orange', 'green', 'blue' o 'custom'.")
    parser.add_argument("--hsv-lower", nargs=3, type=int, default=[10, 100, 100], help="Límite inferior HSV: H S V (solo con --color custom).")
    parser.add_argument("--hsv-upper", nargs=3, type=int, default=[35, 255, 255], help="Límite superior HSV: H S V (solo con --color custom).")
    parser.add_argument("--tracker-file", type=str, default=None, help="Ruta opcional a archivo exportado por Tracker (Línea II).")
    parser.add_argument("--output-dir", type=str, default="data/output", help="Directorio para guardar resultados (default: data/output).")
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.video):
        print(f"❌ Error: El video no existe: {args.video}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(args.video))[0]

    print("=" * 75)
    print(f" PROCESANDO VIDEO REAL: {args.video}")
    print("=" * 75)

    # 1. Calibración espacial
    print("\n[1/5] Calibración espacial...")
    if args.pixel_dist is not None:
        scale, sigma_scale = calculate_scale(
            pixel_distance=args.pixel_dist,
            real_distance_meters=args.real_dist,
            pixel_uncertainty=args.pixel_uncert,
            real_uncertainty_meters=args.real_uncert,
        )
        print(f"      Factor de escala S = ({scale:.2f} ± {sigma_scale:.2f}) px/m (Manual: {args.pixel_dist:.1f} px)")
    else:
        print("      Modo semi-automático (Opción 2: 2 clicks sobre el patrón conocido)...")
        scale, sigma_scale, px_dist = calibrate_scale_interactive(
            video_path=args.video,
            real_distance_meters=args.real_dist,
            pixel_uncertainty=args.pixel_uncert,
            real_uncertainty_meters=args.real_uncert,
        )

    # 2. Tracking
    color_desc = f"{args.color.upper()}" if args.mode == "hsv" else "YOLO"
    print(f"\n[2/5] Ejecutando tracking (Modo: {args.mode.upper()} | Color: {color_desc})...")
    tracker = VideoTracker(video_path=args.video, scale_px_per_m=scale, sigma_scale=sigma_scale)
    print(f"      Video: {tracker.width}x{tracker.height} @ {tracker.fps:.2f} FPS ({tracker.total_frames} cuadros)")

    if args.mode == "hsv":
        if args.color == "custom":
            df_pos = tracker.process_with_hsv(
                hsv_lower=tuple(args.hsv_lower),
                hsv_upper=tuple(args.hsv_upper),
            )
        else:
            df_pos = tracker.process_with_hsv(
                color_preset=args.color,
            )
    else:
        df_pos = tracker.process_with_yolo(conf_threshold=0.30)

    if len(df_pos) < 10:
        print(f"❌ Error: Se detectaron muy pocos puntos válidos ({len(df_pos)}). Verificar rango HSV o iluminación.")
        sys.exit(1)

    print(f"      ✓ Cuadros detectados con éxito: {len(df_pos)} de {tracker.total_frames}")

    # 3. Ajuste de centro y chequeo de perspectiva
    print("\n[3/5] Estimando centro de rotación y evaluando perspectiva...")
    xc, yc, r_mean, sigma_r = fit_circle_kasa(df_pos["x"].values, df_pos["y"].values)
    print(f"      Centro ajustado: ({xc:.4f}, {yc:.4f}) m")
    print(f"      Radio medio:     R = ({r_mean:.4f} ± {sigma_r:.4f}) m")

    persp = check_perspective_distortion(df_pos["x"].values, df_pos["y"].values, xc, yc)
    print(f"      Relación r_min / r_max = {persp['ellipticity_ratio']:.3f}")
    if persp["is_perspective_valid"]:
        print("      ✓ Perspectiva válida (plano normal a la cámara).")
    else:
        print(f"      ⚠️ Advertencia: {persp['warning_message']}")

    # 4. Cinemática vectorial y filtrado
    print("\n[4/5] Calculando cinemática vectorial con Savitzky-Golay...")
    df_kin = compute_circular_kinematics(df=df_pos, xc=xc, yc=yc, savgol_window=15, savgol_polyorder=3)
    mcu_res = fit_mcu(df_kin["t"].values, df_kin["theta"].values)

    an_deriv_mean = float(np.mean(df_kin["a_centripeta_derivada"]))
    an_cin_mean = float(np.mean(df_kin["a_centripeta_cinematica"]))
    disc_an = float(np.mean(np.abs(df_kin["discrepancia_an"])))

    print("\n" + "-" * 55)
    print(" RESULTADOS CINEMÁTICOS OBTENIDOS")
    print("-" * 55)
    print(f"  Velocidad angular ajustada: omega = ({mcu_res['omega']:.4f} ± {mcu_res['sigma_omega']:.4f}) rad/s")
    print(f"  Coeficiente R²:             {mcu_res['r_squared']:.6f}")
    print(f"  a_n proyectada (derivada):   {an_deriv_mean:.3f} m/s²")
    print(f"  a_n cinemática (omega²·R):   {an_cin_mean:.3f} m/s²")
    print(f"  Discrepancia media Delta a_n: {disc_an:.3f} m/s² ({disc_an / an_cin_mean * 100:.2f}%)")
    print("-" * 55)

    # Validación opcional contra Tracker
    if args.tracker_file and os.path.exists(args.tracker_file):
        print("\n[4b] Contrastando contra mediciones de Tracker de Línea II...")
        df_tr = load_tracker_file(args.tracker_file)
        comp_r = compare_trajectories(df_kin, df_tr, col_agent="r", col_tracker="r")
        comp_w = compare_trajectories(df_kin, df_tr, col_agent="omega_filt", col_tracker="omega")
        print(f"      RMSE en Radio:       {comp_r['rmse']:.4f} m (Relativo: {comp_r['mean_relative_error_pct']:.2f}%)")
        print(f"      RMSE en Velocidad w: {comp_w['rmse']:.4f} rad/s (Relativo: {comp_w['mean_relative_error_pct']:.2f}%)")

    # 5. Renderizado y exportación
    print("\n[5/5] Renderizando dashboard de gráficos y video anotado...")
    dashboard_out = os.path.join(args.output_dir, f"dashboard_{basename}.png")
    plot_kinematics_dashboard(df_kin, xc, yc, fit_result=mcu_res, save_path=dashboard_out)
    print(f"      ✓ Dashboard guardado en: {dashboard_out}")

    video_out = os.path.join(args.output_dir, f"video_anotado_{basename}.mp4")
    render_annotated_video(
        video_input_path=args.video,
        video_output_path=video_out,
        df_kinematics=df_kin,
        scale_px_per_m=scale,
        xc_px=xc * scale,
        yc_px=tracker.height - (yc * scale),
    )
    print(f"      ✓ Video con overlay vectorial guardado en: {video_out}")

    print("\n✓ PROCESAMIENTO COMPLETADO EXITOSAMENTE.")
    print("=" * 75)


if __name__ == "__main__":
    main()
