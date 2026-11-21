"""
Script CLI Llave en Mano para Procesar Videos Reales Filmados en Laboratorio.
Ejecuta de principio a fin la calibración, tracking, filtrado y renderizado con overlay.

Uso:
    # Calibración interactiva por 2 clicks con marca roja:
    python scripts/procesar_video_real.py --video data/videos/mi_video.mp4 --real-dist 0.10 --color red

    # Con píxeles ya conocidos:
    python scripts/procesar_video_real.py --video data/videos/mi_video.mp4 --pixel-dist 150 --real-dist 0.10
"""

import sys
import os
import argparse

# Asegurar importación de src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.pipeline import run_pipeline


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

    print("=" * 75)
    print(f" PROCESANDO VIDEO REAL: {args.video}")
    print("=" * 75)

    try:
        res = run_pipeline(
            video_path=args.video,
            output_dir=args.output_dir,
            pixel_dist=args.pixel_dist,
            real_dist=args.real_dist,
            pixel_uncert=args.pixel_uncert,
            real_uncert=args.real_uncert,
            mode=args.mode,
            color_preset=args.color,
            hsv_lower=args.hsv_lower,
            hsv_upper=args.hsv_upper,
            tracker_file=args.tracker_file,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] Error: {exc}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[ADVERTENCIA] Proceso cancelado por el usuario.")
        sys.exit(1)

    print(f"\n[1/5] Calibración: S = ({res['scale']:.2f} ± {res['sigma_scale']:.2f}) px/m")
    print(f"[2/5] Video: {res['width']}x{res['height']} @ {res['fps']:.2f} FPS")
    print(f"      [OK] Cuadros detectados: {res['n_detected']} de {res['n_frames']}")
    print(f"[3/5] Centro ajustado: ({res['xc']:.4f}, {res['yc']:.4f}) m")
    print(f"      Radio medio: R = ({res['r_mean']:.4f} ± {res['sigma_r']:.4f}) m")
    print(f"      Relación r_min / r_max = {res['ellipticity_ratio']:.3f}")
    if res["perspective_valid"]:
        print("      [OK] Perspectiva valida (plano normal a la camara).")
    else:
        print(f"      [ADVERTENCIA] {res['perspective_message']}")

    print("\n" + "-" * 55)
    print(" RESULTADOS CINEMÁTICOS OBTENIDOS")
    print("-" * 55)
    print(f"  Velocidad angular ajustada: omega = ({res['omega']:.4f} ± {res['sigma_omega']:.4f}) rad/s")
    print(f"  Coeficiente R²:             {res['r_squared']:.6f}")
    print(f"  a_n proyectada (derivada):   {res['a_n_derivada']:.3f} m/s²")
    print(f"  a_n cinemática (omega²·R):   {res['a_n_cinematica']:.3f} m/s²")
    print(f"  Discrepancia media Delta a_n: {res['disc_an']:.3f} m/s² ({res['disc_an_pct']:.2f}%)")
    print("-" * 55)

    comp = res.get("tracker_comparison")
    if comp:
        print("\n[4b] Contraste contra mediciones de Tracker de Línea II...")
        print(f"      RMSE en Radio:       {comp['radio']['rmse']:.4f} m (Relativo: {comp['radio']['mean_relative_error_pct']:.2f}%)")
        print(f"      RMSE en Velocidad w: {comp['omega']['rmse']:.4f} rad/s (Relativo: {comp['omega']['mean_relative_error_pct']:.2f}%)")

    print(f"\n[5/5] [OK] Dashboard guardado en: {res['dashboard_path']}")
    print(f"      [OK] Video con overlay guardado en: {res['annotated_video_path']}")
    print("\n[OK] PROCESAMIENTO COMPLETADO EXITOSAMENTE.")
    print("=" * 75)


if __name__ == "__main__":
    main()
