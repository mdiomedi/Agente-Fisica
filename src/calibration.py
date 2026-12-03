"""
Módulo de Calibración Espacial, Temporal y Ajuste Geométrico del Centro de Giro.
"""

from typing import Tuple, Dict, Any, List, Optional
import os
import cv2
import numpy as np


def calculate_scale(
    pixel_distance: float,
    real_distance_meters: float,
    pixel_uncertainty: float = 2.0,
    real_uncertainty_meters: float = 0.002,
) -> Tuple[float, float]:
    """
    Calcula el factor de escala en píxeles por metro (px/m) y propaga su incerteza.

    Parámetros:
        pixel_distance: Distancia medida en la imagen en píxeles.
        real_distance_meters: Longitud real del patrón de calibración en metros.
        pixel_uncertainty: Incerteza en la marcación de píxeles (default: +-2 px).
        real_uncertainty_meters: Incerteza de la regla/patrón físico (default: +-2 mm).

    Retorna:
        scale_px_per_m: Factor de escala (px/m).
        sigma_scale: Incerteza propagada del factor de escala (px/m).
    """
    if real_distance_meters <= 0:
        raise ValueError("La distancia real debe ser mayor a cero.")
    if pixel_distance <= 0:
        raise ValueError("La distancia en píxeles debe ser mayor a cero.")

    scale = pixel_distance / real_distance_meters

    # Propagación de error para S = L_px / L_real:
    # (sigma_S / S)^2 = (sigma_px / L_px)^2 + (sigma_real / L_real)^2
    rel_error_sq = (pixel_uncertainty / pixel_distance) ** 2 + (
        real_uncertainty_meters / real_distance_meters
    ) ** 2
    sigma_scale = scale * np.sqrt(rel_error_sq)

    return float(scale), float(sigma_scale)


def calibrate_scale_interactive(
    video_path: str,
    real_distance_meters: float,
    frame_index: int = 0,
    pixel_uncertainty: float = 2.0,
    real_uncertainty_meters: float = 0.002,
) -> Tuple[float, float, float]:
    """
    Opción 2: Calibración interactiva semi-automática (2 clicks con el mouse).
    Abre una ventana con el cuadro de calibración del video para hacer click
    en los dos extremos del patrón conocido (ej: papel de 10 cm, regla).

    Calcula automáticamente la distancia euclídea en píxeles, la escala S (px/m) y su incerteza.

    Retorna:
        scale_px_per_m: Factor de escala (px/m).
        sigma_scale: Incerteza propagada (px/m).
        pixel_distance: Distancia medida entre ambos clicks (px).
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video no encontrado: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video: {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise RuntimeError(f"No se pudo extraer el cuadro {frame_index} para calibrar.")

    points: List[Tuple[int, int]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((int(x), int(y)))

    # 1. Intentar interfaz OpenCV interactiva
    use_cv2_gui = False
    try:
        win_title = "Calibracion (2 clicks en los extremos del patron) - Enter para confirmar, R para reiniciar"
        cv2.namedWindow(win_title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(win_title, on_mouse)
        use_cv2_gui = True

        print("\n" + "=" * 65)
        print(" 🎯 MODO DE CALIBRACIÓN INTERACTIVA (2 CLICKS)")
        print(f" Haz click en los dos extremos del patrón de {real_distance_meters:.2f} m.")
        print(" Presiona ENTER o ESPACIO para confirmar | 'r' para reiniciar.")
        print("=" * 65 + "\n")

        while True:
            canvas = frame.copy()
            # Instrucciones en pantalla
            info_1 = f"Clicks: {len(points)}/2 | Patron real: {real_distance_meters:.2f} m"
            info_2 = "ENTER: Confirmar | 'r': Reiniciar | 'q': Cancelar"
            cv2.rectangle(canvas, (10, 10), (700, 75), (0, 0, 0), -1)
            cv2.putText(canvas, info_1, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(canvas, info_2, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            for idx, pt in enumerate(points):
                cv2.circle(canvas, pt, 6, (0, 0, 255), -1)
                cv2.putText(canvas, f"P{idx+1}", (pt[0] + 8, pt[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            if len(points) == 2:
                cv2.line(canvas, points[0], points[1], (0, 255, 0), 2)
                d_px = float(np.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]))
                mid_x = (points[0][0] + points[1][0]) // 2
                mid_y = (points[0][1] + points[1][1]) // 2 - 10
                cv2.putText(canvas, f"{d_px:.1f} px", (mid_x, mid_y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            cv2.imshow(win_title, canvas)
            key = cv2.waitKey(30) & 0xFF

            if key in [13, 32]:  # Enter o Espacio
                if len(points) == 2:
                    break
                else:
                    print("[ADVERTENCIA] Por favor marca los 2 puntos antes de confirmar.")
            elif key == ord("r"):
                points.clear()
            elif key in [27, ord("q")]:  # Esc o q
                cv2.destroyAllWindows()
                raise KeyboardInterrupt("Calibración cancelada.")

        cv2.destroyAllWindows()
    except Exception as e:
        if isinstance(e, KeyboardInterrupt):
            raise
        # Si falla OpenCV GUI (entorno headless / sin display X11)
        use_cv2_gui = False

    # 2. Fallback con Matplotlib ginput si OpenCV GUI no estuvo disponible
    if len(points) < 2 and not use_cv2_gui:
        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(11, 7))
            ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"Calibración (2 Clicks): Haz click en los 2 extremos del patrón ({real_distance_meters:.2f} m)",
                fontweight="bold",
            )
            plt.tight_layout()
            pts = plt.ginput(2, timeout=60)
            plt.close(fig)
            if len(pts) == 2:
                points = [(int(round(p[0])), int(round(p[1]))) for p in pts]
        except Exception:
            pass

    if len(points) < 2:
        raise RuntimeError(
            "No se pudieron registrar los 2 puntos de calibración interactiva. "
            "Si estás en un servidor remoto sin entorno gráfico, especifica '--pixel-dist' manualmente."
        )

    p1, p2 = points[0], points[1]
    pixel_distance = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    scale, sigma_scale = calculate_scale(
        pixel_distance=pixel_distance,
        real_distance_meters=real_distance_meters,
        pixel_uncertainty=pixel_uncertainty,
        real_uncertainty_meters=real_uncertainty_meters,
    )

    print(f"[OK] Puntos seleccionados: P1={p1}, P2={p2}")
    print(f"[OK] Distancia medida: {pixel_distance:.2f} px")
    print(f"[OK] Escala calculada: S = ({scale:.2f} ± {sigma_scale:.2f}) px/m")

    return float(scale), float(sigma_scale), float(pixel_distance)


def fit_circle_kasa(
    x: np.ndarray, y: np.ndarray
) -> Tuple[float, float, float, float]:
    """
    Ajusta una circunferencia a un conjunto de puntos 2D (x, y) utilizando el
    método algebraico de Kåsa (mínimos cuadrados lineales para x^2 + y^2 + D*x + E*y + F = 0).

    Retorna:
        xc: Coordenada X del centro.
        yc: Coordenada Y del centro.
        radius: Radio medio de la circunferencia.
        sigma_radius: Desviación estándar / incerteza del radio ajustado.
    """
    if len(x) < 3 or len(y) < 3:
        raise ValueError("Se necesitan al menos 3 puntos para ajustar un círculo.")

    A = np.column_stack([x, y, np.ones_like(x)])
    b = x**2 + y**2

    # Resolver el sistema por mínimos cuadrados: A * c = b
    c, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)

    xc = c[0] / 2.0
    yc = c[1] / 2.0
    val = c[2] + xc**2 + yc**2
    radius = np.sqrt(max(val, 1e-12))

    # Incerteza del radio como desviación estándar de los radios residuales
    radii = np.sqrt((x - xc) ** 2 + (y - yc) ** 2)
    sigma_radius = float(np.std(radii, ddof=1))

    return float(xc), float(yc), float(radius), sigma_radius


def check_perspective_distortion(
    x: np.ndarray, y: np.ndarray, xc: float, yc: float
) -> Dict[str, Any]:
    """
    Verifica el requerimiento obligatorio de la cátedra:
    "Verificar que el radio medido sea constante: si no lo es, hay error de perspectiva."

    Calcula la variación del radio respecto al ángulo polar theta y estima si la
    trayectoria es circular o elíptica (indicando inclinación de la cámara).
    """
    radii = np.sqrt((x - xc) ** 2 + (y - yc) ** 2)
    r_mean = np.mean(radii)
    r_std = np.std(radii, ddof=1)
    r_min = np.min(radii)
    r_max = np.max(radii)

    ratio = r_min / r_max if r_max > 0 else 0.0
    eccentricity = np.sqrt(max(0.0, 1.0 - (ratio**2)))

    # Criterio: Si el ratio es menor a 0.95 (diferencia > 5% entre ejes) o
    # la dispersión relativa del radio supera el 4%, alertar perspectiva
    is_valid = ratio >= 0.95 and (r_std / r_mean) <= 0.05

    if is_valid:
        msg = (
            f"El radio medido es compatible con una circunferencia plana (r = {r_mean:.4f} m, "
            f"variación relativa = {r_std/r_mean*100:.2f}%). "
            f"No se detecta inclinación de perspectiva significativa."
        )
    else:
        msg = (
            f"¡ALERTA DE PERSPECTIVA!: El radio oscila con una relación r_min/r_max = {ratio:.3f} "
            f"(excentricidad estimada e = {eccentricity:.3f}, dispersión relativa = {r_std/r_mean*100:.2f}%). "
            f"Indica que la cámara no está perfectamente perpendicular al plano de giro o existe distorsión óptica."
        )

    return {
        "is_perspective_valid": bool(is_valid),
        "r_mean": float(r_mean),
        "r_std": float(r_std),
        "r_min": float(r_min),
        "r_max": float(r_max),
        "ellipticity_ratio": float(ratio),
        "eccentricity": float(eccentricity),
        "warning_message": msg,
    }
