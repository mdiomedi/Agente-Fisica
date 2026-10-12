"""
Módulo de Calibración Espacial, Temporal y Ajuste Geométrico del Centro de Giro.
"""

from typing import Tuple, Dict, Any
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

    Retorna un diccionario con:
        - 'is_perspective_valid': booleano (True si el radio es suficientemente constante).
        - 'r_min', 'r_max': radios mínimo y máximo observados.
        - 'ellipticity_ratio': r_min / r_max (cercano a 1.0 para círculo perfecto).
        - 'eccentricity': excentricidad de la trayectoria (0 para círculo).
        - 'warning_message': mensaje con recomendación para el reporte.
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
