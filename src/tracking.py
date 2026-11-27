"""
Módulo de Detección y Seguimiento (Tracking) Offline para Video Pregrabado.
Soporta detección sub-píxel por color/contorno HSV (con soporte para rojo circular y presets)
y tracking con YOLO (Ultralytics).
"""

from typing import Tuple, Optional, Dict, Any, List
import os
import cv2
import numpy as np
import pandas as pd


def get_color_mask(
    hsv: np.ndarray,
    color_preset: Optional[str] = None,
    hsv_lower: Optional[np.ndarray] = None,
    hsv_upper: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Genera la máscara binaria en el espacio HSV.
    Maneja el caso especial del ROJO que envuelve el círculo de matices (0-12 y 165-180).
    """
    preset = color_preset.lower() if color_preset else None

    if preset == "red":
        # En OpenCV HSV, el rojo está partido en dos extremos: [0, 12] y [165, 180]
        mask1 = cv2.inRange(hsv, np.array([0, 70, 50], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8))
        mask2 = cv2.inRange(hsv, np.array([165, 70, 50], dtype=np.uint8), np.array([180, 255, 255], dtype=np.uint8))
        return cv2.bitwise_or(mask1, mask2)
    elif preset == "orange":
        return cv2.inRange(hsv, np.array([10, 100, 100], dtype=np.uint8), np.array([28, 255, 255], dtype=np.uint8))
    elif preset == "green":
        return cv2.inRange(hsv, np.array([35, 70, 70], dtype=np.uint8), np.array([85, 255, 255], dtype=np.uint8))
    elif preset == "blue":
        return cv2.inRange(hsv, np.array([95, 80, 80], dtype=np.uint8), np.array([130, 255, 255], dtype=np.uint8))
    elif hsv_lower is not None and hsv_upper is not None:
        return cv2.inRange(hsv, hsv_lower, hsv_upper)
    else:
        # Default de compatibilidad: naranja / amarillo brillante
        return cv2.inRange(hsv, np.array([10, 100, 100], dtype=np.uint8), np.array([35, 255, 255], dtype=np.uint8))


def detect_marker_hsv(
    frame: np.ndarray,
    hsv_lower: Optional[np.ndarray] = None,
    hsv_upper: Optional[np.ndarray] = None,
    color_preset: Optional[str] = None,
    min_area: float = 12.0,
    max_area: float = 50000.0,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Detecta el centroide de una marca de alto contraste en el espacio HSV con precisión sub-píxel.

    Retorna:
        (cx, cy, area, sigma_px) si se detecta un objeto válido, o None si no.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = get_color_mask(hsv, color_preset=color_preset, hsv_lower=hsv_lower, hsv_upper=hsv_upper)

    # Limpieza morfológica para eliminar ruido
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Filtrar por área
    valid_contours = [c for c in contours if min_area <= cv2.contourArea(c) <= max_area]
    if not valid_contours:
        return None

    # Tomar el contorno más grande (o más contrastado)
    largest_contour = max(valid_contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    m = cv2.moments(largest_contour)

    if m["m00"] == 0:
        return None

    # Centroide con momentos (precisión sub-píxel)
    cx = m["m10"] / m["m00"]
    cy = m["m01"] / m["m00"]

    # Incerteza espacial estimada basada en el radio equivalente del contorno
    equiv_radius = np.sqrt(area / np.pi)
    sigma_px = max(1.0, 0.15 * equiv_radius)

    return float(cx), float(cy), float(area), float(sigma_px)


def _hsv_range_from_pixels(
    hsv_pixels: np.ndarray,
) -> Tuple[str, Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
    """
    Deriva un preset ('red' si envuelve 0/180) o un rango HSV robusto (lower, upper)
    a partir de una muestra de píxeles HSV (Nx3).
    """
    h_vals = hsv_pixels[:, 0].astype(float)
    s_vals = hsv_pixels[:, 1].astype(float)
    v_vals = hsv_pixels[:, 2].astype(float)

    h_med = int(round(float(np.median(h_vals))))
    s_med = int(round(float(np.median(s_vals))))
    v_med = int(round(float(np.median(v_vals))))

    # Caso especial del rojo en OpenCV HSV (matiz circular en extremos 0-12 y 165-180)
    red_ratio = float(np.mean((h_vals <= 12) | (h_vals >= 165)))
    if red_ratio >= 0.6 and s_med >= 60 and v_med >= 50:
        return "red", (0, 70, 50), (12, 255, 255), (h_med, s_med, v_med)

    h_p10, h_p90 = np.percentile(h_vals, [10, 90])
    s_p10 = float(np.percentile(s_vals, 10))
    v_p10 = float(np.percentile(v_vals, 10))

    h_lo = int(max(0, round(h_p10) - 14))
    h_hi = int(min(179, round(h_p90) + 14))
    s_lo = int(max(40, round(s_p10) - 65))
    v_lo = int(max(40, round(v_p10) - 65))

    return "custom", (h_lo, s_lo, v_lo), (h_hi, 255, 255), (h_med, s_med, v_med)


def sample_hsv_at_point(
    frame_bgr: np.ndarray,
    cx: int,
    cy: int,
    patch_radius: int = 4,
) -> Dict[str, Any]:
    """
    Muestrea un parche local alrededor de (cx, cy) en espacio HSV para calibrar
    el color del marcador con un solo clic (modo cuentagotas).
    """
    h_img, w_img = frame_bgr.shape[:2]
    x1 = max(0, cx - patch_radius)
    x2 = min(w_img, cx + patch_radius + 1)
    y1 = max(0, cy - patch_radius)
    y2 = min(h_img, cy + patch_radius + 1)

    patch_hsv = cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV).reshape(-1, 3)
    preset, lower, upper, med = _hsv_range_from_pixels(patch_hsv)
    return {
        "color_preset": preset,
        "hsv_lower": lower,
        "hsv_upper": upper,
        "median_hsv": med,
        "point": (int(cx), int(cy)),
    }


def auto_detect_marker_hsv(
    video_path: str,
    ref_frame_bgr: Optional[np.ndarray] = None,
    n_samples: int = 15,
    min_area: float = 15.0,
    max_area: float = 50000.0,
) -> Optional[Dict[str, Any]]:
    """
    Detecta automáticamente el marcador en movimiento comparando cuadros contra
    el fondo mediano temporal y derivando su rango de color HSV.
    Prioriza contornos móviles con mayor saturación de color (stickers/marcas).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 3:
        cap.release()
        return None

    indices = np.linspace(0, total_frames - 1, num=min(n_samples, total_frames), dtype=int)
    sampled_frames: List[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frm = cap.read()
        if ret and frm is not None:
            sampled_frames.append(frm)
    cap.release()

    if len(sampled_frames) < 3:
        return None

    # Fondo estático estimado por mediana temporal pixel a pixel
    bg_median = np.median(np.stack(sampled_frames, axis=0), axis=0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    candidates = [ref_frame_bgr] if ref_frame_bgr is not None else []
    candidates.extend(sampled_frames[len(sampled_frames) // 2 :] + sampled_frames[: len(sampled_frames) // 2])

    for frame in candidates:
        diff_gray = cv2.cvtColor(cv2.absdiff(frame, bg_median), cv2.COLOR_BGR2GRAY)
        _, fg_mask = cv2.threshold(diff_gray, 25, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid = [c for c in contours if min_area <= cv2.contourArea(c) <= max_area]
        if not valid:
            continue

        frame_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        best_contour = None
        best_score = -1.0
        best_pixels = None

        for cnt in valid:
            area = cv2.contourArea(cnt)
            c_mask = np.zeros(fg_mask.shape, dtype=np.uint8)
            cv2.drawContours(c_mask, [cnt], -1, 255, -1)
            pixels = frame_hsv[c_mask > 0]
            if len(pixels) == 0:
                continue
            mean_sat = float(np.mean(pixels[:, 1]))
            # Priorizar objetos móviles coloridos (alta saturación) y de tamaño consistente
            score = (mean_sat + 15.0) * np.sqrt(area)
            if score > best_score:
                best_score = score
                best_contour = cnt
                best_pixels = pixels

        if best_contour is not None and best_pixels is not None:
            # Descartar bordes poco saturados si el centro del marcador es colorido
            saturated = best_pixels[best_pixels[:, 1] >= 40]
            use_pixels = saturated if len(saturated) >= max(5, len(best_pixels) // 4) else best_pixels

            preset, lower, upper, med = _hsv_range_from_pixels(use_pixels)
            m = cv2.moments(best_contour)
            cx = float(m["m10"] / m["m00"]) if m["m00"] else 0.0
            cy = float(m["m01"] / m["m00"]) if m["m00"] else 0.0
            return {
                "color_preset": preset,
                "hsv_lower": lower,
                "hsv_upper": upper,
                "median_hsv": med,
                "centroid": (cx, cy),
                "area": float(cv2.contourArea(best_contour)),
            }

    return None


class VideoTracker:
    """
    Procesador offline de videos pregrabados para extracción de trayectoria.
    """

    def __init__(
        self,
        video_path: str,
        scale_px_per_m: float,
        sigma_scale: float = 1.0,
        fps_override: Optional[float] = None,
    ):
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video no encontrado: {video_path}")

        self.video_path = video_path
        self.scale = scale_px_per_m
        self.sigma_scale = sigma_scale

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir el archivo de video: {video_path}")

        self.fps = fps_override if fps_override else cap.get(cv2.CAP_PROP_FPS)
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        if self.fps <= 0:
            self.fps = 30.0  # Fallback estándar

    def process_with_hsv(
        self,
        hsv_lower: Optional[Tuple[int, int, int]] = None,
        hsv_upper: Optional[Tuple[int, int, int]] = None,
        color_preset: Optional[str] = None,
        min_area: float = 12.0,
        max_frames: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Procesa el video cuadro a cuadro usando detección de color HSV.
        Si color_preset='red', aplica automáticamente la máscara doble de rojo.
        """
        cap = cv2.VideoCapture(self.video_path)
        records: List[Dict[str, Any]] = []

        lower = np.array(hsv_lower, dtype=np.uint8) if hsv_lower is not None else None
        upper = np.array(hsv_upper, dtype=np.uint8) if hsv_upper is not None else None

        frame_idx = 0
        dt = 1.0 / self.fps

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or (max_frames is not None and frame_idx >= max_frames):
                break

            det = detect_marker_hsv(
                frame=frame,
                hsv_lower=lower,
                hsv_upper=upper,
                color_preset=color_preset,
                min_area=min_area,
            )
            t = frame_idx * dt

            if det is not None:
                cx, cy, area, sigma_px = det
                x_m = cx / self.scale
                y_m = (self.height - cy) / self.scale

                sigma_x_m = np.sqrt(
                    (sigma_px / self.scale) ** 2
                    + ((cx * self.sigma_scale) / (self.scale**2)) ** 2
                )
                sigma_y_m = np.sqrt(
                    (sigma_px / self.scale) ** 2
                    + (((self.height - cy) * self.sigma_scale) / (self.scale**2)) ** 2
                )

                records.append({
                    "frame": frame_idx,
                    "t": t,
                    "x_px": cx,
                    "y_px": cy,
                    "sigma_px": sigma_px,
                    "x": x_m,
                    "y": y_m,
                    "sigma_x": sigma_x_m,
                    "sigma_y": sigma_y_m,
                })

            frame_idx += 1

        cap.release()
        return pd.DataFrame(records)

    def process_with_yolo(
        self,
        model_name: str = "yolov8n.pt",
        class_id: Optional[int] = None,
        conf_threshold: float = 0.35,
        max_frames: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Procesa el video utilizando un modelo YOLO de Ultralytics con aceleración GPU.
        """
        try:
            from ultralytics import YOLO
        except ImportError:
            raise ImportError(
                "ultralytics no está instalado. Ejecute 'pip install ultralytics'."
            )

        model = YOLO(model_name)
        cap = cv2.VideoCapture(self.video_path)
        records: List[Dict[str, Any]] = []

        frame_idx = 0
        dt = 1.0 / self.fps

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or (max_frames is not None and frame_idx >= max_frames):
                break

            results = model.track(
                frame,
                persist=True,
                conf=conf_threshold,
                classes=[class_id] if class_id is not None else None,
                verbose=False,
            )

            t = frame_idx * dt
            if results and len(results[0].boxes) > 0:
                box = results[0].boxes[0]
                xyxy = box.xyxy[0].cpu().numpy()
                cx = float((xyxy[0] + xyxy[2]) / 2.0)
                cy = float((xyxy[1] + xyxy[3]) / 2.0)
                w_px = float(xyxy[2] - xyxy[0])
                h_px = float(xyxy[3] - xyxy[1])

                sigma_px = max(2.0, 0.05 * min(w_px, h_px))

                x_m = cx / self.scale
                y_m = (self.height - cy) / self.scale

                sigma_x_m = np.sqrt(
                    (sigma_px / self.scale) ** 2
                    + ((cx * self.sigma_scale) / (self.scale**2)) ** 2
                )
                sigma_y_m = np.sqrt(
                    (sigma_px / self.scale) ** 2
                    + (((self.height - cy) * self.sigma_scale) / (self.scale**2)) ** 2
                )

                records.append({
                    "frame": frame_idx,
                    "t": t,
                    "x_px": cx,
                    "y_px": cy,
                    "sigma_px": sigma_px,
                    "x": x_m,
                    "y": y_m,
                    "sigma_x": sigma_x_m,
                    "sigma_y": sigma_y_m,
                })

            frame_idx += 1

        cap.release()
        return pd.DataFrame(records)
