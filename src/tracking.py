"""
Módulo de Detección y Seguimiento (Tracking) Offline para Video Pregrabado.
Soporta detección sub-píxel por color/contorno HSV y tracking con YOLO (Ultralytics).
"""

from typing import Tuple, Optional, Dict, Any, List
import os
import cv2
import numpy as np
import pandas as pd


def detect_marker_hsv(
    frame: np.ndarray,
    hsv_lower: np.ndarray,
    hsv_upper: np.ndarray,
    min_area: float = 15.0,
    max_area: float = 50000.0,
) -> Optional[Tuple[float, float, float, float]]:
    """
    Detecta el centroide de una marca de alto contraste en el espacio HSV con precisión sub-píxel.

    Retorna:
        (cx, cy, area, sigma_px) si se detecta un objeto válido, o None si no.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, hsv_lower, hsv_upper)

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

    # Tomar el contorno más grande (o más circular)
    largest_contour = max(valid_contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    m = cv2.moments(largest_contour)

    if m["m00"] == 0:
        return None

    # Centroide con momentos (precisión sub-píxel)
    cx = m["m10"] / m["m00"]
    cy = m["m01"] / m["m00"]

    # Incerteza espacial estimada basada en el radio equivalente del contorno
    # Para un punto bien definido, la incerteza del centroide es aprox 0.5 a 1.5 px
    equiv_radius = np.sqrt(area / np.pi)
    sigma_px = max(1.0, 0.15 * equiv_radius)

    return float(cx), float(cy), float(area), float(sigma_px)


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
        hsv_lower: Tuple[int, int, int] = (15, 120, 120),  # Naranja / amarillo por defecto
        hsv_upper: Tuple[int, int, int] = (35, 255, 255),
        max_frames: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Procesa el video cuadro a cuadro usando detección de color HSV.

        Retorna un DataFrame con columnas:
        [frame, t, x_px, y_px, sigma_px, x, y, sigma_x, sigma_y]
        """
        cap = cv2.VideoCapture(self.video_path)
        records: List[Dict[str, Any]] = []

        lower = np.array(hsv_lower, dtype=np.uint8)
        upper = np.array(hsv_upper, dtype=np.uint8)

        frame_idx = 0
        dt = 1.0 / self.fps

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or (max_frames is not None and frame_idx >= max_frames):
                break

            det = detect_marker_hsv(frame, lower, upper)
            t = frame_idx * dt

            if det is not None:
                cx, cy, area, sigma_px = det
                # Coordenadas en metros (origen en centro de imagen por defecto, ajustable)
                # Notar que invertimos el eje Y para coordenadas cartesianas estándar (arriba positivo)
                x_m = cx / self.scale
                y_m = (self.height - cy) / self.scale

                # Incerteza propagada: sigma_x^2 = (sigma_px / S)^2 + (x_px * sigma_S / S^2)^2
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

        df = pd.DataFrame(records)
        return df

    def process_with_yolo(
        self,
        model_name: str = "yolov8n.pt",
        class_id: Optional[int] = None,
        conf_threshold: float = 0.35,
        max_frames: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Procesa el video utilizando un modelo YOLO de Ultralytics con aceleración GPU (CUDA si está disponible).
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

            # Inferencia con tracking
            results = model.track(
                frame,
                persist=True,
                conf=conf_threshold,
                classes=[class_id] if class_id is not None else None,
                verbose=False,
            )

            t = frame_idx * dt
            if results and len(results[0].boxes) > 0:
                # Seleccionar la caja de mayor confianza o primer track válido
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
