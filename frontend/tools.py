"""Registro de herramientas (function calling) del agente conversacional.

Cada herramienta opera sobre st.session_state y devuelve un dict serializable
con un campo 'summary' pensado para alimentar al LLM.
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional

import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.pipeline import run_pipeline  # noqa: E402

UPLOAD_DIR = os.path.join(ROOT, "data", "videos", "uploads")
OUTPUT_DIR = os.path.join(ROOT, "data", "output")
DEMO_VIDEO = os.path.join(ROOT, "data", "videos", "movimiento_circular_sintetico.mp4")
DEMO_GT = os.path.join(ROOT, "data", "tracker", "sintetico_ground_truth.csv")


def _exp() -> Dict[str, Any]:
    if (
        "experiment" not in st.session_state
        or not isinstance(st.session_state["experiment"], dict)
    ):
        st.session_state["experiment"] = {
            "video_path": None,
            "pixel_dist": 240.0,
            "real_dist": 0.10,
            "pixel_uncert": 2.0,
            "real_uncert": 0.002,
            "mode": "hsv",
            "color_preset": "red",
            "hsv_lower": None,
            "hsv_upper": None,
            "tracker_path": None,
            "results": None,
            "report": None,
        }
    return st.session_state["experiment"]


def list_available_videos() -> Dict[str, Any]:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    files = [f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith((".mp4", ".avi", ".mov"))]
    return {"videos": files, "count": len(files), "summary": f"Videos disponibles: {files}"}


def set_active_video(filename: str) -> Dict[str, Any]:
    exp = _exp()
    path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(path):
        if os.path.exists(filename):
            path = filename
        else:
            return {"ok": False, "summary": f"No se encontro el video '{filename}'."}
    exp["video_path"] = path
    exp["results"] = None
    try:
        import cv2

        cap = cv2.VideoCapture(path)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        info = f"frames={frames}, fps={fps:.1f}, res={w}x{h}"
    except Exception as e:  # noqa: BLE001
        info = f"(no se pudo leer info: {e})"
    return {"ok": True, "video_path": path, "info": info, "summary": f"Video activo: {os.path.basename(path)} ({info})."}


def get_video_info() -> Dict[str, Any]:
    exp = _exp()
    vp = exp.get("video_path")
    if not vp or not os.path.exists(vp):
        return {"ok": False, "summary": "No hay video activo. Pedí al usuario que suba/seleccione uno."}
    import cv2

    cap = cv2.VideoCapture(vp)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {
        "ok": True,
        "video": os.path.basename(vp),
        "frames": frames,
        "fps": float(fps),
        "width": w,
        "height": h,
        "duration_s": frames / fps if fps > 0 else 0.0,
        "summary": f"Video: {os.path.basename(vp)}, {frames} frames, {fps:.1f} FPS, {w}x{h}, {frames/fps if fps>0 else 0:.1f}s.",
    }


def get_calibration_status() -> Dict[str, Any]:
    exp = _exp()
    pd_ = float(exp.get("pixel_dist", 240.0))
    rd = float(exp.get("real_dist", 0.10))
    scale = pd_ / rd if rd > 0 else 0.0
    p1 = st.session_state.get("calib_p1")
    p2 = st.session_state.get("calib_p2")
    calibrated = p1 is not None and p2 is not None
    return {
        "pixel_dist": pd_,
        "real_dist": rd,
        "scale_px_per_m": scale,
        "p1": p1,
        "p2": p2,
        "calibrated": calibrated,
        "summary": (
            f"Calibracion: pixel_dist={pd_:.1f}px, real_dist={rd:.3f}m, escala={scale:.2f}px/m. "
            f"{'Puntos marcados (listo).' if calibrated else 'Faltan marcar P1/P2.'}"
        ),
    }


def set_calibration_values(pixel_dist: float, real_dist: float) -> Dict[str, Any]:
    exp = _exp()
    exp["pixel_dist"] = float(pixel_dist)
    exp["real_dist"] = float(real_dist)
    st.session_state["calib_pixel_dist"] = float(pixel_dist)
    st.session_state["calib_real_dist"] = float(real_dist)
    return {"ok": True, "summary": f"Calibracion actualizada: {pixel_dist:.1f}px / {real_dist:.3f}m."}


def request_calibration() -> Dict[str, Any]:
    st.session_state["calibration_pending"] = True
    return {
        "ok": True,
        "summary": (
            "Se activo la herramienta de calibracion interactiva. "
            "El usuario debe marcar P1 y P2 sobre un cuadro del video (abajo en la UI). "
            "Cuando ambos puntos esten marcados, la calibracion se completa automaticamente."
        ),
    }


def set_tracking_params(
    mode: str = "hsv",
    color_preset: str = "red",
    hsv_lower: Optional[List[int]] = None,
    hsv_upper: Optional[List[int]] = None,
) -> Dict[str, Any]:
    exp = _exp()
    exp["mode"] = mode
    exp["color_preset"] = color_preset
    exp["hsv_lower"] = hsv_lower
    exp["hsv_upper"] = hsv_upper
    return {"ok": True, "summary": f"Tracking: mode={mode}, color={color_preset}, hsv_lower={hsv_lower}, hsv_upper={hsv_upper}."}


def set_tracker_file(filename: str) -> Dict[str, Any]:
    exp = _exp()
    if filename is None or filename == "" or filename.lower() in ("none", "ninguno", "no"):
        exp["tracker_path"] = None
        return {"ok": True, "summary": "Sin archivo de Tracker (validacion desactivada)."}
    path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(path):
        if os.path.exists(filename):
            path = filename
        else:
            return {"ok": False, "summary": f"No se encontro el archivo '{filename}'."}
    exp["tracker_path"] = path
    return {"ok": True, "summary": f"Archivo Tracker cargado: {os.path.basename(path)}."}


def run_pipeline_tool() -> Dict[str, Any]:
    exp = _exp()
    vp = exp.get("video_path")
    if not vp or not os.path.exists(vp):
        return {"ok": False, "summary": "No hay video activo. Pedí al usuario que suba/seleccione uno antes de procesar."}

    p1 = st.session_state.get("calib_p1")
    p2 = st.session_state.get("calib_p2")
    pixel_dist = exp.get("pixel_dist")
    if p1 is not None and p2 is not None:
        import numpy as np

        calc = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        pixel_dist = calc
        exp["pixel_dist"] = calc
        st.session_state["calib_pixel_dist"] = round(calc, 1)

    try:
        res = run_pipeline(
            video_path=vp,
            output_dir=OUTPUT_DIR,
            pixel_dist=pixel_dist,
            real_dist=float(exp.get("real_dist", 0.10)),
            pixel_uncert=float(exp.get("pixel_uncert", 2.0)),
            real_uncert=float(exp.get("real_uncert", 0.002)),
            mode=exp.get("mode", "hsv"),
            color_preset=exp.get("color_preset", "red"),
            hsv_lower=exp.get("hsv_lower"),
            hsv_upper=exp.get("hsv_upper"),
            tracker_file=exp.get("tracker_path"),
            progress_cb=None,
        )
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "summary": f"Error al procesar el video: {e}"}

    exp["results"] = res
    summary = (
        f"Procesamiento OK. n_detectados={res['n_detected']}/{res['n_frames']}, "
        f"omega={res['omega']:.4f}+-{res['sigma_omega']:.4f} rad/s, R2={res['r_squared']:.6f}, "
        f"R={res['r_mean']:.4f}+-{res['sigma_r']:.4f} m, escala={res['scale']:.2f}px/m, "
        f"perspectiva_valida={res['perspective_valid']} (ratio={res['ellipticity_ratio']:.3f}), "
        f"disc_an={res['disc_an']:.3f} m/s^2 ({res['disc_an_pct']:.2f}%)."
    )
    tc = res.get("tracker_comparison")
    if tc:
        summary += (
            f" Tracker: RMSE_R={tc['radio']['rmse']:.4f}m, RMSE_omega={tc['omega']['rmse']:.4f}rad/s."
        )
    return {"ok": True, "results": _sanitize_results(res), "summary": summary}


def _sanitize_results(res: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in res.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
    return out


def get_results_summary() -> Dict[str, Any]:
    exp = _exp()
    res = exp.get("results")
    if not res:
        return {"ok": False, "summary": "Todavia no hay resultados. Procesá un video primero."}
    tc = res.get("tracker_comparison")
    extra = ""
    if tc:
        extra = (
            f" Tracker: RMSE_R={tc['radio']['rmse']:.4f}m ({tc['radio']['mean_relative_error_pct']:.2f}% err medio), "
            f"RMSE_omega={tc['omega']['rmse']:.4f}rad/s ({tc['omega']['mean_relative_error_pct']:.2f}%)."
        )
    summary = (
        f"omega={res['omega']:.4f}+-{res['sigma_omega']:.4f} rad/s, R2={res['r_squared']:.6f}, "
        f"R={res['r_mean']:.4f}+-{res['sigma_r']:.4f} m, escala={res['scale']:.2f}px/m, "
        f"n={res['n_detected']}/{res['n_frames']}, perspectiva_valida={res['perspective_valid']} "
        f"(ratio={res['ellipticity_ratio']:.3f}), disc_an={res['disc_an']:.3f} ({res['disc_an_pct']:.2f}%).{extra}"
    )
    return {"ok": True, "results": _sanitize_results(res), "summary": summary}


def run_demo_tool() -> Dict[str, Any]:
    exp = _exp()
    try:
        from scripts.generate_synthetic_video import generate_synthetic_circular_video

        generate_synthetic_circular_video(
            output_video_path=DEMO_VIDEO,
            output_csv_path=DEMO_GT,
            duration_sec=6.0,
            fps=30.0,
            radius_meters=0.25,
            omega_rad_s=3.50,
            scale_px_per_m=1200.0,
            noise_std_px=0.8,
        )
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "summary": f"Error generando demo: {e}"}
    exp["video_path"] = DEMO_VIDEO
    exp["tracker_path"] = DEMO_GT
    exp["pixel_dist"] = 120.0
    exp["real_dist"] = 0.10
    st.session_state["calib_pixel_dist"] = 120.0
    st.session_state["calib_real_dist"] = 0.10
    return {"ok": True, "summary": "Demo sintetica generada (R=0.25m, omega=3.50rad/s). Lista para procesar."}


def reset_experiment() -> Dict[str, Any]:
    st.session_state.pop("experiment", None)
    st.session_state["calib_p1"] = None
    st.session_state["calib_p2"] = None
    st.session_state["calib_target"] = "P1"
    st.session_state["calib_pixel_dist"] = 240.0
    st.session_state["calib_real_dist"] = 0.10
    st.session_state["calibration_pending"] = False
    st.session_state["calib_just_completed"] = False
    return {"ok": True, "summary": "Experimento reiniciado."}


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_available_videos",
            "description": "Lista los videos disponibles en la carpeta de uploads.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_active_video",
            "description": "Selecciona un video existente como activo para el analisis.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string", "description": "Nombre del archivo de video."}},
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_video_info",
            "description": "Devuelve metadatos del video activo (frames, fps, resolucion, duracion).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_calibration_status",
            "description": "Devuelve el estado de calibracion (pixel_dist, real_dist, escala, si P1/P2 estan marcados).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_calibration_values",
            "description": "Ajusta manualmente pixel_dist (px) y real_dist (m) de la calibracion.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pixel_dist": {"type": "number"},
                    "real_dist": {"type": "number"},
                },
                "required": ["pixel_dist", "real_dist"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_calibration",
            "description": "Activa la herramienta interactiva de calibracion (2 clicks) en la UI.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_tracking_params",
            "description": "Configura el metodo de tracking (hsv/yolo), color y rangos HSV.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["hsv", "yolo"]},
                    "color_preset": {"type": "string", "enum": ["red", "orange", "green", "blue", "custom"]},
                    "hsv_lower": {"type": "array", "items": {"type": "integer"}},
                    "hsv_upper": {"type": "array", "items": {"type": "integer"}},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_tracker_file",
            "description": "Carga un archivo de Tracker (Linea II) para validacion, o 'none' para desactivar.",
            "parameters": {
                "type": "object",
                "properties": {"filename": {"type": "string"}},
                "required": ["filename"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_pipeline",
            "description": "Ejecuta el pipeline completo de cinematica sobre el video activo con la calibracion y parametros actuales.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_results_summary",
            "description": "Devuelve un resumen de las metricas del ultimo procesamiento.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_demo",
            "description": "Genera y prepara la demo sintetica (movimiento circular) para analizar.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reset_experiment",
            "description": "Reinicia el experimento (video, calibracion, resultados).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

DISPATCH = {
    "list_available_videos": lambda args: list_available_videos(),
    "set_active_video": lambda args: set_active_video(args.get("filename", "")),
    "get_video_info": lambda args: get_video_info(),
    "get_calibration_status": lambda args: get_calibration_status(),
    "set_calibration_values": lambda args: set_calibration_values(args["pixel_dist"], args["real_dist"]),
    "request_calibration": lambda args: request_calibration(),
    "set_tracking_params": lambda args: set_tracking_params(
        args.get("mode", "hsv"),
        args.get("color_preset", "red"),
        args.get("hsv_lower"),
        args.get("hsv_upper"),
    ),
    "set_tracker_file": lambda args: set_tracker_file(args.get("filename", "")),
    "run_pipeline": lambda args: run_pipeline_tool(),
    "get_results_summary": lambda args: get_results_summary(),
    "run_demo": lambda args: run_demo_tool(),
    "reset_experiment": lambda args: reset_experiment(),
}
