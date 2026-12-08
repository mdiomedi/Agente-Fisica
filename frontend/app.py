"""
Frontend Streamlit - Línea III (Grupo 6).

Interfaz para ejecutar los pipelines de cinemática circular y caída libre:
  - Subir un video filmado y calibrar la escala interactivamente cuadro por cuadro (2 clicks).
  - Configurar parámetros físicos, de visión (HSV / YOLO) y de fuerzas (masa opcional, modelo de contacto, μ y g de referencia).
  - Procesar video, visualizar métricas, diagrama de cuerpo libre y video anotado (H.264), y descargar artefactos.
  - Ejecutar demos sintéticas circular y de caída libre con validación analítica.

Ejecución:
    streamlit run frontend/app.py
"""

import importlib
import importlib.util
import os
import sys
import uuid
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from st_copy import copy_button
from streamlit_image_coordinates import streamlit_image_coordinates

# Asegurar importación de src (raíz del proyecto)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

_SYNC_MODULE_ORDER = (
    "src.assistant_knowledge",
    "src.calibration",
    "src.dynamics",
    "src.kinematics",
    "src.report_contract",
    "src.tracker_comparison",
    "src.tracking",
    "src.visualizer",
    "src.report_generator",
    "src.pipeline",
)


def _sync_runtime_modules() -> None:
    """Recarga los módulos de src en orden topológico si cambiaron en disco."""
    reloaded_any = False
    for mod_name in _SYNC_MODULE_ORDER:
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if not mod_file or not os.path.exists(mod_file):
            continue
        mtime = os.path.getmtime(mod_file)
        needs_reload = getattr(mod, "_loaded_mtime", None) != mtime or (
            reloaded_any and mod_name in ("src.visualizer", "src.report_generator", "src.pipeline")
        )
        if needs_reload:
            mod = importlib.reload(mod)
            setattr(mod, "_loaded_mtime", os.path.getmtime(mod_file))
            reloaded_any = True


_sync_runtime_modules()

from src.calibration import calculate_scale  # noqa: E402
from src.assistant_knowledge import (  # noqa: E402
    knowledge_sources,
    retrieve_knowledge,
)
from src.dynamics import (  # noqa: E402
    G_LOCAL,
    MOTION_TYPES,
    available_contact_models,
    get_motion_spec,
)
from src.pipeline import run_free_fall_pipeline, run_pipeline  # noqa: E402
from src.report_contract import FORCE_METRIC_LABELS, build_report_context  # noqa: E402
from src.report_generator import (  # noqa: E402
    check_ollama_connection,
    generate_chat_response,
    generate_report,
)
from src.tracking import detect_marker_hsv, get_color_mask  # noqa: E402
for _mod_name in _SYNC_MODULE_ORDER:
    _mod = sys.modules.get(_mod_name)
    _mod_file = getattr(_mod, "__file__", None) if _mod is not None else None
    if _mod is not None and _mod_file and os.path.exists(_mod_file) and getattr(_mod, "_loaded_mtime", None) is None:
        setattr(_mod, "_loaded_mtime", os.path.getmtime(_mod_file))

UPLOAD_DIR = os.path.join(ROOT, "data", "videos", "uploads")
OUTPUT_DIR = os.path.join(ROOT, "data", "output")
DEMO_VIDEO = os.path.join(ROOT, "data", "videos", "movimiento_circular_sintetico.mp4")
DEMO_GROUND_TRUTH = os.path.join(ROOT, "data", "tracker", "sintetico_ground_truth.csv")
DEMO_FREE_FALL_VIDEO = os.path.join(ROOT, "data", "videos", "pelota_cayendo_sintetica.mp4")
DEMO_FREE_FALL_GROUND_TRUTH = os.path.join(ROOT, "data", "tracker", "caida_libre_ground_truth.csv")
CHAT_MESSAGES_MAX_HEIGHT = 480
CHAT_TAB_LABEL = "💬 Chat con IA"
HAS_YOLO = importlib.util.find_spec("ultralytics") is not None

st.set_page_config(
    page_title="Agente de Cinemática y Visión - Línea III",
    page_icon="⚪️",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1680px;
        padding: 1.75rem clamp(1.25rem, 3vw, 3rem) 2.5rem;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(56,189,248,.15), rgba(99,102,241,.08) 55%, #111827);
        border: 1px solid rgba(56,189,248,.28);
        border-radius: 16px;
        padding: 1.35rem 1.6rem;
        margin: .25rem 0 1.1rem;
    }
    .hero-title {
        color: #F8FAFC;
        font-size: 1.85rem;
        font-weight: 700;
        line-height: 1.2;
        margin: 0 0 .35rem;
    }
    .hero-subtitle {
        color: #A7B4C7;
        font-size: .96rem;
        margin: 0;
    }
    .stepper {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: .65rem;
        margin: .6rem 0 1.25rem;
    }
    .step-item {
        align-items: center;
        background: rgba(17,24,39,.82);
        border: 1px solid rgba(148,163,184,.18);
        border-radius: 12px;
        color: #94A3B8;
        display: flex;
        font-size: .86rem;
        gap: .55rem;
        min-height: 48px;
        padding: .55rem .8rem;
    }
    .step-item.active {
        background: rgba(56,189,248,.12);
        border-color: rgba(56,189,248,.65);
        color: #F8FAFC;
        font-weight: 600;
    }
    .step-item.done {
        background: rgba(34,197,94,.10);
        border-color: rgba(34,197,94,.42);
        color: #DCFCE7;
    }
    .step-num {
        align-items: center;
        background: rgba(148,163,184,.18);
        border-radius: 50%;
        color: #CBD5E1;
        display: inline-flex;
        flex: 0 0 24px;
        font-size: .78rem;
        font-weight: 700;
        height: 24px;
        justify-content: center;
        width: 24px;
    }
    .step-item.active .step-num {
        background: #38BDF8;
        color: #0B1120;
    }
    .step-item.done .step-num {
        background: #22C55E;
        color: #052E16;
    }
    .meta-strip {
        display: flex;
        flex-wrap: wrap;
        gap: .5rem;
        margin: .6rem 0 1rem;
    }
    .meta-chip {
        background: rgba(30,41,59,.85);
        border: 1px solid rgba(148,163,184,.2);
        border-radius: 999px;
        color: #CBD5E1;
        font-size: .82rem;
        padding: .3rem .75rem;
    }
    .meta-chip b { color: #F8FAFC; }
    .status-pill {
        border: 1px solid transparent;
        border-radius: 10px;
        font-size: .9rem;
        margin: .55rem 0 1rem;
        padding: .7rem .9rem;
    }
    .status-info {
        background: rgba(56,189,248,.10);
        border-color: rgba(56,189,248,.34);
        color: #BAE6FD;
    }
    div[data-testid="stMetric"] {
        background: rgba(17,24,39,.72);
        border: 1px solid rgba(148,163,184,.18);
        border-radius: 12px;
        padding: .8rem .95rem;
    }
    [data-testid="stMain"] [data-testid="stFileUploader"],
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] {
        width: 100% !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] {
        align-items: center !important;
        background: rgba(17,24,39,.72) !important;
        border: 2px dashed rgba(56,189,248,.52) !important;
        border-radius: 16px !important;
        box-sizing: border-box !important;
        display: flex !important;
        flex-direction: column !important;
        gap: .9rem !important;
        justify-content: center !important;
        min-height: 240px !important;
        padding: 2.5rem 2rem !important;
        text-align: center !important;
        transition: border-color .2s ease, background-color .2s ease !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"] > div {
        align-items: center !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: center !important;
        margin: 0 !important;
        text-align: center !important;
    }
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"]:hover,
    [data-testid="stMain"] [data-testid="stFileUploaderDropzone"]:focus-within {
        background: rgba(56,189,248,.12) !important;
        border-color: #38BDF8 !important;
    }
    button[data-baseweb="tab"] {
        font-weight: 600;
        padding: .55rem .9rem;
    }
    @media (max-width: 900px) {
        .stepper { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .hero-title { font-size: 1.5rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Inicialización de Session State (sin colisión de widgets)
# --------------------------------------------------------------------------- #
if "calib_pixel_dist" not in st.session_state:
    st.session_state["calib_pixel_dist"] = 240.0
if "calib_real_dist" not in st.session_state:
    st.session_state["calib_real_dist"] = 0.10  # 10 cm por defecto (cartel de laboratorio)
if "calib_p1" not in st.session_state:
    st.session_state["calib_p1"] = None
if "calib_p2" not in st.session_state:
    st.session_state["calib_p2"] = None
if "calib_target" not in st.session_state:
    st.session_state["calib_target"] = "P1"
if "calib_frame_idx" not in st.session_state:
    st.session_state["calib_frame_idx"] = 0
if "last_click_ts" not in st.session_state:
    st.session_state["last_click_ts"] = None
if "pipeline_results" not in st.session_state:
    st.session_state["pipeline_results"] = None
if "demo_results" not in st.session_state:
    st.session_state["demo_results"] = None
if "assistant_chat" not in st.session_state:
    st.session_state["assistant_chat"] = []
if "assistant_chat_pending" not in st.session_state:
    st.session_state["assistant_chat_pending"] = None
if "_chat_use_measurement_saved" not in st.session_state:
    st.session_state["_chat_use_measurement_saved"] = False
if "_chat_use_measurement_user_set" not in st.session_state:
    st.session_state["_chat_use_measurement_user_set"] = False
if "assistant_chat_use_measurement" not in st.session_state:
    st.session_state["assistant_chat_use_measurement"] = False
if "_manual_calibration_saved" not in st.session_state:
    st.session_state["_manual_calibration_saved"] = False
if "manual_calibration" not in st.session_state:
    st.session_state["manual_calibration"] = bool(
        st.session_state["_manual_calibration_saved"]
    )
if "active_video_name" not in st.session_state:
    st.session_state["active_video_name"] = None
if "ui_color_preset" not in st.session_state:
    st.session_state["ui_color_preset"] = "red"
if "_pending_color_update" in st.session_state:
    pending_color = st.session_state.pop("_pending_color_update")
    st.session_state["ui_color_preset"] = pending_color["color_preset"]
    st.session_state["hsv_h_lo"] = pending_color["hsv_lower"][0]
    st.session_state["hsv_s_lo"] = pending_color["hsv_lower"][1]
    st.session_state["hsv_v_lo"] = pending_color["hsv_lower"][2]
    st.session_state["hsv_h_hi"] = pending_color["hsv_upper"][0]
    st.session_state["hsv_s_hi"] = pending_color["hsv_upper"][1]
    st.session_state["hsv_v_hi"] = pending_color["hsv_upper"][2]
    st.session_state["color_pick_info"] = pending_color["info"]
if st.session_state.pop("_pending_calibration_reset", False):
    st.session_state["_manual_calibration_saved"] = False
    st.session_state["manual_calibration"] = False
    st.session_state["manual_calib_pixel_dist"] = 240.0
    st.session_state["manual_calib_real_dist"] = 0.10
    st.session_state["calib_pixel_dist"] = 240.0
    st.session_state["calib_real_dist"] = 0.10


# --------------------------------------------------------------------------- #
# Utilidades de render
# --------------------------------------------------------------------------- #
def render_stepper(has_video: bool, is_calibrated: bool, has_results: bool) -> None:
    """Muestra el progreso de carga, calibración, procesamiento y resultados."""
    steps = [
        ("done" if has_video else "active", "✓" if has_video else "1", "Cargar video"),
        (
            "done" if is_calibrated else ("active" if has_video else "pending"),
            "✓" if is_calibrated else "2",
            "Calibrar escala",
        ),
        (
            "done" if has_results else ("active" if is_calibrated else "pending"),
            "✓" if has_results else "3",
            "Procesar",
        ),
        ("done" if has_results else "pending", "✓" if has_results else "4", "Resultados"),
    ]
    items = "".join(
        f'<div class="step-item {state}"><span class="step-num">{number}</span>'
        f"<span>{label}</span></div>"
        for state, number, label in steps
    )
    st.markdown(f'<div class="stepper">{items}</div>', unsafe_allow_html=True)


def _move_calibration_frame(offset: int, max_frame: int) -> None:
    current = int(st.session_state.get("calib_frame_slider", 0))
    st.session_state["calib_frame_slider"] = max(0, min(max_frame, current + offset))


def _sync_last_click_ts() -> None:
    """Conserva el último timestamp del canvas para no reprocesar clics cacheados tras limpiar P1/P2."""
    canvas_value = st.session_state.get("calib_click_canvas")
    if isinstance(canvas_value, dict) and "unix_time" in canvas_value:
        st.session_state["last_click_ts"] = canvas_value["unix_time"]


def _clear_calibration_points(reset_distance: bool = True) -> None:
    st.session_state["calib_p1"] = None
    st.session_state["calib_p2"] = None
    st.session_state["calib_target"] = "P1"
    _sync_last_click_ts()
    if reset_distance:
        st.session_state["calib_pixel_dist"] = 240.0
        st.session_state["calib_real_dist"] = 0.10


def _reset_calibration_for_mode_change() -> None:
    manual_calibration = bool(st.session_state.get("manual_calibration"))
    st.session_state["_manual_calibration_saved"] = manual_calibration
    _clear_calibration_points(reset_distance=not manual_calibration)


def _render_video_action_bar(
    active_video_path: str,
    is_calibrated: bool,
    has_results: bool,
    disabled_yolo: bool,
    position: str = "canvas",
) -> None:
    """Botón principal de procesamiento a ancho completo debajo del cuadro de calibración."""
    def _run_process() -> None:
        tracker_path = save_tracker_file()
        try:
            res = run_with_progress(**base_kwargs(active_video_path, tracker_path))
        except Exception as exc:  # noqa: BLE001
            st.error(f"No se pudo procesar el video: {exc}")
        else:
            _clear_result_report(st.session_state.get("pipeline_results"))
            res["analysis_id"] = uuid.uuid4().hex
            _clear_result_report(res)
            st.session_state["pipeline_results"] = res
            st.rerun()

    if has_results:
        c_proc, c_clean = st.columns([3, 1])
        with c_proc:
            if st.button(
                "🚀 Procesar video",
                type="primary",
                width="stretch",
                disabled=(not is_calibrated) or disabled_yolo,
                key=f"process_video_{position}",
            ):
                _run_process()
        with c_clean:
            if st.button(
                "🗑️ Limpiar resultados",
                width="stretch",
                key=f"clear_results_{position}",
            ):
                _clear_result_report(st.session_state.get("pipeline_results"))
                st.session_state["pipeline_results"] = None
                st.rerun()
    else:
        if st.button(
            "🚀 Procesar video",
            type="primary",
            width="stretch",
            disabled=(not is_calibrated) or disabled_yolo,
            key=f"process_video_{position}",
        ):
            _run_process()

    if not is_calibrated:
        st.info(
            "Completá la escala con dos clics o activá la calibración manual "
            "en la barra lateral para habilitar el procesamiento."
        )


def build_hsv_preview(
    frame_bgr: np.ndarray,
    color_preset: str,
    hsv_lower: Optional[Tuple[int, int, int]],
    hsv_upper: Optional[Tuple[int, int, int]],
) -> Tuple[np.ndarray, Optional[Tuple[float, float, float, float]]]:
    """Renderiza la máscara HSV y el centroide para verificar el tracking."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array(hsv_lower, dtype=np.uint8) if hsv_lower is not None else None
    upper = np.array(hsv_upper, dtype=np.uint8) if hsv_upper is not None else None
    preset = None if color_preset == "custom" else color_preset
    mask = get_color_mask(hsv, color_preset=preset, hsv_lower=lower, hsv_upper=upper)
    detection = detect_marker_hsv(
        frame_bgr,
        hsv_lower=lower,
        hsv_upper=upper,
        color_preset=preset,
    )
    preview = (frame_bgr.astype(np.float32) * 0.35).astype(np.uint8)
    preview[mask > 0] = (248, 189, 56)
    if detection is not None:
        cx, cy, area, _ = detection
        center = (int(round(cx)), int(round(cy)))
        radius = max(10, int(round(np.sqrt(area / np.pi))) + 4)
        cv2.circle(preview, center, radius, (80, 255, 120), 2)
        cv2.drawMarker(preview, center, (80, 255, 120), cv2.MARKER_CROSS, 18, 2)
    return cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), detection


def _format_force_value(metric: Dict[str, Any]) -> str:
    """Formatea valor ± incerteza con unidad, sin recalcular nada."""
    value = float(metric.get("value", 0.0))
    uncertainty = metric.get("uncertainty")
    unit = str(metric.get("unit", "")).strip()
    if uncertainty is not None:
        text = f"({value:.4g} ± {float(uncertainty):.4g})"
    else:
        text = f"{value:.4g}"
    return f"{text} {unit}".strip() if unit else text


def _measurement_id(source: str, result: Dict[str, Any]) -> str:
    analysis_id = result.get("analysis_id")
    if analysis_id:
        return f"{source}:{analysis_id}"
    reference = (
        result.get("dashboard_path")
        or result.get("video_path")
        or "medicion"
    )
    return f"{source}:{os.path.basename(str(reference))}"


def _report_state_key(result: Dict[str, Any]) -> str:
    analysis_id = result.get("analysis_id")
    if analysis_id:
        return f"report_{analysis_id}"
    reference = result.get("dashboard_path") or result.get("video_path") or "medicion"
    return f"report_{os.path.basename(str(reference))}"


def _clear_result_report(result: Any) -> None:
    if isinstance(result, dict):
        st.session_state.pop(_report_state_key(result), None)


def _available_measurements() -> list[tuple[str, str, Dict[str, Any]]]:
    measurements = []
    pipeline_result = st.session_state.get("pipeline_results")
    if isinstance(pipeline_result, dict):
        video_path = pipeline_result.get("video_path")
        label = (
            f"Video: {os.path.basename(str(video_path))}"
            if video_path
            else "Video subido"
        )
        measurements.append((
            label,
            _measurement_id("video", pipeline_result),
            pipeline_result,
        ))
    demo_result = st.session_state.get("demo_results")
    if isinstance(demo_result, dict):
        label = (
            "Demo de caída libre"
            if demo_result.get("motion_type") == "caida_libre"
            else "Demo circular"
        )
        measurements.append((
            label,
            _measurement_id("demo", demo_result),
            demo_result,
        ))
    return measurements


def _open_chat_for_measurement(label: str) -> None:
    st.session_state["_chat_use_measurement_saved"] = True
    st.session_state["_chat_use_measurement_user_set"] = True
    st.session_state["_chat_measurement_label_saved"] = label


def _chat_history(
    mode: str,
    measurement_id: Optional[str] = None,
) -> list[Dict[str, Any]]:
    history = []
    for message in st.session_state.get("assistant_chat", []):
        if not isinstance(message, dict):
            continue
        if message.get("mode") != mode:
            continue
        if mode == "measurement" and message.get("measurement_id") != measurement_id:
            continue
        role = message.get("role")
        content = message.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            history.append(message)
    return history


def _visible_chat_messages() -> list[Dict[str, Any]]:
    """Devuelve todo el historial visible del chat sin ocultar mensajes al cambiar de modo o medición."""
    messages = []
    for message in st.session_state.get("assistant_chat", []):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            messages.append(message)
    return messages


def _on_chat_use_measurement_change() -> None:
    selected = bool(st.session_state.get("assistant_chat_use_measurement", False))
    st.session_state["_chat_use_measurement_saved"] = selected
    st.session_state["_chat_use_measurement_user_set"] = True


def _append_chat_message(
    role: str,
    content: str,
    mode: str,
    measurement_id: Optional[str] = None,
    measurement_label: Optional[str] = None,
    sources: Optional[tuple[str, ...]] = None,
) -> None:
    message: Dict[str, Any] = {
        "role": role,
        "content": content,
        "mode": mode,
    }
    if measurement_id is not None:
        message["measurement_id"] = measurement_id
    if measurement_label is not None:
        message["measurement_label"] = measurement_label
    if sources:
        message["sources"] = list(sources)
    st.session_state["assistant_chat"].append(message)


@st.cache_data(ttl=30, show_spinner=False)
def _ollama_status() -> Dict[str, Any]:
    return check_ollama_connection(timeout_seconds=1.5)


def render_assistant_chat() -> None:
    """Muestra un chat general que puede usar la medición procesada."""
    st.subheader("💬 Asistente de física")
    st.caption(
        "Consultá conceptos de física, el funcionamiento del agente o la "
        "medición procesada."
    )
    if st.button(
        "Limpiar chat",
        key="assistant_chat_clear",
        icon=":material/delete:",
        width="stretch",
    ):
        st.session_state["assistant_chat"] = []
        st.session_state["assistant_chat_pending"] = None
        st.rerun()

    measurements = _available_measurements()
    has_measurement = bool(measurements)
    if has_measurement:
        if not st.session_state.get("_chat_use_measurement_user_set", False):
            st.session_state["_chat_use_measurement_saved"] = True
        st.session_state["assistant_chat_use_measurement"] = bool(
            st.session_state.get("_chat_use_measurement_saved", True)
        )
    else:
        st.session_state["assistant_chat_use_measurement"] = False

    use_measurement = st.toggle(
        "Contexto de medición",
        disabled=not has_measurement,
        key="assistant_chat_use_measurement",
        on_change=_on_chat_use_measurement_change,
        help=(
            "Si está activo, el chat responde con los datos verificables de la "
            "medición. Si está desactivado, responde en modo general."
        ),
    )

    mode = "measurement" if use_measurement and has_measurement else "general"
    measurement_id = None
    measurement_label = None

    if mode == "measurement":
        if len(measurements) == 1:
            measurement_label, measurement_id, _ = measurements[0]
        else:
            labels = [item[0] for item in measurements]
            saved_label = st.session_state.get("_chat_measurement_label_saved")
            if (
                "assistant_chat_measurement" not in st.session_state
                and saved_label in labels
            ):
                st.session_state["assistant_chat_measurement"] = saved_label
            elif st.session_state.get("assistant_chat_measurement") not in labels:
                st.session_state["assistant_chat_measurement"] = labels[0]
            selected_label = st.selectbox(
                "Medición activa",
                options=labels,
                key="assistant_chat_measurement",
            )
            st.session_state["_chat_measurement_label_saved"] = selected_label
            measurement_label, measurement_id, _ = measurements[
                labels.index(selected_label)
            ]
        st.caption(f"Contexto activo: **{measurement_label}**")
    else:
        st.caption("Contexto activo: **general** · física y funcionamiento del agente")

    try:
        status = _ollama_status()
        models = status.get("models", [])
        model_text = ", ".join(models) if models else "ninguno detectado"
        st.caption(f"Ollama disponible · modelos: {model_text}")
    except Exception:
        st.caption(
            "Ollama no disponible. Iniciá `ollama serve` y descargá "
            "`llama3.2:3b` para usar el chat."
        )

    st.markdown(
        f"""
        <style>
        div.st-key-assistant_chat_messages {{
            max-height: {CHAT_MESSAGES_MAX_HEIGHT}px;
            overflow-y: auto;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    chat_area = st.container(key="assistant_chat_messages", border=False)
    with chat_area:
        messages = _visible_chat_messages()
        pending = st.session_state.get("assistant_chat_pending")
        if not messages and not isinstance(pending, dict):
            st.caption("Todavía no hay mensajes. Hacé una pregunta abajo.")

        for index, message in enumerate(messages):
            if not isinstance(message, dict):
                continue
            message_role = message.get("role", "assistant")
            content = str(message.get("content", ""))
            with st.chat_message(message_role):
                st.markdown(content)
                meta_col, copy_col = st.columns([8, 1])
                with meta_col:
                    message_mode = message.get("mode", "general")
                    if message_mode == "measurement":
                        label = message.get("measurement_label")
                        st.caption(
                            f"Modo: medición · {label}"
                            if label
                            else "Modo: medición"
                        )
                    else:
                        st.caption("Modo: general")
                    if message.get("sources"):
                        st.caption("Fuentes: " + ", ".join(message["sources"]))
                if message_role == "assistant":
                    with copy_col:
                        copy_button(
                            content,
                            icon="st",
                            tooltip="Copiar respuesta",
                            copied_label="Copiado",
                            key=f"assistant_chat_copy_{index}",
                        )

        if isinstance(pending, dict):
            pending_mode = pending.get("mode", "general")
            pending_measurement_id = pending.get("measurement_id")
            pending_measurement_label = pending.get("measurement_label")
            pending_result = next(
                (
                    result
                    for _, identifier, result in measurements
                    if identifier == pending_measurement_id
                ),
                None,
            )
            history = _chat_history(pending_mode, pending_measurement_id)
            if (
                history
                and history[-1].get("role") == "user"
                and history[-1].get("content") == pending.get("question")
            ):
                history = history[:-1]

            with st.chat_message("assistant"):
                with st.spinner("Consultando el modelo local..."):
                    try:
                        pending_context = (
                            build_report_context(pending_result)
                            if pending_mode == "measurement"
                            and isinstance(pending_result, dict)
                            else None
                        )
                        question = str(pending.get("question", ""))
                        answer = generate_chat_response(
                            pending_context,
                            question,
                            history=history,
                            mode=pending_mode,
                        )
                        sources = (
                            knowledge_sources(retrieve_knowledge(question, top_k=4))
                            if pending_mode == "general"
                            else ()
                        )
                        _append_chat_message(
                            "assistant",
                            answer,
                            pending_mode,
                            measurement_id=pending_measurement_id,
                            measurement_label=pending_measurement_label,
                            sources=sources,
                        )
                        st.markdown(answer)
                        if sources:
                            st.caption("Fuentes: " + ", ".join(sources))
                    except Exception as exc:  # noqa: BLE001
                        error_text = f"No se pudo consultar el modelo local: {exc}"
                        _append_chat_message(
                            "assistant",
                            error_text,
                            pending_mode,
                            measurement_id=pending_measurement_id,
                            measurement_label=pending_measurement_label,
                        )
                        st.error(error_text)

            st.session_state["assistant_chat_pending"] = None
            st.rerun()

    chat_question = st.chat_input(
        "Preguntá sobre física, el agente o la medición...",
        key="assistant_chat_input",
    )
    if chat_question:
        _append_chat_message(
            "user",
            chat_question,
            mode,
            measurement_id=measurement_id,
            measurement_label=measurement_label,
        )
        st.session_state["assistant_chat_pending"] = {
            "question": chat_question,
            "mode": mode,
            "measurement_id": measurement_id,
            "measurement_label": measurement_label,
        }
        st.rerun()


def render_force_results(res: Dict[str, Any]) -> None:
    """Muestra resultante, fuerzas inferidas, limitaciones y diagrama."""
    metrics = res.get("force_metrics")
    if not isinstance(metrics, dict) or not metrics:
        return

    motion_type = str(res.get("motion_type", "movimiento"))
    contact_model = str(res.get("contact_model", "generico"))
    mass = res.get("mass_kg")
    unit = "N" if mass is not None else "N/kg"
    spec = MOTION_TYPES.get(motion_type)
    motion_label = spec["label"] if spec else motion_type.replace("_", " ")
    mass_text = f"{float(mass):.4g} kg" if mass is not None else "no provista"

    st.subheader("Análisis de fuerzas")
    st.caption(
        f"{motion_label} · modelo de contacto: **{contact_model}** · "
        f"masa: **{mass_text}** · unidades: **{unit}**"
    )
    mu = res.get("mu")
    if mu is not None:
        st.caption(f"Coeficiente μ supuesto por el usuario (no medido): **{float(mu):.3g}**.")
    st.caption(
        "La resultante proviene de la aceleración medida; el resto de las "
        "fuerzas son inferidas del modelo de contacto declarado."
    )

    ordered = [name for name in FORCE_METRIC_LABELS if name in metrics]
    ordered += [name for name in metrics if name not in ordered]

    primary = (
        "f_neta",
        "f_peso",
        "f_restriccion",
        "f_tension",
        "f_normal_contacto",
        "f_friccion_requerida",
        "margen_friccion",
        "f_arrastre",
    )
    cards = [name for name in primary if name in metrics][:4]
    if cards:
        columns = st.columns(len(cards))
        for column, name in zip(columns, cards):
            metric = metrics[name]
            delta = None
            if metric.get("uncertainty") is not None:
                delta = f"± {float(metric['uncertainty']):.3g}"
            value_text = f"{float(metric['value']):.4g} {metric.get('unit', '')}".strip()
            column.metric(FORCE_METRIC_LABELS.get(name, name), value_text, delta)

    with st.expander("Todas las magnitudes calculadas", expanded=True):
        lines = ["| Magnitud | Resultado |", "| --- | --- |"]
        for name in ordered:
            lines.append(
                f"| {FORCE_METRIC_LABELS.get(name, name)} | "
                f"{_format_force_value(metrics[name])} |"
            )
        st.markdown("\n".join(lines))

    notes = res.get("force_limitations")
    if notes:
        with st.expander("Limitaciones del modelo de fuerzas"):
            for note in notes:
                st.write(f"- {note}")

    diagram_path = res.get("force_diagram_path")
    if diagram_path and os.path.exists(diagram_path):
        st.markdown("##### 📐 Diagrama de cuerpo libre")
        st.image(diagram_path, width="stretch")
        with open(diagram_path, "rb") as diagram_file:
            st.download_button(
                label="⬇️ Descargar diagrama de fuerzas (.png)",
                data=diagram_file.read(),
                file_name=os.path.basename(diagram_path),
                mime="image/png",
                key=f"dl_dlf_{os.path.basename(diagram_path)}",
            )


def _render_dashboard_artifacts(res: Dict[str, Any]) -> None:
    """Muestra los gráficos cinemáticos y dinámicos por separado o en dashboard."""
    res_id = _report_state_key(res)
    panels = [
        panel
        for panel in (res.get("dashboard_panels") or [])
        if isinstance(panel, dict)
        and panel.get("path")
        and os.path.exists(str(panel["path"]))
    ]
    dash_path = res.get("dashboard_path")
    has_combined = bool(dash_path and os.path.exists(dash_path))

    if panels:
        st.markdown("##### 📊 Gráficos del análisis")
        mode_options = ["separated", "single"] + (["combined"] if has_combined else [])
        view_mode = st.radio(
            "Modo de visualización",
            options=mode_options,
            format_func=lambda opt: {
                "separated": "Separados (uno abajo del otro)",
                "single": "Selector individual",
                "combined": "Dashboard combinado",
            }[opt],
            horizontal=True,
            key=f"chart_view_{res_id}",
        )

        if view_mode == "separated":
            for panel in panels:
                with st.container(border=True):
                    st.markdown(f"**{panel['title']}**")
                    st.image(panel["path"], width="stretch")
                    with open(panel["path"], "rb") as panel_file:
                        st.download_button(
                            "⬇️ Descargar gráfico (.png)",
                            data=panel_file.read(),
                            file_name=os.path.basename(panel["path"]),
                            mime="image/png",
                            key=f"dl_panel_{res_id}_{panel.get('index', panel['title'])}",
                        )
        elif view_mode == "single":
            titles = [str(panel["title"]) for panel in panels]
            selected_title = st.selectbox(
                "Elegí el gráfico a inspeccionar",
                options=titles,
                index=0,
                key=f"chart_select_{res_id}",
            )
            selected_panel = next(
                (panel for panel in panels if str(panel["title"]) == selected_title),
                panels[0],
            )
            with st.container(border=True):
                st.markdown(f"**{selected_panel['title']}**")
                st.image(selected_panel["path"], width="stretch")
                with open(selected_panel["path"], "rb") as panel_file:
                    st.download_button(
                        "⬇️ Descargar gráfico (.png)",
                        data=panel_file.read(),
                        file_name=os.path.basename(selected_panel["path"]),
                        mime="image/png",
                        key=f"dl_single_panel_{res_id}_{selected_panel.get('index', 'sel')}",
                    )
        elif has_combined:
            st.image(dash_path, width="stretch")

        if has_combined:
            with open(dash_path, "rb") as dashboard_file:
                st.download_button(
                    "⬇️ Descargar dashboard completo (.png)",
                    data=dashboard_file.read(),
                    file_name=os.path.basename(dash_path),
                    mime="image/png",
                    key=f"dl_dash_{res_id}_{os.path.basename(dash_path)}",
                )
        return

    if has_combined:
        st.info(
            "Esta medición todavía usa solo la imagen combinada previa. "
            "Volvé a presionar el botón de procesar/ejecutar para ver todos los gráficos separados uno abajo del otro."
        )
        st.markdown("##### 📊 Dashboard cinemático")
        st.image(dash_path, width="stretch")
        with open(dash_path, "rb") as dashboard_file:
            st.download_button(
                "⬇️ Descargar dashboard (.png)",
                data=dashboard_file.read(),
                file_name=os.path.basename(dash_path),
                mime="image/png",
                key=f"dl_dash_{res_id}_{os.path.basename(dash_path)}",
            )
    else:
        st.warning("El dashboard gráfico no está disponible.")


def render_results(res: Dict[str, Any]) -> None:
    """Muestra resultados cinemáticos y físicos en secciones compactas."""
    st.success("✓ Procesamiento completado con éxito.")
    measurement_label = next(
        (
            label
            for label, _, result in _available_measurements()
            if result is res
        ),
        None,
    )
    if measurement_label:
        st.button(
            "💬 Preguntar sobre esta medición",
            key="ask_about_current_measurement",
            on_click=_open_chat_for_measurement,
            args=(measurement_label,),
            help="Abre el chat con esta medición seleccionada como contexto.",
        )
    metrics_tab, artifacts_tab, tracker_tab, forces_tab, report_tab = st.tabs(
        ["📊 Métricas", "🎬 Artefactos", "📋 Tracker", "⚖️ Fuerzas", "📝 Informe"],
        on_change="rerun",
        key=f"results_tabs_{_report_state_key(res)}",
    )

    if metrics_tab.open:
        st.subheader("Resultados cinemáticos principales")
        if res.get("motion_type") == "caida_libre":
            with st.container(border=True):
                st.markdown("##### 📐 Coordenadas Cartesianas `(x, y)` · MRUV vertical")
                st.caption("Ejes fijos de laboratorio: y(t) = y₀ + v₀·t − ½·g·t².")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("g experimental", f"{res['g']:.4f} m/s²", f"± {res['sigma_g']:.4f} m/s²")
                c2.metric("Aceleración vertical aᵧ", f"{-res['g']:.4f} m/s²", f"± {res['sigma_g']:.4f} m/s²")
                c3.metric("R² de y(t)", f"{res['r_squared']:.6f}")
                c4.metric("y₀ ajustado", f"{res['y_0']:.4f} m", f"± {res['sigma_y_0']:.4f} m")

                c5, c6, c7, c8 = st.columns(4)
                c5.metric("v₀ ajustado", f"{res['v_0']:.4f} m/s", f"± {res['sigma_v_0']:.4f} m/s")
                c6.metric("Δg vs. referencia", f"{res['discrepancy_g']:.4f} m/s²")
                c7.metric("z-score vs. g ref.", f"{res['z_score_g']:.2f}")
                c8.metric("Puntos detectados", f"{res['n_detected']}/{res['n_frames']}")
                st.caption(
                    f"RMSE de residuos: {res['rmse_residuals']:.4f} m · "
                    f"escala: {res['scale']:.2f} ± {res['sigma_scale']:.2f} px/m · "
                    f"altura mínima: {res['min_height_m']:.2f} m · "
                    f"g ref.: {res['g_ref_m_s2']:.5f} m/s²"
                )
                if float(res["r_squared"]) >= 0.99:
                    st.success(
                        f"Constancia: aceleración constante aᵧ ≈ {-float(res['g']):.3f} m/s² "
                        f"(MRUV vertical, R² = {float(res['r_squared']):.5f})."
                    )
                else:
                    st.info(
                        f"Constancia: revisar constancia de aᵧ "
                        f"(R² = {float(res['r_squared']):.4f} < 0.99; posible arrastre o ruido)."
                    )
            if abs(float(res["z_score_g"])) <= 2.0:
                st.info("|z| ≤ 2: g experimental compatible con la referencia dentro de 2σ.")
            else:
                st.warning("|z| > 2: revisar calibración y seguimiento; la diferencia supera 2σ.")
        else:
            kin_vec = res.get("kinematic_vectors") if isinstance(res.get("kinematic_vectors"), dict) else {}
            intrinsic = kin_vec.get("intrinsic") if isinstance(kin_vec.get("intrinsic"), dict) else {}
            basis = kin_vec.get("basis") if isinstance(kin_vec.get("basis"), dict) else {}
            acc_summary = (
                res.get("acceleration_summary")
                if isinstance(res.get("acceleration_summary"), dict)
                else {}
            )
            rep_frame = kin_vec.get("frame", kin_vec.get("frame_index"))

            alpha_val = res.get("alpha", acc_summary.get("alpha_fit", kin_vec.get("alpha")))
            sigma_alpha_val = res.get("sigma_alpha", acc_summary.get("sigma_alpha_fit"))
            polar_constancy = acc_summary.get("polar_constancy")
            intrinsic_constancy = acc_summary.get("intrinsic_constancy")

            with st.container(border=True):
                st.markdown("##### 🧭 Coordenadas Polares `(r, θ)`")
                st.caption(
                    "Referidas al centro de giro `(x_c, y_c)`: describen el radio medio `R`, "
                    "la velocidad angular `ω = dθ/dt` y las aceleraciones polar radial `aᵣ` y angular `α = dω/dt`."
                )
                p1, p2, p3 = st.columns(3)
                p1.metric("Velocidad angular ω", f"{res['omega']:.4f} rad/s", f"± {res['sigma_omega']:.4f} rad/s")
                if alpha_val is not None:
                    alpha_delta = (
                        f"± {float(sigma_alpha_val):.4f} rad/s²"
                        if sigma_alpha_val is not None
                        else None
                    )
                    p2.metric("Aceleración angular α", f"{float(alpha_val):.4f} rad/s²", alpha_delta)
                else:
                    p2.metric("Aceleración angular α", "—")
                p3.metric("Radio medio R", f"{res['r_mean']:.4f} m", f"± {res['sigma_r']:.4f} m")

                p4, p5 = st.columns(2)
                p4.metric("Aceleración radial aᵣ (−ω²·R)", f"{-float(res['a_n_cinematica']):.3f} m/s²")
                p5.metric("Ajuste polar θ(t) · R²", f"{res['r_squared']:.6f}")

                polar_parts = [f"Centro polar: `(x_c, y_c) = ({res['xc']:.3f}, {res['yc']:.3f}) m`"]
                if "theta" in kin_vec:
                    polar_parts.append(f"`θ = {float(kin_vec['theta']):.3f} rad`")
                if rep_frame is not None and "theta" in kin_vec:
                    polar_parts.append(f"(cuadro rep. #{rep_frame})")
                st.caption(" · ".join(polar_parts))

                if polar_constancy == "mcu":
                    st.success(
                        "Constancia (polares): α ≈ 0 rad/s² (constante) → velocidad angular ω constante (MCU)."
                    )
                elif polar_constancy == "mcuv" and alpha_val is not None:
                    r2_mcuv = acc_summary.get("r_squared_mcuv", res.get("r_squared_mcuv"))
                    r2_txt = f" · R² = {float(r2_mcuv):.4f}" if r2_mcuv is not None else ""
                    st.success(
                        f"Constancia (polares): aceleración angular α ≈ {float(alpha_val):.3f} rad/s² constante "
                        f"(MCUV{r2_txt})."
                    )
                elif polar_constancy == "variable":
                    st.info(
                        "Constancia (polares): aceleración angular α variable (ni ω ni α son constantes en este tramo)."
                    )

            with st.container(border=True):
                st.markdown("##### 📐 Coordenadas Intrínsecas `(t̂, n̂)`")
                st.caption(
                    "Base móvil local sobre la trayectoria: `t̂` es tangente al desplazamiento y "
                    "`n̂` apunta en dirección normal centrípeta hacia el centro (`a = aₜ·t̂ + aₙ·n̂`)."
                )
                a_t_val = res.get("a_tangencial_medio")
                sigma_at_val = res.get("sigma_a_tangencial")
                a_total_val = res.get("a_total_medio")
                sigma_a_total_val = res.get("sigma_a_total")
                if a_total_val is None:
                    a_total_val = float(np.hypot(float(res["a_n_derivada"]), float(a_t_val or 0.0)))

                i1, i2, i3 = st.columns(3)
                i1.metric("aₙ normal (en n̂)", f"{res['a_n_derivada']:.3f} m/s²")
                if a_t_val is not None:
                    i2.metric(
                        "aₜ tangencial (en t̂)",
                        f"{float(a_t_val):.3f} m/s²",
                        f"± {float(sigma_at_val):.3f} m/s²" if sigma_at_val is not None else None,
                    )
                else:
                    i2.metric("aₜ tangencial (en t̂)", "—")
                i3.metric(
                    "Aceleración total |a|",
                    f"{float(a_total_val):.3f} m/s²",
                    f"± {float(sigma_a_total_val):.3f} m/s²" if sigma_a_total_val is not None else None,
                )

                i4, i5, i6 = st.columns(3)
                i4.metric("aₙ cinemática (ω²·R)", f"{res['a_n_cinematica']:.3f} m/s²")
                i5.metric("Discrepancia Δaₙ", f"{res['disc_an_pct']:.2f} %", f"{res['disc_an']:.3f} m/s²")
                if "v_tangencial" in intrinsic:
                    i6.metric("vₜ en t̂ (cuadro rep.)", f"{float(intrinsic['v_tangencial']):.3f} m/s")
                else:
                    i6.metric("Relación r_min / r_max", f"{res['ellipticity_ratio']:.3f}")

                t_vec = basis.get("tangent") if isinstance(basis.get("tangent"), dict) else None
                n_vec = basis.get("normal") if isinstance(basis.get("normal"), dict) else None
                basis_parts = []
                if "v_normal_residuo" in intrinsic:
                    basis_parts.append(f"`vₙ residual = {float(intrinsic['v_normal_residuo']):.4f} m/s`")
                if t_vec and n_vec:
                    t_label = f"t = {float(kin_vec['t']):.2f} s" if "t" in kin_vec else ""
                    hdr = (
                        f"Versores cuadro rep. #{rep_frame} ({t_label}): "
                        if rep_frame is not None
                        else "Versores intrínsecos: "
                    )
                    basis_parts.append(
                        f"{hdr}`t̂ = ({float(t_vec['x']):.3f}, {float(t_vec['y']):.3f})` · "
                        f"`n̂ = ({float(n_vec['x']):.3f}, {float(n_vec['y']):.3f})`"
                    )
                if basis_parts:
                    st.caption(" · ".join(basis_parts))

                if intrinsic_constancy == "mcu_const_mag":
                    st.success(
                        "Constancia (intrínsecas): módulo |a| y aₙ constantes (aₜ ≈ 0 m/s² · MCU; la dirección n̂ gira con la trayectoria)."
                    )
                elif intrinsic_constancy == "mcuv_const_at":
                    st.success(
                        "Constancia (intrínsecas): aceleración tangencial aₜ constante (MCUV); aₙ(t) varía con ω(t)²·R."
                    )
                elif intrinsic_constancy == "variable":
                    st.info(
                        "Constancia (intrínsecas): aceleración variable en el tiempo (|a| y sus componentes cambian)."
                    )

            with st.container(border=True):
                st.markdown("##### 🎯 Calibración y detección")
                c1, c2, c3 = st.columns(3)
                c1.metric("Escala calibrada", f"{res['scale']:.2f} px/m", f"± {res['sigma_scale']:.2f} px/m")
                c2.metric("Cuadros detectados", f"{res['n_detected']}/{res['n_frames']}")
                c3.metric("Relación r_min / r_max", f"{res['ellipticity_ratio']:.3f}")

            if res["perspective_valid"]:
                st.success(f"Perspectiva válida · r_min/r_max = {res['ellipticity_ratio']:.3f}.")
            else:
                st.warning(
                    f"Perspectiva dudosa · r_min/r_max = {res['ellipticity_ratio']:.3f}. "
                    f"{res['perspective_message']}"
                )

    if artifacts_tab.open:
        st.subheader("Artefactos generados")
        _render_dashboard_artifacts(res)

        vid_path = res.get("annotated_video_path")
        if vid_path and os.path.exists(vid_path) and os.path.getsize(vid_path) > 0:
            st.markdown("##### 🎬 Video anotado con overlay vectorial")
            with open(vid_path, "rb") as video_file:
                video_bytes = video_file.read()
            st.video(video_bytes, format="video/mp4")
            st.download_button(
                "⬇️ Descargar video anotado (.mp4)",
                data=video_bytes,
                file_name=os.path.basename(vid_path),
                mime="video/mp4",
                key=f"dl_vid_{os.path.basename(vid_path)}",
            )
        else:
            st.warning("El video anotado no está disponible o no se pudo generar.")

    if tracker_tab.open:
        comp = res.get("tracker_comparison")
        st.subheader("Validación vs. Tracker (Línea II)")
        if not isinstance(comp, dict) or not comp:
            if res.get("motion_type") == "caida_libre":
                st.info(
                    "Este pipeline no usa una exportación de Tracker. La caída libre "
                    "se valida con el valor de g de referencia mostrado en Métricas."
                )
            else:
                st.info(
                    "No se adjuntó una referencia de Tracker para este análisis. "
                    "La comparación es opcional; cargá un `.txt` o `.csv` en la barra lateral."
                )
        elif "radio" in comp and "omega" in comp:
            r1, r2 = st.columns(2)
            r1.metric(
                "RMSE en radio",
                f"{float(comp['radio']['rmse']):.4f} m",
                f"{float(comp['radio']['mean_relative_error_pct']):.2f} % error medio",
            )
            r2.metric(
                "RMSE en ω",
                f"{float(comp['omega']['rmse']):.4f} rad/s",
                f"{float(comp['omega']['mean_relative_error_pct']):.2f} % error medio",
            )
            for name, title, unit in (
                ("radio", "Residuos de radio ΔR(t)", "m"),
                ("omega", "Residuos de velocidad angular Δω(t)", "rad/s"),
            ):
                values = comp[name]
                times = values.get("t_common")
                residuals = values.get("residuals")
                if times is not None and residuals is not None:
                    st.markdown(f"**{title} [{unit}]**")
                    st.line_chart(
                        pd.DataFrame(
                            {f"Δ [{unit}]": residuals},
                            index=times,
                        ),
                        height=220,
                    )
        else:
            valid_comparisons = [
                (name, data)
                for name, data in comp.items()
                if isinstance(data, dict) and "rmse" in data
            ]
            if valid_comparisons:
                columns = st.columns(min(len(valid_comparisons), 4))
                for column, (variable, data) in zip(columns, valid_comparisons):
                    delta = (
                        f"{float(data['mean_relative_error_pct']):.2f} % error medio"
                        if "mean_relative_error_pct" in data
                        else None
                    )
                    column.metric(f"RMSE en {variable}", f"{float(data['rmse']):.4g}", delta)
            else:
                st.info("La comparación no contiene métricas RMSE que se puedan mostrar.")

    if forces_tab.open:
        if res.get("force_metrics"):
            render_force_results(res)
        else:
            st.info("Este resultado no contiene un análisis de fuerzas.")

    if report_tab.open:
        st.subheader("Informe científico local")
        report_context = build_report_context(res)
        try:
            ollama_status = _ollama_status()
            configured_models = ollama_status["models"]
            st.caption(
                "Ollama disponible · modelos detectados: "
                + (", ".join(configured_models) if configured_models else "ninguno")
            )
        except Exception as exc:  # noqa: BLE001
            st.warning(f"No se pudo consultar Ollama: {exc}")

        report_key = _report_state_key(res)
        if st.button(
            "Generar borrador de informe",
            type="primary",
            width="stretch",
            key=f"btn_{report_key}",
        ):
            with st.spinner("Redactando informe con el modelo local..."):
                try:
                    st.session_state[report_key] = generate_report(report_context)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"No se pudo generar el informe: {exc}")

        report_text = st.session_state.get(report_key)
        if report_text:
            st.markdown(report_text)
            st.download_button(
                label="⬇️ Descargar informe (.md)",
                data=report_text,
                file_name="informe_cinematica.md",
                mime="text/markdown",
                key=f"dl_{report_key}",
            )


def run_with_progress(**kwargs: Any) -> Dict[str, Any]:
    """Ejecuta el pipeline correspondiente mostrando una barra de progreso."""
    progress = st.progress(0.0, text="Iniciando pipeline...")

    def cb(msg: str, frac: float) -> None:
        progress.progress(min(max(frac, 0.0), 1.0), text=msg)

    pipeline_fn = run_pipeline
    if kwargs.get("motion_type") == "caida_libre":
        pipeline_fn = run_free_fall_pipeline
        kwargs.pop("motion_type", None)
        kwargs.pop("mu", None)
        kwargs.pop("tracker_file", None)
    else:
        kwargs.pop("min_height_m", None)

    try:
        res = pipeline_fn(progress_cb=cb, **kwargs)
    finally:
        progress.empty()
    return res


# --------------------------------------------------------------------------- #
# Barra Lateral (Sidebar) - Sincronizada con el Session State
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 🎛️ Configuración")
    st.markdown("#### 🧭 Movimiento")
    motion_type = st.selectbox(
        "Movimiento a analizar",
        options=list(MOTION_TYPES),
        format_func=lambda key: MOTION_TYPES[key]["label"],
        index=0,
        key="motion_type_select",
        help="Define el pipeline a ejecutar y los modelos de contacto disponibles.",
    )
    motion_spec = get_motion_spec(motion_type)
    st.caption(f"Familia: **{motion_spec['family']}** · informe: **{motion_spec['experiment_type']}**")

    st.divider()
    with st.expander("🔧 Incertidumbres de calibración", expanded=False):
        pixel_uncert = st.number_input(
            "Incerteza en píxeles (px)",
            min_value=0.0,
            value=2.0,
            step=0.5,
            key="calibration_pixel_uncertainty",
        )
        real_uncert = st.number_input(
            "Incerteza de la regla (m)",
            min_value=0.0,
            value=0.002,
            step=0.001,
            format="%.3f",
            key="calibration_real_uncertainty",
        )

    st.divider()
    st.markdown("#### 🎯 Seguimiento")
    mode = st.selectbox(
        "Método de tracking",
        options=["hsv", "yolo"],
        index=0,
        help="hsv: recomendado para la rueda con punto rojo (filtrado de color y centroide sub-píxel). yolo: detector por redes neuronales (Ultralytics).",
    )

    color_preset = "red"
    hsv_lower = hsv_upper = None
    if mode == "hsv":
        color_preset = st.selectbox(
            "Color del marcador",
            options=["red", "orange", "green", "blue", "custom"],
            index=0,
            key="ui_color_preset",
            help="Para la rueda con punto rojo, seleccionar 'red' (activa máscara dual en HSV para bordes de matiz 0-10 y 170-179).",
        )
        if color_preset == "custom":
            st.markdown("**Rango HSV personalizado**")
            h_lo, s_lo, v_lo = st.columns(3)
            lower = [
                h_lo.number_input("H↓", 0, 179, 10, key="hsv_h_lo"),
                s_lo.number_input("S↓", 0, 255, 100, key="hsv_s_lo"),
                v_lo.number_input("V↓", 0, 255, 100, key="hsv_v_lo"),
            ]
            h_hi, s_hi, v_hi = st.columns(3)
            upper = [
                h_hi.number_input("H↑", 0, 179, 35, key="hsv_h_hi"),
                s_hi.number_input("S↑", 0, 255, 255, key="hsv_s_hi"),
                v_hi.number_input("V↑", 0, 255, 255, key="hsv_v_hi"),
            ]
            hsv_lower, hsv_upper = tuple(lower), tuple(upper)
    elif mode == "yolo":
        if HAS_YOLO:
            st.info("YOLO utiliza `yolov8n.pt`. Para marcadores de color, HSV suele dar mayor precisión sub-píxel.")
        else:
            st.warning("`ultralytics` no está instalado. Elegí HSV o instalá el paquete para activar YOLO.")

    force_options = st.expander("⚖️ Análisis de fuerzas y movimiento", expanded=False)
    use_mass = force_options.checkbox(
        "Proporcionar masa conocida",
        value=False,
        key="use_mass_checkbox",
        help="Si se desactiva, las fuerzas se informan en N/kg; nunca se inventa la masa.",
    )
    if use_mass:
        mass_kg: Optional[float] = force_options.number_input(
            "Masa del objeto (kg)",
            min_value=0.001,
            value=0.500,
            step=0.010,
            format="%.3f",
            key="mass_kg_input",
        )
        sigma_mass_kg: Optional[float] = force_options.number_input(
            "Incerteza de la masa (kg)",
            min_value=0.0,
            value=0.010,
            step=0.001,
            format="%.3f",
            key="sigma_mass_input",
        )
    else:
        mass_kg = None
        sigma_mass_kg = None
        force_options.caption("Sin masa: los resultados se expresan en **N/kg**.")

    contact_models = available_contact_models(motion_type)
    contact_model = force_options.selectbox(
        "Modelo de contacto",
        options=contact_models,
        index=contact_models.index(str(motion_spec["default_contact_model"])),
        key=f"contact_model_{motion_type}",
        help="Las fuerzas individuales se inferen de este modelo; no son medidas directas.",
    )

    mu: Optional[float] = None
    if motion_spec["family"] == "circular" and contact_model == "superficie":
        mu = force_options.number_input(
            "Coeficiente de fricción μ (supuesto)",
            min_value=0.0,
            value=0.50,
            step=0.05,
            format="%.2f",
            key="mu_input",
            help="Valor supuesto por el usuario, no medido experimentalmente.",
        )

    g_ref_m_s2 = force_options.number_input(
        "g de referencia (m/s²)",
        min_value=0.0,
        value=G_LOCAL,
        step=0.001,
        format="%.5f",
        key="g_ref_input",
    )

    vector_scale_f = force_options.slider(
        "Escala de vectores de fuerza en el video",
        min_value=0.0,
        max_value=10.0,
        value=3.0,
        step=0.5,
        key="vector_scale_f_slider",
        help="0 desactiva las flechas de fuerza; el valor controla su longitud.",
    )

    min_height_m = 0.20
    if motion_spec["family"] == "free_fall":
        min_height_m = force_options.number_input(
            "Altura mínima del vuelo (m)",
            min_value=0.0,
            value=0.20,
            step=0.05,
            format="%.2f",
            key="min_height_input",
            help="Excluye cuadros en que la pelota ya reposa en el suelo.",
        )

    if motion_spec["family"] == "circular":
        st.divider()
        st.markdown("#### 📋 Comparar con Tracker")
        tracker_file = st.file_uploader(
            "Archivo de Tracker (.txt / .csv)",
            type=["txt", "csv"],
            help="Exportación de Línea II para contraste automático de RMSE.",
        )
    else:
        tracker_file = None
        st.divider()
        st.info(
            "Tracker está disponible para movimientos circulares. En caída libre "
            "se compara g experimental con la referencia."
        )


def base_kwargs(video_path: str, tracker_path: Optional[str]) -> Dict[str, Any]:
    return dict(
        video_path=video_path,
        output_dir=OUTPUT_DIR,
        pixel_dist=float(st.session_state["calib_pixel_dist"]),
        real_dist=float(st.session_state["calib_real_dist"]),
        pixel_uncert=float(pixel_uncert),
        real_uncert=float(real_uncert),
        mode=mode,
        color_preset=color_preset,
        hsv_lower=hsv_lower,
        hsv_upper=hsv_upper,
        tracker_file=tracker_path,
        motion_type=motion_type,
        mass_kg=mass_kg,
        sigma_mass_kg=sigma_mass_kg,
        contact_model=contact_model,
        mu=mu,
        g_ref_m_s2=float(g_ref_m_s2),
        vector_scale_f=float(vector_scale_f),
        min_height_m=float(min_height_m),
    )


def save_tracker_file() -> Optional[str]:
    if tracker_file is None:
        return None
    path = os.path.join(UPLOAD_DIR, tracker_file.name)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(tracker_file.getbuffer())
    return path


# --------------------------------------------------------------------------- #
# Interfaz Principal
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">⚪️ Agente de Cinemática y Visión por Computadora</div>
        <p class="hero-subtitle">
            Seguimiento de video, calibración con incertezas, análisis de movimiento y fuerzas,
            validación con Tracker y asistencia local con Ollama.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.get("main_navigation") == CHAT_TAB_LABEL:
    st.session_state["main_navigation"] = "🎬 Analizar video real"

analysis_col, chat_col = st.columns([2, 1], gap="large")

with analysis_col:
    tab_upload, tab_demo, tab_guide = st.tabs(
        [
            "🎬 Analizar video real",
            "🧪 Demo sintética interactiva",
            "📖 Guía rápida",
        ],
        on_change="rerun",
        key="main_navigation",
    )

    if tab_upload.open:
        st.markdown("### 1. Cargar video del experimento")

        existing_uploads = []
        if os.path.exists(UPLOAD_DIR):
            existing_uploads = [f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith((".mp4", ".avi", ".mov"))]

        uploaded = st.file_uploader(
            "📂 Arrastrá y soltá el video aquí o seleccionalo (.mp4, .avi, .mov)",
            type=["mp4", "avi", "mov"],
            help="Subí el video filmado donde aparezca el objeto rotando (punto rojo) y la referencia conocida (ej. papel de 10 cm).",
        )
        selected_existing = None
        if existing_uploads:
            selected_existing = st.selectbox(
                "O elegí un video ya subido:",
                options=["(Ninguno)"] + existing_uploads,
                index=0,
            )

        active_video_path = None
        if uploaded is not None:
            os.makedirs(UPLOAD_DIR, exist_ok=True)
            active_video_path = os.path.join(UPLOAD_DIR, uploaded.name)
            if not os.path.exists(active_video_path) or os.path.getsize(active_video_path) != uploaded.size:
                with open(active_video_path, "wb") as fh:
                    fh.write(uploaded.getbuffer())
        elif selected_existing and selected_existing != "(Ninguno)":
            active_video_path = os.path.join(UPLOAD_DIR, selected_existing)

        current_video_name = (
            os.path.basename(active_video_path)
            if active_video_path and os.path.exists(active_video_path)
            else None
        )
        if current_video_name != st.session_state.get("active_video_name"):
            _clear_result_report(st.session_state.get("pipeline_results"))
            st.session_state["active_video_name"] = current_video_name
            _clear_calibration_points(reset_distance=True)
            st.session_state["calib_frame_idx"] = 0
            st.session_state["pipeline_results"] = None
            st.session_state["_pending_calibration_reset"] = True
            st.session_state.pop("calib_frame_slider", None)
            st.rerun()

        has_video = bool(current_video_name)
        has_calibration_points = (
            st.session_state.get("calib_p1") is not None
            and st.session_state.get("calib_p2") is not None
        )
        manual_calibration = bool(
            st.session_state.get("_manual_calibration_saved", False)
        )
        is_calibrated = manual_calibration or has_calibration_points
        has_results = isinstance(st.session_state.get("pipeline_results"), dict)
        render_stepper(has_video, is_calibrated, has_results)

        if active_video_path and os.path.exists(active_video_path):
            cap = cv2.VideoCapture(active_video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            v_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            v_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration_s = total_frames / fps if fps > 0 else 0.0

            st.markdown(
                '<div class="meta-strip">'
                f'<span class="meta-chip">📹 <b>{os.path.basename(active_video_path)}</b></span>'
                f'<span class="meta-chip">🖥️ <b>{v_width} × {v_height}</b> px</span>'
                f'<span class="meta-chip">🎞️ <b>{total_frames}</b> cuadros</span>'
                f'<span class="meta-chip">⏱️ <b>{fps:.1f}</b> FPS · {duration_s:.1f} s</span>'
                "</div>",
                unsafe_allow_html=True,
            )

            disabled_yolo = mode == "yolo" and not HAS_YOLO

            st.markdown("#### 📐 Paso 2 · Calibrar escala y revisar seguimiento")
            with st.expander("Calibración interactiva de escala (2 clics)", expanded=not has_results):
                manual_calibration = st.checkbox(
                    "Ingresar escala manualmente",
                    key="manual_calibration",
                    on_change=_reset_calibration_for_mode_change,
                    help="Activá esta opción si ya conocés la distancia en píxeles y la longitud real.",
                )
                if manual_calibration:
                    manual_px_col, manual_real_col = st.columns(2)
                    with manual_px_col:
                        pixel_dist = st.number_input(
                            "Longitud del patrón (px)",
                            min_value=1.0,
                            value=float(st.session_state.get("calib_pixel_dist", 240.0)),
                            step=1.0,
                            key="manual_calib_pixel_dist",
                        )
                    with manual_real_col:
                        real_dist = st.number_input(
                            "Longitud real del patrón (m)",
                            min_value=0.001,
                            value=float(st.session_state.get("calib_real_dist", 0.10)),
                            step=0.005,
                            format="%.3f",
                            key="manual_calib_real_dist",
                        )
                    st.session_state["calib_pixel_dist"] = float(pixel_dist)
                    st.session_state["calib_real_dist"] = float(real_dist)
                    scale_est, sigma_scale_est = calculate_scale(
                        pixel_distance=float(pixel_dist),
                        real_distance_meters=float(real_dist),
                        pixel_uncertainty=float(pixel_uncert),
                        real_uncertainty_meters=float(real_uncert),
                    )
                    st.metric(
                        "Escala manual estimada",
                        f"{scale_est:.2f} px/m",
                        f"± {sigma_scale_est:.2f} px/m",
                    )
                    st.caption(
                        "La escala ingresada tiene prioridad sobre la distancia entre P1 y P2."
                    )
                else:
                    st.write(
                        "1. Deslizá para elegir un cuadro donde el patrón de referencia (ej. el cartel de **10 cm**) esté visible y nítido.\n"
                        "2. Hacé **click sobre la imagen** para marcar el **extremo A (P1)** y luego el **extremo B (P2)**.\n"
                        "3. Podés alternar qué extremo mover con los botones o reiniciar la selección."
                    )

                max_frame = max(0, total_frames - 1)
                if "calib_frame_slider" in st.session_state:
                    st.session_state["calib_frame_slider"] = min(
                        max(0, int(st.session_state["calib_frame_slider"])),
                        max_frame,
                    )
                frame_nav = st.columns([0.55, 0.55, 0.55, 3.2, 0.55, 1.0])
                with frame_nav[0]:
                    st.button(
                        "⏮",
                        help="Retroceder 10 cuadros",
                        key="frame_minus_10",
                        width="stretch",
                        disabled=max_frame == 0,
                        on_click=_move_calibration_frame,
                        args=(-10, max_frame),
                    )
                with frame_nav[1]:
                    st.button(
                        "◀",
                        help="Retroceder 1 cuadro",
                        key="frame_minus_1",
                        width="stretch",
                        disabled=max_frame == 0,
                        on_click=_move_calibration_frame,
                        args=(-1, max_frame),
                    )
                with frame_nav[2]:
                    st.button(
                        "▶",
                        help="Avanzar 1 cuadro",
                        key="frame_plus_1",
                        width="stretch",
                        disabled=max_frame == 0,
                        on_click=_move_calibration_frame,
                        args=(1, max_frame),
                    )
                with frame_nav[3]:
                    if max_frame > 0:
                        calib_frame_idx = st.slider(
                            "Seleccionar cuadro del video (Frame Scrubber):",
                            min_value=0,
                            max_value=max_frame,
                            value=min(st.session_state.get("calib_frame_idx", 0), max_frame),
                            step=1,
                            key="calib_frame_slider",
                        )
                        st.session_state["calib_frame_idx"] = calib_frame_idx
                    else:
                        calib_frame_idx = 0
                        st.session_state["calib_frame_idx"] = calib_frame_idx
                        if total_frames == 1:
                            st.caption("El video contiene un solo cuadro.")
                        else:
                            st.warning("No se detectaron cuadros en el video.")
                with frame_nav[4]:
                    st.button(
                        "+10",
                        help="Avanzar 10 cuadros",
                        key="frame_next_10",
                        width="stretch",
                        disabled=max_frame == 0,
                        on_click=_move_calibration_frame,
                        args=(10, max_frame),
                    )
                with frame_nav[5]:
                    st.metric("Cuadro actual", f"#{calib_frame_idx}", f"{calib_frame_idx / fps:.2f} s")

                # Extraer cuadro
                cap.set(cv2.CAP_PROP_POS_FRAMES, calib_frame_idx)
                ret, frame_bgr = cap.read()
                cap.release()

                if not ret or frame_bgr is None:
                    st.error("No se pudo cargar el cuadro seleccionado del video.")
                else:
                    p1 = st.session_state.get("calib_p1")
                    p2 = st.session_state.get("calib_p2")
                    target = st.session_state.get("calib_target", "P1")

                    # Botones de control para seleccionar qué punto marcar
                    c_btn1, c_btn2, c_color, c_btn_rst = st.columns([1, 1, 1.2, 1])
                    with c_btn1:
                        p1_label = f"🎯 Marcar P1 {p1 if p1 else '(Extremo A)'}"
                        if st.button(p1_label, type="primary" if target == "P1" else "secondary", width="stretch"):
                            st.session_state["calib_target"] = "P1"
                            st.rerun()
                    with c_btn2:
                        p2_label = f"🎯 Marcar P2 {p2 if p2 else '(Extremo B)'}"
                        if st.button(p2_label, type="primary" if target == "P2" else "secondary", width="stretch"):
                            st.session_state["calib_target"] = "P2"
                            st.rerun()
                    with c_color:
                        if st.button(
                            "💧 Elegir color",
                            type="primary" if target == "COLOR" else "secondary",
                            width="stretch",
                            disabled=mode != "hsv",
                            help="Activá esta opción y hacé clic sobre el marcador para configurar el rango HSV.",
                        ):
                            st.session_state["calib_target"] = "COLOR"
                            st.rerun()
                    with c_btn_rst:
                        if st.button("🔄 Borrar puntos P1/P2", width="stretch"):
                            _clear_calibration_points(reset_distance=not manual_calibration)
                            st.rerun()

                    # Cartel informativo del estado
                    if target == "COLOR":
                        st.info("💧 Modo cuentagotas: hacé clic sobre el marcador en la imagen.")
                    elif p1 is None and p2 is None:
                        st.info("👉 **Hacé click sobre la imagen** para marcar el primer extremo (**P1**).")
                    elif p1 is not None and p2 is None:
                        st.info(f"👉 **P1 fijado en {p1}**. Hacé click sobre la imagen para marcar el segundo extremo (**P2**).")
                    elif p1 is not None and p2 is not None:
                        dist_px_now = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                        st.success(
                            f"✅ **Patrón medido:** P1={p1}, P2={p2} ➔ **{dist_px_now:.1f} píxeles**. "
                            f"(Modo actual: haciendo click moverás **{target}**)"
                        )
                    else:
                        st.warning("P2 quedó marcado sin P1. Borrá los puntos y volvé a marcar el patrón.")
                    if manual_calibration:
                        st.caption(
                            "La escala manual de este panel tiene prioridad sobre los puntos marcados."
                        )

                    # Generar overlay visual sobre el cuadro
                    vis_frame = frame_bgr.copy()
                    if p1 is not None:
                        cv2.circle(vis_frame, p1, 7, (0, 255, 255), -1)
                        cv2.circle(vis_frame, p1, 10, (0, 0, 0), 2)
                        cv2.putText(vis_frame, "P1", (p1[0] + 10, p1[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                    if p2 is not None:
                        cv2.circle(vis_frame, p2, 7, (0, 255, 0), -1)
                        cv2.circle(vis_frame, p2, 10, (0, 0, 0), 2)
                        cv2.putText(vis_frame, "P2", (p2[0] + 10, p2[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                    if p1 is not None and p2 is not None:
                        cv2.line(vis_frame, p1, p2, (0, 255, 0), 3)
                        d_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                        cv2.putText(vis_frame, f"{d_px:.1f} px", (mx + 12, my - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

                    vis_rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)

                    # Componente interactivo para capturar clicks sobre la imagen
                    click = streamlit_image_coordinates(
                        vis_rgb,
                        width="stretch",
                        cursor="crosshair",
                        image_format="JPEG",
                        jpeg_quality=85,
                        key="calib_click_canvas",
                    )

                    # Procesar click si ocurrió
                    if click is not None and "unix_time" in click:
                        ts = click["unix_time"]
                        if ts != st.session_state.get("last_click_ts"):
                            st.session_state["last_click_ts"] = ts
                            orig_h, orig_w = frame_bgr.shape[:2]
                            rend_w = click.get("width", orig_w)
                            rend_h = click.get("height", orig_h)
                            if rend_w and rend_h and rend_w > 0 and rend_h > 0:
                                cx = int(round(click["x"] * (orig_w / float(rend_w))))
                                cy = int(round(click["y"] * (orig_h / float(rend_h))))
                            else:
                                cx = int(round(click["x"]))
                                cy = int(round(click["y"]))
                            cx = max(0, min(orig_w - 1, cx))
                            cy = max(0, min(orig_h - 1, cy))

                            current_target = st.session_state.get("calib_target", "P1")
                            if current_target == "COLOR":
                                sample = frame_bgr[
                                    max(0, cy - 4):min(orig_h, cy + 5),
                                    max(0, cx - 4):min(orig_w, cx + 5),
                                ]
                                sample_hsv = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
                                h, s, v = (
                                    int(round(float(value)))
                                    for value in np.median(sample_hsv.reshape(-1, 3), axis=0)
                                )
                                if h <= 10 or h >= 170:
                                    sampled_preset = "red"
                                    lower = (0, 70, 50)
                                    upper = (12, 255, 255)
                                else:
                                    sampled_preset = "custom"
                                    lower = (max(0, h - 10), max(0, s - 80), max(0, v - 80))
                                    upper = (min(179, h + 10), 255, 255)
                                st.session_state["_pending_color_update"] = {
                                    "color_preset": sampled_preset,
                                    "hsv_lower": lower,
                                    "hsv_upper": upper,
                                    "info": f"Color muestreado en ({cx}, {cy}) · HSV ({h}, {s}, {v})",
                                }
                                st.session_state["calib_target"] = "P1" if p1 is None else "P2"
                                st.rerun()
                            elif current_target == "P1":
                                st.session_state["calib_p1"] = (cx, cy)
                                # Si P2 aún no estaba fijado, avanzar automáticamente a P2
                                if st.session_state.get("calib_p2") is None:
                                    st.session_state["calib_target"] = "P2"
                            else:
                                st.session_state["calib_p2"] = (cx, cy)

                            # Si ambos puntos ya están marcados, calcular y guardar la distancia en px
                            p1_cur = st.session_state.get("calib_p1")
                            p2_cur = st.session_state.get("calib_p2")
                            if p1_cur is not None and p2_cur is not None:
                                calc_dist = float(np.hypot(p2_cur[0] - p1_cur[0], p2_cur[1] - p1_cur[1]))
                                st.session_state["calib_pixel_dist"] = round(calc_dist, 1)

                            st.rerun()

                    # Botón de procesamiento al alcance inmediato debajo de la imagen de calibración
                    _render_video_action_bar(
                        active_video_path=active_video_path,
                        is_calibrated=is_calibrated,
                        has_results=has_results,
                        disabled_yolo=disabled_yolo,
                        position="canvas",
                    )

                    # Si ambos puntos están marcados, permitir ajustar la longitud real en cm
                    if p1 is not None and p2 is not None:
                        st.markdown("---")
                        c_cm, c_sc = st.columns([1, 2])
                        with c_cm:
                            if manual_calibration:
                                st.metric(
                                    "Longitud real manual",
                                    f"{float(st.session_state['calib_real_dist']) * 100:.1f} cm",
                                )
                            else:
                                cm_val = st.number_input(
                                    "Longitud física del patrón (cm):",
                                    min_value=0.5,
                                    value=float(st.session_state.get("calib_real_dist", 0.10) * 100.0),
                                    step=1.0,
                                    format="%.1f",
                                    help="Ejemplo: si usaron un papel de 10 cm, ingresar 10.0.",
                                )
                                st.session_state["calib_real_dist"] = cm_val / 100.0
                        with c_sc:
                            scale_val, sigma_scale_val = calculate_scale(
                                pixel_distance=float(st.session_state["calib_pixel_dist"]),
                                real_distance_meters=float(st.session_state["calib_real_dist"]),
                                pixel_uncertainty=float(pixel_uncert),
                                real_uncertainty_meters=float(real_uncert),
                            )
                            st.metric(
                                "Factor de escala calibrado",
                                f"{scale_val:.2f} px/m",
                                f"± {sigma_scale_val:.2f} px/m",
                            )

                    st.markdown("---")
                    st.markdown("##### 🔍 Vista previa del seguimiento")
                    if mode == "hsv":
                        if st.session_state.get("color_pick_info"):
                            st.caption(st.session_state["color_pick_info"])
                        preview_rgb, detection = build_hsv_preview(
                            frame_bgr,
                            color_preset,
                            hsv_lower,
                            hsv_upper,
                        )
                        preview_col, detection_col = st.columns([1.5, 1])
                        with preview_col:
                            st.image(
                                preview_rgb,
                                width="stretch",
                                caption="Máscara de color resaltada y centroide detectado",
                            )
                        with detection_col:
                            if detection is None:
                                st.warning(
                                    "No se detectó el marcador en este cuadro. "
                                    "Elegí el color con clic o ajustá el rango HSV en la barra lateral."
                                )
                            else:
                                cx, cy, area, sigma_px = detection
                                st.success(
                                    f"Marcador detectado en ({cx:.1f}, {cy:.1f}) px."
                                )
                                st.metric("Área detectada", f"{area:.0f} px²")
                                st.caption(f"Incerteza espacial estimada: ±{sigma_px:.1f} px.")
                    else:
                        st.info(
                            "La vista previa de color no aplica al modo YOLO; "
                            "la detección se ejecutará al procesar el video."
                        )

            # Renderizar resultados persistidos
            if st.session_state.get("pipeline_results") is not None:
                st.divider()
                r_title, r_clear = st.columns([3, 1])
                with r_title:
                    st.markdown("#### 📈 Resultados del análisis")
                with r_clear:
                    if st.button("🗑️ Limpiar resultados", width="stretch", key="clear_results_header"):
                        _clear_result_report(st.session_state.get("pipeline_results"))
                        st.session_state["pipeline_results"] = None
                        st.rerun()
                render_results(st.session_state["pipeline_results"])

        else:
            st.info(
                "Subí un video o elegí uno existente para empezar. También podés probar primero "
                "la demo sintética, que ejecuta los pipelines completos sin necesitar una filmación."
            )

    if tab_demo.open:
        st.markdown(
            '<div class="status-pill status-info">'
            "🧪 <b>Laboratorio virtual:</b> ejecuta las mismas etapas del análisis real "
            "sobre videos sintéticos; valida el movimiento circular con Tracker y la caída "
            "libre con el valor de g de referencia."
            "</div>",
            unsafe_allow_html=True,
        )
        demo_motion = st.radio(
            "Tipo de movimiento sintético",
            options=["circular", "caida_libre"],
            format_func=lambda value: "Movimiento circular" if value == "circular" else "Caída libre",
            horizontal=True,
            key="demo_motion_type",
        )

        if demo_motion == "circular":
            d1, d2, d3, d4 = st.columns(4)
            with d1:
                demo_radius = st.slider("Radio R (m)", 0.10, 0.28, 0.25, 0.01, key="demo_radius")
            with d2:
                demo_omega = st.slider("Velocidad angular ω (rad/s)", 1.0, 8.0, 3.5, 0.25, key="demo_omega")
            with d3:
                demo_duration = st.slider("Duración (s)", 3.0, 10.0, 6.0, 1.0, key="demo_duration")
            with d4:
                demo_noise = st.slider("Ruido σ (px)", 0.0, 3.0, 0.8, 0.2, key="demo_noise")
        else:
            d1, d2, d3 = st.columns(3)
            with d1:
                demo_height = st.slider("Altura inicial y₀ (m)", 0.8, 2.2, 1.6, 0.1, key="demo_height")
            with d2:
                demo_initial_velocity = st.slider("Velocidad inicial v₀ (m/s)", -1.0, 1.0, 0.0, 0.1, key="demo_initial_velocity")
            with d3:
                demo_noise = st.slider("Ruido σ (px)", 0.0, 3.0, 0.7, 0.1, key="demo_free_noise")

        c_run_demo, c_clear_demo = st.columns([3, 1])
        with c_run_demo:
            if st.button(
                "🧪 Generar y ejecutar demo sintética",
                type="primary",
                width="stretch",
                key="run_synthetic_demo",
            ):
                try:
                    if demo_motion == "circular":
                        from scripts.generate_synthetic_video import generate_synthetic_circular_video

                        with st.spinner("Generando video circular sintético..."):
                            generate_synthetic_circular_video(
                                output_video_path=DEMO_VIDEO,
                                output_csv_path=DEMO_GROUND_TRUTH,
                                duration_sec=float(demo_duration),
                                fps=30.0,
                                radius_meters=float(demo_radius),
                                omega_rad_s=float(demo_omega),
                                scale_px_per_m=1200.0,
                                noise_std_px=float(demo_noise),
                            )
                        demo_kwargs = base_kwargs(DEMO_VIDEO, DEMO_GROUND_TRUTH)
                        demo_kwargs.update(
                            pixel_dist=240.0,
                            real_dist=0.20,
                            color_preset="orange",
                            motion_type="circular_horizontal",
                        )
                    else:
                        from scripts.generate_synthetic_falling_ball import generate_synthetic_falling_ball

                        with st.spinner("Generando video de caída libre..."):
                            generate_synthetic_falling_ball(
                                output_video_path=DEMO_FREE_FALL_VIDEO,
                                output_csv_path=DEMO_FREE_FALL_GROUND_TRUTH,
                                fps=30.0,
                                scale_px_per_m=650.0,
                                y0_meters=float(demo_height),
                                v0_meters_s=float(demo_initial_velocity),
                                noise_std_px=float(demo_noise),
                                simulate_motion_blur=True,
                            )
                        demo_kwargs = base_kwargs(DEMO_FREE_FALL_VIDEO, None)
                        demo_kwargs.update(
                            pixel_dist=325.0,
                            real_dist=0.50,
                            color_preset="orange",
                            motion_type="caida_libre",
                            min_height_m=0.20,
                        )
                    demo_kwargs["mode"] = "hsv"
                    demo_result = run_with_progress(**demo_kwargs)
                    _clear_result_report(st.session_state.get("demo_results"))
                    demo_result["analysis_id"] = uuid.uuid4().hex
                    _clear_result_report(demo_result)
                    st.session_state["demo_results"] = demo_result
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Falló la ejecución de la demo: {exc}")

        with c_clear_demo:
            if st.session_state.get("demo_results") is not None:
                if st.button("🗑️ Limpiar demo", width="stretch", key="clear_synthetic_demo"):
                    _clear_result_report(st.session_state.get("demo_results"))
                    st.session_state["demo_results"] = None
                    st.rerun()

        if st.session_state.get("demo_results") is not None:
            st.divider()
            st.markdown("#### 📈 Resultados de la demo")
            render_results(st.session_state["demo_results"])

    if tab_guide.open:
        guide_left, guide_right = st.columns(2, gap="large")
        with guide_left:
            st.markdown("### 📸 Cómo analizar un video")
            st.markdown(
                """
                1. Elegí el tipo de movimiento y configurá el método de seguimiento en la barra lateral.
                2. Subí una filmación `.mp4`, `.avi` o `.mov`, o reutilizá una que ya esté cargada.
                3. Calibrá la escala con dos clics o ingresá la escala manual en el panel de calibración.
                4. Verificá la vista previa del marcador HSV cuando uses ese método de seguimiento.
                5. En movimientos circulares, podés cargar datos de Tracker como referencia opcional.
                6. Ejecutá el análisis y revisá sus resultados. El chat lateral puede responder preguntas generales o sobre una medición seleccionada.
                """
            )
        with guide_right:
            st.markdown("### 📐 Qué calcula el agente")
            st.markdown(
                """
                - **Cinemática:** movimiento circular o caída libre, con parámetros ajustados e incertidumbres.
                - **Seguimiento:** detección por color HSV o YOLO; la vista previa visual está disponible para HSV.
                - **Fuerzas:** resultante y fuerzas inferidas según el modelo de contacto elegido. Sin masa,
                  las magnitudes se presentan en N/kg.
                - **Validación:** Tracker opcional para movimiento circular; en caída libre se compara g con referencia.
                - **Artefactos:** dashboard, video anotado y diagrama de cuerpo libre cuando corresponde.
                - **Informe y asistencia:** generación de informe y chat contextual con el modelo local mediante Ollama.
                """
            )

with chat_col:
    render_assistant_chat()
