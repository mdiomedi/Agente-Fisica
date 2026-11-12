"""
Frontend Streamlit - Línea III (Grupo 6).

Interfaz para ejecutar el pipeline de cinemática circular:
  - Subir un video filmado y calibrar la escala interactivamente cuadro por cuadro (2 clicks).
  - Configurar parámetros físicos y de visión (tracking HSV / YOLO).
  - Procesar video, visualizar métricas cinemáticas, reproducir video anotado (H.264) y descargar artefactos.
  - Ejecutar demo sintética con validación analítica.

Ejecución:
    streamlit run frontend/app.py
"""

import os
import sys
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

# Asegurar importación de src (raíz del proyecto)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.pipeline import run_pipeline  # noqa: E402
from frontend.agent import run_turn  # noqa: E402
from frontend.tools import _exp  # noqa: E402

UPLOAD_DIR = os.path.join(ROOT, "data", "videos", "uploads")
OUTPUT_DIR = os.path.join(ROOT, "data", "output")
DEMO_VIDEO = os.path.join(ROOT, "data", "videos", "movimiento_circular_sintetico.mp4")
DEMO_GROUND_TRUTH = os.path.join(ROOT, "data", "tracker", "sintetico_ground_truth.csv")

st.set_page_config(
    page_title="Agente de Cinemática y Visión - Línea III",
    page_icon="⚪️",
    layout="wide",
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
# --- Estado del agente conversacional ---
if "chat_messages" not in st.session_state:
    st.session_state["chat_messages"] = []
if "calibration_pending" not in st.session_state:
    st.session_state["calibration_pending"] = False
if "calib_just_completed" not in st.session_state:
    st.session_state["calib_just_completed"] = False
if "llm_base_url" not in st.session_state:
    st.session_state["llm_base_url"] = "http://localhost:11434/v1"
if "llm_model" not in st.session_state:
    st.session_state["llm_model"] = "qwen2.5:7b"
if "llm_api_key" not in st.session_state:
    st.session_state["llm_api_key"] = ""


# --------------------------------------------------------------------------- #
# Utilidades de render
# --------------------------------------------------------------------------- #
def render_results(res: Dict[str, Any]) -> None:
    """Muestra las métricas y los artefactos generados por el pipeline."""
    st.success("✓ Procesamiento completado con éxito.")

    st.subheader("Resultados cinemáticos principales")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ω ajustada", f"{res['omega']:.4f} rad/s", f"± {res['sigma_omega']:.4f}")
    c2.metric("R² de θ(t)", f"{res['r_squared']:.6f}")
    c3.metric("Radio medio R", f"{res['r_mean']:.4f} m", f"± {res['sigma_r']:.4f}")
    c4.metric("Discrepancia Δaₙ", f"{res['disc_an_pct']:.2f} %", f"{res['disc_an']:.3f} m/s²")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("aₙ (derivada)", f"{res['a_n_derivada']:.3f} m/s²")
    c6.metric("aₙ (ω²·R)", f"{res['a_n_cinematica']:.3f} m/s²")
    c7.metric("Puntos detectados", f"{res['n_detected']}/{res['n_frames']}")
    c8.metric("Escala espacial", f"{res['scale']:.2f} px/m", f"± {res['sigma_scale']:.2f}")

    if res["perspective_valid"]:
        st.info(f"Perspectiva ortogonal válida (r_min/r_max = {res['ellipticity_ratio']:.3f}).")
    else:
        st.warning(f"Perspectiva dudosa (r_min/r_max = {res['ellipticity_ratio']:.3f}). {res['perspective_message']}")

    comp = res.get("tracker_comparison")
    if comp:
        st.subheader("Validación vs. Tracker (Línea II)")
        r1, r2 = st.columns(2)
        r1.metric(
            "RMSE en Radio",
            f"{comp['radio']['rmse']:.4f} m",
            f"{comp['radio']['mean_relative_error_pct']:.2f} % error medio",
        )
        r2.metric(
            "RMSE en ω",
            f"{comp['omega']['rmse']:.4f} rad/s",
            f"{comp['omega']['mean_relative_error_pct']:.2f} % error medio",
        )

    st.subheader("Artefactos generados")
    left, right = st.columns(2)

    with left:
        st.markdown("##### 📊 Dashboard de gráficos cinemáticos")
        dash_path = res.get("dashboard_path")
        if dash_path and os.path.exists(dash_path):
            st.image(dash_path, use_container_width=True)
            with open(dash_path, "rb") as df_f:
                st.download_button(
                    label="⬇️ Descargar dashboard (.png)",
                    data=df_f.read(),
                    file_name=os.path.basename(dash_path),
                    mime="image/png",
                    key=f"dl_dash_{os.path.basename(dash_path)}",
                )

    with right:
        st.markdown("##### 🎬 Video anotado con overlay vectorial")
        vid_path = res.get("annotated_video_path")
        if vid_path and os.path.exists(vid_path) and os.path.getsize(vid_path) > 0:
            with open(vid_path, "rb") as vf:
                video_bytes = vf.read()
            st.video(video_bytes, format="video/mp4")
            st.download_button(
                label="⬇️ Descargar video anotado (.mp4)",
                data=video_bytes,
                file_name=os.path.basename(vid_path),
                mime="video/mp4",
                key=f"dl_vid_{os.path.basename(vid_path)}",
            )
        else:
            st.warning("El video anotado no está disponible o no se pudo generar.")


def run_with_progress(**kwargs: Any) -> Dict[str, Any]:
    """Ejecuta el pipeline mostrando una barra de progreso."""
    progress = st.progress(0.0, text="Iniciando pipeline cinemático...")

    def cb(msg: str, frac: float) -> None:
        progress.progress(min(max(frac, 0.0), 1.0), text=msg)

    try:
        res = run_pipeline(progress_cb=cb, **kwargs)
    finally:
        progress.empty()
    return res


# --------------------------------------------------------------------------- #
# Barra Lateral (Sidebar) - Sincronizada con el Session State
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Parámetros de Calibración")

    pixel_dist = st.number_input(
        "Longitud del patrón (px)",
        min_value=1.0,
        value=float(st.session_state.get("calib_pixel_dist", 240.0)),
        step=1.0,
        help="Distancia en píxeles entre los extremos del patrón. Se actualiza automáticamente al calibrar sobre el video.",
    )
    # Reflejar cambios manuales del sidebar al estado
    st.session_state["calib_pixel_dist"] = float(pixel_dist)

    real_dist = st.number_input(
        "Longitud real del patrón (m)",
        min_value=0.001,
        value=float(st.session_state.get("calib_real_dist", 0.10)),
        step=0.005,
        format="%.3f",
        help="Longitud física real del patrón (ej: 0.100 m para el papel o regla de 10 cm).",
    )
    st.session_state["calib_real_dist"] = float(real_dist)

    scale_est = float(pixel_dist) / float(real_dist) if float(real_dist) > 0 else 0
    st.caption(f"📏 **Factor de escala resultante:** `{scale_est:.2f} px/m`")

    st.subheader("Incertezas experimentales")
    pixel_uncert = st.number_input("Incerteza en píxeles (px)", min_value=0.0, value=2.0, step=0.5)
    real_uncert = st.number_input("Incerteza de la regla (m)", min_value=0.0, value=0.002, step=0.001, format="%.3f")

    st.header("🎯 Tracking de Visión")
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
            help="Para la rueda con punto rojo, seleccionar 'red' (activa máscara dual en HSV para bordes de matiz 0-10 y 170-179).",
        )
        if color_preset == "custom":
            st.markdown("**Rango HSV personalizado**")
            h_lo, s_lo, v_lo = st.columns(3)
            lower = [h_lo.number_input("H↓", 0, 179, 10), s_lo.number_input("S↓", 0, 255, 100), v_lo.number_input("V↓", 0, 255, 100)]
            h_hi, s_hi, v_hi = st.columns(3)
            upper = [h_hi.number_input("H↑", 0, 179, 35), s_hi.number_input("S↑", 0, 255, 255), v_hi.number_input("V↑", 0, 255, 255)]
            hsv_lower, hsv_upper = tuple(lower), tuple(upper)
    elif mode == "yolo":
        st.info("ℹ️ YOLO utiliza `yolov8n.pt`. Para el video filmado con el punto rojo en la rueda de bicicleta, se recomienda utilizar **hsv (red)** para máxima precisión sub-píxel.")

    st.header("📋 Validación con Tracker")
    tracker_file = st.file_uploader("Archivo de Tracker (.txt / .csv)", type=["txt", "csv"], help="Exportación de Línea II para contraste automático de RMSE.")

    st.header("🤖 Agente (LLM)")
    st.session_state["llm_base_url"] = st.text_input("Base URL (OpenAI-compatible)", value=st.session_state["llm_base_url"])
    st.session_state["llm_model"] = st.text_input("Modelo", value=st.session_state["llm_model"])
    st.session_state["llm_api_key"] = st.text_input("API Key (opcional)", value=st.session_state["llm_api_key"], type="password")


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
st.title("⚪️ Agente de Cinemática y Visión por Computadora")
st.caption("Laboratorio de Física Línea III · Análisis Vectorial de Movimiento Circular")

tab_chat, tab_upload, tab_demo = st.tabs(["💬 Chat del agente", "📤 Subir y calibrar video filmado", "🧪 Demo sintética"])

with tab_chat:
    st.markdown("## 💬 Chat con el agente de cinemática")
    st.caption("Conversá con el agente: te pedirá los datos necesarios y ejecutará el pipeline.")

    # --- Subida/selección de video dentro del chat ---
    existing_uploads = []
    if os.path.exists(UPLOAD_DIR):
        existing_uploads = [f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith((".mp4", ".avi", ".mov"))]

    c_up, c_exist = st.columns([2, 1])
    with c_up:
        uploaded_c = st.file_uploader(
            "Subí un video (.mp4, .avi, .mov)",
            type=["mp4", "avi", "mov"],
            key="chat_uploader",
        )
    with c_exist:
        selected_c = None
        if existing_uploads:
            selected_c = st.selectbox(
                "O elegí uno ya subido:",
                options=["(Ninguno)"] + existing_uploads,
                index=0,
                key="chat_existing",
            )

    active_video_path_c = None
    if uploaded_c is not None:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        active_video_path_c = os.path.join(UPLOAD_DIR, uploaded_c.name)
        if not os.path.exists(active_video_path_c) or os.path.getsize(active_video_path_c) != uploaded_c.size:
            with open(active_video_path_c, "wb") as fh:
                fh.write(uploaded_c.getbuffer())
    elif selected_c and selected_c != "(Ninguno)":
        active_video_path_c = os.path.join(UPLOAD_DIR, selected_c)

    if active_video_path_c and os.path.exists(active_video_path_c):
        exp = _exp()
        if exp.get("video_path") != active_video_path_c:
            exp["video_path"] = active_video_path_c
            exp["results"] = None
        from frontend.calibration_ui import render_calibration_panel

        render_calibration_panel(active_video_path_c)

    # --- Auto-completado de calibración -> mensaje al chat ---
    if st.session_state.get("calib_just_completed"):
        st.session_state["calib_just_completed"] = False
        p1 = st.session_state.get("calib_p1")
        p2 = st.session_state.get("calib_p2")
        pd_ = st.session_state.get("calib_pixel_dist")
        rd = st.session_state.get("calib_real_dist")
        msg = (
            f"Calibración completada: P1={p1}, P2={p2}, distancia={pd_:.1f}px, "
            f"real={rd:.3f}m. Ya podés procesar."
        )
        with st.spinner("El agente está pensando..."):
            reply = run_turn(msg)
        st.rerun()

    # --- Renderizar historial de chat ---
    for m in st.session_state.get("chat_messages", []):
        role = m.get("role")
        if role == "tool":
            continue
        if role == "assistant" and m.get("tool_calls"):
            # mostrar solo content si hay
            if m.get("content"):
                with st.chat_message("assistant"):
                    st.markdown(m["content"])
            continue
        avatar = "🧑" if role == "user" else "🤖"
        with st.chat_message(role, avatar=avatar if role != "user" else None):
            st.markdown(m.get("content", ""))

    # --- Input del chat ---
    user_input = st.chat_input("Escribí tu mensaje al agente...")
    if user_input:
        with st.spinner("El agente está pensando..."):
            reply = run_turn(user_input)
        st.rerun()

with tab_upload:
    st.markdown("### 1. Cargar video del experimento")

    existing_uploads = []
    if os.path.exists(UPLOAD_DIR):
        existing_uploads = [f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith((".mp4", ".avi", ".mov"))]

    c_up, c_exist = st.columns([2, 1])
    with c_up:
        uploaded = st.file_uploader(
            "Seleccioná un archivo de video (.mp4, .avi, .mov)",
            type=["mp4", "avi", "mov"],
            help="Subí el video filmado donde aparezca el objeto rotando (punto rojo) y la referencia conocida (ej. papel de 10 cm).",
        )
    with c_exist:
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

    if active_video_path and os.path.exists(active_video_path):
        from frontend.calibration_ui import render_calibration_panel

        render_calibration_panel(active_video_path)

        st.markdown("### 3. Procesar y analizar cinemática")
        c_proc, c_clean = st.columns([2, 1])
        with c_proc:
            if st.button("🚀 Procesar video", type="primary", use_container_width=True):
                tracker_path = save_tracker_file()
                try:
                    res = run_with_progress(**base_kwargs(active_video_path, tracker_path))
                    st.session_state["pipeline_results"] = res
                except Exception as exc:  # noqa: BLE001
                    st.error(f"No se pudo procesar el video: {exc}")
        with c_clean:
            if st.session_state.get("pipeline_results") is not None:
                if st.button("🗑️ Limpiar resultados", use_container_width=True):
                    st.session_state["pipeline_results"] = None
                    st.rerun()

        # Renderizar resultados persistidos
        if st.session_state.get("pipeline_results") is not None:
            render_results(st.session_state["pipeline_results"])

    else:
        st.info("Subí un video filmado o seleccioná uno previamente subido para comenzar.")

with tab_demo:
    st.write(
        "Corre el pipeline completo sobre un video sintético de movimiento circular "
        "(R = 0.25 m, ω = 3.50 rad/s) y lo valida analíticamente contra su ground truth."
    )
    c_run_demo, c_clear_demo = st.columns([2, 1])
    with c_run_demo:
        if st.button("🧪 Ejecutar demo sintética", type="primary", use_container_width=True):
            from scripts.generate_synthetic_video import generate_synthetic_circular_video

            with st.spinner("Generando video sintético calibrado..."):
                generate_synthetic_circular_video(
                    output_video_path=DEMO_VIDEO,
                    output_csv_path=DEMO_GROUND_TRUTH,
                    duration_sec=6.0,
                    fps=30.0,
                    radius_meters=0.25,
                    omega_rad_s=3.50,
                    scale_px_per_m=1200.0,
                    noise_std_px=0.8,
                )
            try:
                res = run_with_progress(**base_kwargs(DEMO_VIDEO, DEMO_GROUND_TRUTH))
                st.session_state["demo_results"] = res
            except Exception as exc:  # noqa: BLE001
                st.error(f"Falló la ejecución de la demo: {exc}")

    with c_clear_demo:
        if st.session_state.get("demo_results") is not None:
            if st.button("🗑️ Limpiar demo", use_container_width=True):
                st.session_state["demo_results"] = None
                st.rerun()

    if st.session_state.get("demo_results") is not None:
        render_results(st.session_state["demo_results"])
