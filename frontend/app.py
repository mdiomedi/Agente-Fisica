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
# Inicialización de Session State
# --------------------------------------------------------------------------- #
if "input_pixel_dist" not in st.session_state:
    st.session_state["input_pixel_dist"] = 240.0
if "input_real_dist" not in st.session_state:
    st.session_state["input_real_dist"] = 0.10  # 10 cm por defecto (cartel común)
if "calib_points" not in st.session_state:
    st.session_state["calib_points"] = []
if "calib_frame_idx" not in st.session_state:
    st.session_state["calib_frame_idx"] = 0
if "last_click_ts" not in st.session_state:
    st.session_state["last_click_ts"] = None
if "pipeline_results" not in st.session_state:
    st.session_state["pipeline_results"] = None
if "demo_results" not in st.session_state:
    st.session_state["demo_results"] = None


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
# Barra Lateral (Sidebar)
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Parámetros de Calibración")

    pixel_dist = st.number_input(
        "Longitud del patrón (px)",
        min_value=1.0,
        step=1.0,
        key="input_pixel_dist",
        help="Distancia en píxeles entre los extremos del patrón. Se actualiza automáticamente al calibrar sobre el video.",
    )

    real_dist = st.number_input(
        "Longitud real del patrón (m)",
        min_value=0.001,
        step=0.005,
        format="%.3f",
        key="input_real_dist",
        help="Longitud física real del patrón (ej: 0.100 m para el papel o regla de 10 cm).",
    )

    scale_est = float(pixel_dist) / float(real_dist) if float(real_dist) > 0 else 0
    st.caption(f"📏 **Factor de escala resultante:** `{scale_est:.2f} px/m`")

    st.subheader("Incertezas experimentales")
    pixel_uncert = st.number_input("Incerteza en píxeles (px)", min_value=0.0, value=2.0, step=0.5)
    real_uncert = st.number_input("Incerteza de la regla (m)", min_value=0.0, value=0.002, step=0.001, format="%.3f")

    st.header("🎯 Tracking de Visión")
    mode = st.selectbox("Método de tracking", options=["hsv", "yolo"], index=0)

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

    st.header("📋 Validación con Tracker")
    tracker_file = st.file_uploader("Archivo de Tracker (.txt / .csv)", type=["txt", "csv"], help="Exportación de Línea II para contraste automático de RMSE.")


def base_kwargs(video_path: str, tracker_path: Optional[str]) -> Dict[str, Any]:
    return dict(
        video_path=video_path,
        output_dir=OUTPUT_DIR,
        pixel_dist=float(pixel_dist),
        real_dist=float(real_dist),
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

tab_upload, tab_demo = st.tabs(["📤 Subir y calibrar video filmado", "🧪 Demo sintética"])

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
        cap = cv2.VideoCapture(active_video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        v_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        v_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_s = total_frames / fps if fps > 0 else 0.0

        st.caption(
            f"📹 **Video activo:** `{os.path.basename(active_video_path)}` | "
            f"**Resolución:** {v_width}x{v_height} | "
            f"**Cuadros:** {total_frames} | "
            f"**FPS:** {fps:.1f} | "
            f"**Duración:** {duration_s:.1f} s"
        )

        st.markdown("### 2. Calibración manual de escala por frame (2 clicks)")
        with st.expander("📐 Herramienta interactiva de calibración de escala", expanded=True):
            st.write(
                "1. Deslizá para elegir un cuadro donde el patrón de referencia (ej. el cartel de **10 cm**) esté visible y nítido.\n"
                "2. Hacé **dos clicks sobre la imagen**: el primero en el **extremo A (P1)** y el segundo en el **extremo B (P2)**.\n"
                "3. La distancia en píxeles y el factor de escala se calculan y aplican automáticamente."
            )

            c_slider, c_info = st.columns([3, 1])
            with c_slider:
                calib_frame_idx = st.slider(
                    "Seleccionar cuadro del video (Frame Scrubber):",
                    min_value=0,
                    max_value=max(0, total_frames - 1),
                    value=min(st.session_state.get("calib_frame_idx", 0), max(0, total_frames - 1)),
                    step=1,
                    key="calib_frame_slider",
                )
                st.session_state["calib_frame_idx"] = calib_frame_idx
            with c_info:
                st.metric("Cuadro actual", f"#{calib_frame_idx}", f"{calib_frame_idx / fps:.2f} s")

            # Extraer cuadro
            cap.set(cv2.CAP_PROP_POS_FRAMES, calib_frame_idx)
            ret, frame_bgr = cap.read()
            cap.release()

            if not ret or frame_bgr is None:
                st.error("No se pudo cargar el cuadro seleccionado del video.")
            else:
                pts = list(st.session_state.get("calib_points", []))

                # Mensaje de estado para guiar al usuario
                if len(pts) == 0:
                    st.info("👉 **Hacé click en el primer extremo (P1)** del patrón de referencia sobre la imagen.")
                elif len(pts) == 1:
                    st.info(f"👉 **P1 fijado en ({pts[0][0]}, {pts[0][1]})**. Ahora hacé click en el **segundo extremo (P2)**.")
                else:
                    d_px = float(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]))
                    st.success(
                        f"✅ **Patrón medido:** P1=({pts[0][0]}, {pts[0][1]}), P2=({pts[1][0]}, {pts[1][1]}) ➔ "
                        f"**{d_px:.1f} píxeles**."
                    )

                # Generar overlay visual sobre el cuadro
                vis_frame = frame_bgr.copy()
                if len(pts) >= 1:
                    cv2.circle(vis_frame, pts[0], 7, (0, 255, 255), -1)
                    cv2.circle(vis_frame, pts[0], 10, (0, 0, 0), 2)
                    cv2.putText(vis_frame, "P1", (pts[0][0] + 10, pts[0][1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                if len(pts) >= 2:
                    cv2.circle(vis_frame, pts[1], 7, (0, 255, 0), -1)
                    cv2.circle(vis_frame, pts[1], 10, (0, 0, 0), 2)
                    cv2.putText(vis_frame, "P2", (pts[1][0] + 10, pts[1][1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.line(vis_frame, pts[0], pts[1], (0, 255, 0), 3)

                    d_px = float(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]))
                    mx, my = (pts[0][0] + pts[1][0]) // 2, (pts[0][1] + pts[1][1]) // 2
                    cv2.putText(vis_frame, f"{d_px:.1f} px", (mx + 12, my - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

                vis_rgb = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)

                # Componente interactivo para capturar clicks sobre la imagen
                click = streamlit_image_coordinates(
                    vis_rgb,
                    use_column_width=True,
                    cursor="crosshair",
                    image_format="JPEG",
                    jpeg_quality=85,
                    key=f"calib_click_{calib_frame_idx}",
                )

                # Procesar click si ocurrió
                if click is not None:
                    ts = click.get("unix_time")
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

                        cur_pts = list(st.session_state.get("calib_points", []))
                        if len(cur_pts) >= 2:
                            # Reiniciar con el nuevo punto como P1
                            cur_pts = [(cx, cy)]
                        else:
                            cur_pts.append((cx, cy))

                        st.session_state["calib_points"] = cur_pts

                        if len(cur_pts) == 2:
                            calc_dist = float(np.hypot(cur_pts[1][0] - cur_pts[0][0], cur_pts[1][1] - cur_pts[0][1]))
                            st.session_state["input_pixel_dist"] = round(calc_dist, 1)

                        st.rerun()

                # Controles de puntos y ajuste de longitud física
                c_pts1, c_pts2, c_btn_rst = st.columns([1, 1, 1])
                with c_pts1:
                    p1_str = f"({pts[0][0]}, {pts[0][1]})" if len(pts) >= 1 else "No marcado"
                    st.caption(f"📍 **Extremo P1:** `{p1_str}`")
                with c_pts2:
                    p2_str = f"({pts[1][0]}, {pts[1][1]})" if len(pts) >= 2 else "No marcado"
                    st.caption(f"📍 **Extremo P2:** `{p2_str}`")
                with c_btn_rst:
                    if st.button("🔄 Reiniciar puntos", key="btn_clear_calib_pts"):
                        st.session_state["calib_points"] = []
                        st.session_state["last_click_ts"] = None
                        st.rerun()

                # Si ambos puntos están marcados, permitir ajustar la longitud real en cm
                if len(pts) == 2:
                    st.markdown("---")
                    c_cm, c_sc = st.columns([1, 2])
                    with c_cm:
                        cm_val = st.number_input(
                            "Longitud física del patrón (cm):",
                            min_value=0.5,
                            value=float(st.session_state.get("input_real_dist", 0.10) * 100.0),
                            step=1.0,
                            format="%.1f",
                            key="pattern_cm_input",
                            help="Ejemplo: si usaron un papel de 10 cm, ingresar 10.0.",
                        )
                        st.session_state["input_real_dist"] = cm_val / 100.0
                    with c_sc:
                        scale_val = st.session_state["input_pixel_dist"] / st.session_state["input_real_dist"]
                        st.metric(
                            "Factor de escala calibrado",
                            f"{scale_val:.2f} px/m",
                            f"{st.session_state['input_pixel_dist']:.1f} px / {st.session_state['input_real_dist']:.3f} m",
                        )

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
