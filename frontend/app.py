"""
Frontend Streamlit - Línea III (Grupo 6).

Interfaz mínima para ejecutar el pipeline de cinemática circular:
  - Subir un video filmado y procesarlo con parámetros de calibración.
  - Ejecutar la demo sintética sin subir nada.

Ejecución:
    streamlit run frontend/app.py
"""

import os
import sys
import tempfile
from typing import Any, Dict

import streamlit as st

# Asegurar importación de src (raíz del proyecto)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.pipeline import run_pipeline  # noqa: E402

UPLOAD_DIR = os.path.join(ROOT, "data", "videos", "uploads")
OUTPUT_DIR = os.path.join(ROOT, "data", "output")
DEMO_VIDEO = os.path.join(ROOT, "data", "videos", "movimiento_circular_sintetico.mp4")
DEMO_GROUND_TRUTH = os.path.join(ROOT, "data", "tracker", "sintetico_ground_truth.csv")

st.set_page_config(page_title="Agente de Cinemática - Línea III", page_icon="⚪️", layout="wide")


# --------------------------------------------------------------------------- #
# Utilidades de render
# --------------------------------------------------------------------------- #
def render_results(res: Dict[str, Any]) -> None:
    """Muestra las métricas y los artefactos generados por el pipeline."""
    st.success("✓ Procesamiento completado.")

    st.subheader("Resultados cinemáticos")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ω ajustada", f"{res['omega']:.4f} rad/s", f"± {res['sigma_omega']:.4f}")
    c2.metric("R² de θ(t)", f"{res['r_squared']:.6f}")
    c3.metric("Radio medio R", f"{res['r_mean']:.4f} m", f"± {res['sigma_r']:.4f}")
    c4.metric("Discrepancia Δaₙ", f"{res['disc_an_pct']:.2f} %", f"{res['disc_an']:.3f} m/s²")

    c5, c6, c7 = st.columns(3)
    c5.metric("aₙ (derivada)", f"{res['a_n_derivada']:.3f} m/s²")
    c6.metric("aₙ (ω²·R)", f"{res['a_n_cinematica']:.3f} m/s²")
    c7.metric("Puntos detectados", f"{res['n_detected']}/{res['n_frames']}")

    if res["perspective_valid"]:
        st.info(f"Perspectiva válida (r_min/r_max = {res['ellipticity_ratio']:.3f}).")
    else:
        st.warning(f"Perspectiva dudosa (r_min/r_max = {res['ellipticity_ratio']:.3f}). {res['perspective_message']}")

    comp = res.get("tracker_comparison")
    if comp:
        st.subheader("Validación vs. Tracker (Línea II)")
        r1, r2 = st.columns(2)
        r1.metric("RMSE en Radio", f"{comp['radio']['rmse']:.4f} m",
                  f"{comp['radio']['mean_relative_error_pct']:.2f} %")
        r2.metric("RMSE en ω", f"{comp['omega']['rmse']:.4f} rad/s",
                  f"{comp['omega']['mean_relative_error_pct']:.2f} %")

    st.subheader("Artefactos generados")
    left, right = st.columns(2)
    with left:
        st.caption("Dashboard de gráficos")
        if os.path.exists(res["dashboard_path"]):
            st.image(res["dashboard_path"], use_container_width=True)
    with right:
        st.caption("Video anotado con overlay vectorial")
        if os.path.exists(res["annotated_video_path"]):
            st.video(res["annotated_video_path"])


def run_with_progress(**kwargs: Any) -> Dict[str, Any]:
    """Ejecuta el pipeline mostrando una barra de progreso."""
    progress = st.progress(0.0, text="Iniciando...")

    def cb(msg: str, frac: float) -> None:
        progress.progress(min(max(frac, 0.0), 1.0), text=msg)

    try:
        res = run_pipeline(progress_cb=cb, **kwargs)
    finally:
        progress.empty()
    return res


# --------------------------------------------------------------------------- #
# Interfaz
# --------------------------------------------------------------------------- #
st.title("⚪️ Agente de Cinemática y Visión por Computadora")
st.caption("Grupo 6 · Movimiento Circular")

with st.sidebar:
    st.header("Parámetros")
    pixel_dist = st.number_input("Longitud del patrón (px)", min_value=1.0, value=240.0, step=1.0)
    real_dist = st.number_input("Longitud real del patrón (m)", min_value=0.001, value=0.20, step=0.01, format="%.3f")
    pixel_uncert = st.number_input("Incerteza en px", min_value=0.0, value=2.0, step=0.5)
    real_uncert = st.number_input("Incerteza de la regla (m)", min_value=0.0, value=0.002, step=0.001, format="%.3f")
    mode = st.selectbox("Método de tracking", options=["hsv", "yolo"], index=0)

    color_preset = "red"
    hsv_lower = hsv_upper = None
    if mode == "hsv":
        color_preset = st.selectbox(
            "Color del marcador",
            options=["red", "orange", "green", "blue", "custom"],
            index=0,
            help="Para la rueda con punto rojo, seleccionar 'red' (activa máscara dual automática)."
        )
        if color_preset == "custom":
            st.markdown("**Rango HSV personalizado**")
            h_lo, s_lo, v_lo = st.columns(3)
            lower = [h_lo.number_input("H↓", 0, 179, 10), s_lo.number_input("S↓", 0, 255, 100), v_lo.number_input("V↓", 0, 255, 100)]
            h_hi, s_hi, v_hi = st.columns(3)
            upper = [h_hi.number_input("H↑", 0, 179, 35), s_hi.number_input("S↑", 0, 255, 255), v_hi.number_input("V↑", 0, 255, 255)]
            hsv_lower, hsv_upper = tuple(lower), tuple(upper)

    tracker_file = st.file_uploader("Archivo de Tracker (opcional, .txt/.csv)", type=["txt", "csv"])


def base_kwargs(video_path: str, tracker_path):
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


def save_tracker_file() -> str | None:
    if tracker_file is None:
        return None
    path = os.path.join(UPLOAD_DIR, tracker_file.name)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(tracker_file.getbuffer())
    return path


tab_upload, tab_demo = st.tabs(["📤 Subir video", "🧪 Demo sintética"])

with tab_upload:
    uploaded = st.file_uploader("Video filmado (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
    if st.button("Procesar video", type="primary", disabled=uploaded is None):
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        video_path = os.path.join(UPLOAD_DIR, uploaded.name)
        with open(video_path, "wb") as fh:
            fh.write(uploaded.getbuffer())
        try:
            res = run_with_progress(**base_kwargs(video_path, save_tracker_file()))
            render_results(res)
        except Exception as exc:  # noqa: BLE001
            st.error(f"No se pudo procesar el video: {exc}")
    elif uploaded is None:
        st.info("Subí un video y presioná **Procesar video**.")

with tab_demo:
    st.write(
        "Corre el pipeline completo sobre un video sintético de movimiento circular "
        "(R = 0.25 m, ω = 3.50 rad/s) y lo valida contra su ground truth."
    )
    if st.button("Ejecutar demo sintética", type="primary"):
        from scripts.generate_synthetic_video import generate_synthetic_circular_video

        with st.spinner("Generando video sintético..."):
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
            render_results(res)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Falló la demo: {exc}")
