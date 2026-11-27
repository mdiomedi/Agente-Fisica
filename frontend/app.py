"""
Frontend Streamlit - Línea III (Grupo 6).

Interfaz moderna e intuitiva para ejecutar el pipeline de cinemática circular:
  - Flujo guiado en pasos: cargar video -> calibrar escala (2 clics) + vista previa HSV en vivo -> analizar -> resultados.
  - Panel de resultados organizado en pestañas (video anotado, dashboard completo, validación vs. Tracker).
  - Demo sintética interactiva con calibración automática y parámetros configurables.

Ejecución:
    streamlit run frontend/app.py
"""

import importlib.util
import os
import sys
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

# Asegurar importación de src (raíz del proyecto)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.calibration import calculate_scale  # noqa: E402
from src.pipeline import run_pipeline  # noqa: E402
from src.tracking import (  # noqa: E402
    auto_detect_marker_hsv,
    detect_marker_hsv,
    get_color_mask,
    sample_hsv_at_point,
)

UPLOAD_DIR = os.path.join(ROOT, "data", "videos", "uploads")
OUTPUT_DIR = os.path.join(ROOT, "data", "output")
DEMO_VIDEO = os.path.join(ROOT, "data", "videos", "movimiento_circular_sintetico.mp4")
DEMO_GROUND_TRUTH = os.path.join(ROOT, "data", "tracker", "sintetico_ground_truth.csv")
HAS_YOLO = importlib.util.find_spec("ultralytics") is not None

COLOR_PRESET_OPTIONS = {
    "red": "🔴 Rojo (rueda / marca roja)",
    "orange": "🟠 Naranja (alto contraste)",
    "green": "🟢 Verde flúor",
    "blue": "🔵 Azul",
    "custom": "🎨 Personalizado (rango HSV)",
}

st.set_page_config(
    page_title="Agente de Cinemática y Visión",
    page_icon="🌀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Estilos CSS modernos (limpios y sobrios para laboratorio)
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 3.6rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
    }

    /* Hero superior */
    .hero-card {
        background: linear-gradient(135deg, rgba(56, 189, 248, 0.14) 0%, rgba(99, 102, 241, 0.10) 55%, rgba(17, 24, 39, 0.95) 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 1.35rem 1.6rem;
        margin-top: 0.25rem;
        margin-bottom: 1.15rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.25rem 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        font-size: 0.95rem;
        color: #94A3B8;
        margin: 0;
    }

    /* Barra de pasos (stepper) */
    .stepper {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.65rem;
        margin: 0.6rem 0 1.25rem 0;
    }
    .step-item {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        padding: 0.65rem 0.85rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.16);
        background: rgba(17, 24, 39, 0.75);
        font-size: 0.86rem;
        color: #94A3B8;
    }
    .step-item.active {
        border-color: rgba(56, 189, 248, 0.65);
        background: rgba(56, 189, 248, 0.12);
        color: #F8FAFC;
        font-weight: 600;
    }
    .step-item.done {
        border-color: rgba(34, 197, 94, 0.45);
        background: rgba(34, 197, 94, 0.10);
        color: #DCFCE7;
    }
    .step-num {
        width: 24px;
        height: 24px;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.78rem;
        font-weight: 700;
        flex-shrink: 0;
        background: rgba(148, 163, 184, 0.18);
        color: #CBD5E1;
    }
    .step-item.active .step-num {
        background: #38BDF8;
        color: #0B1120;
    }
    .step-item.done .step-num {
        background: #22C55E;
        color: #052E16;
    }

    /* Tira de metadatos del video */
    .meta-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin: 0.55rem 0 1rem 0;
    }
    .meta-chip {
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 999px;
        padding: 0.28rem 0.75rem;
        font-size: 0.82rem;
        color: #CBD5E1;
    }
    .meta-chip b {
        color: #F8FAFC;
    }

    /* Tarjetas de métricas Streamlit */
    div[data-testid="stMetric"] {
        background: rgba(17, 24, 39, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        transition: border-color 0.2s ease;
    }
    div[data-testid="stMetric"]:hover {
        border-color: rgba(56, 189, 248, 0.45);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.82rem;
        color: #94A3B8;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.4rem;
        font-weight: 700;
        color: #F8FAFC;
    }

    /* Pill de estado */
    .status-pill {
        padding: 0.65rem 0.9rem;
        border-radius: 10px;
        font-size: 0.88rem;
        margin-bottom: 0.75rem;
        border: 1px solid transparent;
    }
    .status-ok {
        background: rgba(34, 197, 94, 0.12);
        border-color: rgba(34, 197, 94, 0.35);
        color: #BBF7D0;
    }
    .status-warn {
        background: rgba(245, 158, 11, 0.12);
        border-color: rgba(245, 158, 11, 0.35);
        color: #FDE68A;
    }
    .status-info {
        background: rgba(56, 189, 248, 0.12);
        border-color: rgba(56, 189, 248, 0.35);
        color: #BAE6FD;
    }

    /* Pestañas principales más limpias */
    button[data-baseweb="tab"] {
        font-weight: 600;
        padding: 0.55rem 1rem;
    }

    /* Zona amplia de arrastrar y soltar para subir video (solo área principal) */
    section[data-testid="stMain"] section[data-testid="stFileUploaderDropzone"] {
        border: 2px dashed rgba(56, 189, 248, 0.45);
        border-radius: 14px;
        background: rgba(17, 24, 39, 0.72);
        padding: 2rem 1.5rem;
        min-height: 145px;
        transition: border-color 0.2s ease, background-color 0.2s ease, transform 0.15s ease;
    }
    section[data-testid="stMain"] section[data-testid="stFileUploaderDropzone"]:hover {
        border-color: #38BDF8;
        background: rgba(56, 189, 248, 0.10);
    }
    section[data-testid="stMain"] section[data-testid="stFileUploaderDropzone"] button {
        border-radius: 8px;
        border-color: rgba(56, 189, 248, 0.55);
        font-weight: 600;
    }

    @media (max-width: 900px) {
        .stepper {
            grid-template-columns: repeat(2, 1fr);
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Inicialización de Session State
# --------------------------------------------------------------------------- #
DEFAULTS = {
    "calib_pixel_dist": 240.0,
    "calib_real_dist": 0.10,
    "calib_p1": None,
    "calib_p2": None,
    "calib_target": "P1",
    "calib_frame_idx": 0,
    "last_click_ts": None,
    "active_video_name": None,
    "pipeline_results": None,
    "demo_results": None,
    "ui_color_preset": "red",
    "hsv_h_lo": 10,
    "hsv_s_lo": 100,
    "hsv_v_lo": 100,
    "hsv_h_hi": 35,
    "hsv_s_hi": 255,
    "hsv_v_hi": 255,
    "color_pick_info": None,
    "_pending_color_update": None,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# Aplicar actualizaciones de color (auto-detección o cuentagotas) antes de crear widgets del sidebar
_pending = st.session_state.get("_pending_color_update")
if _pending is not None:
    st.session_state["ui_color_preset"] = _pending["color_preset"]
    lo = _pending["hsv_lower"]
    hi = _pending["hsv_upper"]
    st.session_state["hsv_h_lo"], st.session_state["hsv_s_lo"], st.session_state["hsv_v_lo"] = int(lo[0]), int(lo[1]), int(lo[2])
    st.session_state["hsv_h_hi"], st.session_state["hsv_s_hi"], st.session_state["hsv_v_hi"] = int(hi[0]), int(hi[1]), int(hi[2])
    st.session_state["color_pick_info"] = _pending.get("info")
    st.session_state["_pending_color_update"] = None


# --------------------------------------------------------------------------- #
# Utilidades de UI y vista previa HSV
# --------------------------------------------------------------------------- #
def render_stepper(has_video: bool, is_calibrated: bool, has_results: bool) -> None:
    """Dibuja la barra de progreso de los 4 pasos del flujo principal."""
    states = [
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
        (
            "done" if has_results else "pending",
            "✓" if has_results else "4",
            "Resultados",
        ),
    ]
    items_html = "".join(
        f'<div class="step-item {state}">'
        f'<span class="step-num">{icon}</span>'
        f"<span>{label}</span>"
        f"</div>"
        for state, icon, label in states
    )
    st.markdown(f'<div class="stepper">{items_html}</div>', unsafe_allow_html=True)


def build_hsv_preview(
    frame_bgr: np.ndarray,
    color_preset: str,
    hsv_lower: Optional[Tuple[int, int, int]],
    hsv_upper: Optional[Tuple[int, int, int]],
) -> Tuple[np.ndarray, Optional[Tuple[float, float, float, float]]]:
    """
    Genera una imagen de vista previa resaltando la máscara HSV y el centroide detectado.
    Permite validar antes de procesar todo el video que el color del marcador se detecta bien.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lower_arr = np.array(hsv_lower, dtype=np.uint8) if hsv_lower is not None else None
    upper_arr = np.array(hsv_upper, dtype=np.uint8) if hsv_upper is not None else None
    preset_arg = None if color_preset == "custom" else color_preset

    mask = get_color_mask(hsv, color_preset=preset_arg, hsv_lower=lower_arr, hsv_upper=upper_arr)
    det = detect_marker_hsv(
        frame_bgr,
        hsv_lower=lower_arr,
        hsv_upper=upper_arr,
        color_preset=preset_arg,
    )

    # Fondo atenuado + píxeles detectados resaltados en cian brillante
    preview = (frame_bgr.astype(np.float32) * 0.35).astype(np.uint8)
    preview[mask > 0] = (248, 189, 56)  # BGR de #38BDF8

    if det is not None:
        cx, cy, area, _ = det
        c_int = (int(round(cx)), int(round(cy)))
        radius = max(10, int(round(np.sqrt(area / np.pi))) + 4)
        cv2.circle(preview, c_int, radius, (80, 255, 120), 2)
        cv2.drawMarker(preview, c_int, (80, 255, 120), cv2.MARKER_CROSS, 18, 2)

    return cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), det


def render_results(res: Dict[str, Any], key_prefix: str = "main") -> None:
    """Panel moderno de resultados en pestañas con unidades SI e incertezas explícitas."""
    det_ratio = (res["n_detected"] / res["n_frames"] * 100.0) if res["n_frames"] > 0 else 0.0

    # Banners de diagnóstico rápido
    b1, b2 = st.columns(2)
    with b1:
        if res["perspective_valid"]:
            st.markdown(
                f'<div class="status-pill status-ok">✅ <b>Perspectiva válida:</b> '
                f'relación r_min / r_max = <b>{res["ellipticity_ratio"]:.3f}</b> (círculo plano)</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="status-pill status-warn">⚠️ <b>Alerta de perspectiva:</b> '
                f'r_min / r_max = <b>{res["ellipticity_ratio"]:.3f}</b>. {res["perspective_message"]}</div>',
                unsafe_allow_html=True,
            )
    with b2:
        pill_cls = "status-ok" if det_ratio >= 90.0 else "status-warn"
        pill_icon = "✅" if det_ratio >= 90.0 else "⚠️"
        st.markdown(
            f'<div class="status-pill {pill_cls}">{pill_icon} <b>Seguimiento:</b> '
            f'<b>{res["n_detected"]}/{res["n_frames"]}</b> cuadros detectados ({det_ratio:.1f} %) '
            f'· <b>Δaₙ = {res["disc_an_pct"]:.2f} %</b></div>',
            unsafe_allow_html=True,
        )

    # Tarjetas KPI con unidades e incertezas explícitas (regla de cátedra)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Velocidad angular ω",
        f"{res['omega']:.4f} rad/s",
        f"± {res['sigma_omega']:.4f} rad/s · R² = {res['r_squared']:.5f}",
        delta_color="off",
    )
    c2.metric(
        "Radio medio R",
        f"{res['r_mean']:.4f} m",
        f"± {res['sigma_r']:.4f} m",
        delta_color="off",
    )
    c3.metric(
        "Aceleración centrípeta aₙ",
        f"{res['a_n_derivada']:.3f} m/s²",
        f"ω²·R = {res['a_n_cinematica']:.3f} m/s² (Δ = {res['disc_an_pct']:.2f} %)",
        delta_color="off",
    )
    c4.metric(
        "Escala calibrada S",
        f"{res['scale']:.1f} px/m",
        f"± {res['sigma_scale']:.1f} px/m",
        delta_color="off",
    )

    # Sub-pestañas para mantener los artefactos grandes y legibles
    sub_vid, sub_dash, sub_tracker = st.tabs(
        ["🎬 Video anotado", "📊 Dashboard cinemático", "📋 Validación vs. Tracker"]
    )

    with sub_vid:
        vid_path = res.get("annotated_video_path")
        if vid_path and os.path.exists(vid_path) and os.path.getsize(vid_path) > 0:
            with open(vid_path, "rb") as vf:
                video_bytes = vf.read()
            v_col, info_col = st.columns([2.2, 1])
            with v_col:
                st.video(video_bytes, format="video/mp4")
            with info_col:
                st.markdown("#### Referencias del video")
                st.markdown(
                    "- 🟢 **Vector verde:** velocidad tangencial $\\vec{v}_t$\n"
                    "- 🔴 **Vector rojo:** aceleración centrípeta $\\vec{a}_n$\n"
                    "- ⚪ **Trazo continuo:** trayectoria medida y centro de giro $(x_c, y_c)$"
                )
                st.markdown("---")
                st.markdown(
                    f"**Centro ajustado (Kåsa):**\n"
                    f"- $x_c = {res['xc']:.4f}\\,\\text{{m}}$\n"
                    f"- $y_c = {res['yc']:.4f}\\,\\text{{m}}$\n"
                    f"- **FPS:** `{res['fps']:.1f}` · **Resolución:** `{res['width']}×{res['height']}`"
                )
                st.download_button(
                    label="⬇️ Descargar video anotado (.mp4)",
                    data=video_bytes,
                    file_name=os.path.basename(vid_path),
                    mime="video/mp4",
                    use_container_width=True,
                    key=f"dl_vid_{key_prefix}_{os.path.basename(vid_path)}",
                )
        else:
            st.warning("El video anotado no está disponible o no se pudo generar.")

    with sub_dash:
        dash_path = res.get("dashboard_path")
        if dash_path and os.path.exists(dash_path):
            st.image(dash_path, use_container_width=True)
            with open(dash_path, "rb") as df_f:
                st.download_button(
                    label="⬇️ Descargar dashboard de alta resolución (.png)",
                    data=df_f.read(),
                    file_name=os.path.basename(dash_path),
                    mime="image/png",
                    key=f"dl_dash_{key_prefix}_{os.path.basename(dash_path)}",
                )
        else:
            st.warning("El dashboard gráfico no está disponible.")

    with sub_tracker:
        comp = res.get("tracker_comparison")
        if not comp:
            st.info(
                "No se cargó un archivo de referencia de **Tracker**. "
                "Podés subir el `.txt` o `.csv` desde la barra lateral para calcular RMSE, MAE y residuos automáticamente."
            )
        else:
            r_comp = comp["radio"]
            w_comp = comp["omega"]

            st.caption(
                f"Comparación sincronizada sobre **{r_comp['n_points_compared']} cuadros** "
                f"en una ventana común de **{r_comp['t_span_seconds']:.2f} s**."
            )
            t1, t2, t3, t4 = st.columns(4)
            t1.metric("RMSE en Radio R", f"{r_comp['rmse']:.4f} m", f"MAE: {r_comp['mae']:.4f} m", delta_color="off")
            t2.metric(
                "Error relativo medio (R)",
                f"{r_comp['mean_relative_error_pct']:.2f} %",
                f"Sesgo: {r_comp['bias']:+.4f} m",
                delta_color="off",
            )
            t3.metric("RMSE en ω", f"{w_comp['rmse']:.4f} rad/s", f"MAE: {w_comp['mae']:.4f} rad/s", delta_color="off")
            t4.metric(
                "Error relativo medio (ω)",
                f"{w_comp['mean_relative_error_pct']:.2f} %",
                f"Sesgo: {w_comp['bias']:+.4f} rad/s",
                delta_color="off",
            )

            # Gráficos interactivos de residuos (Agente - Tracker)
            g1, g2 = st.columns(2)
            with g1:
                st.markdown("**Residuos de Radio: ΔR(t) = R_agente − R_tracker [m]**")
                df_res_r = pd.DataFrame({"t [s]": r_comp["t_common"], "ΔR [m]": r_comp["residuals"]}).set_index("t [s]")
                st.line_chart(df_res_r, height=230)
            with g2:
                st.markdown("**Residuos de Velocidad Angular: Δω(t) [rad/s]**")
                df_res_w = pd.DataFrame({"t [s]": w_comp["t_common"], "Δω [rad/s]": w_comp["residuals"]}).set_index("t [s]")
                st.line_chart(df_res_w, height=230)


def run_with_progress(**kwargs: Any) -> Dict[str, Any]:
    """Ejecuta el pipeline mostrando una barra de progreso limpia."""
    progress = st.progress(0.0, text="Iniciando pipeline cinemático...")

    def cb(msg: str, frac: float) -> None:
        progress.progress(min(max(frac, 0.0), 1.0), text=msg)

    try:
        res = run_pipeline(progress_cb=cb, **kwargs)
    finally:
        progress.empty()
    return res


def save_tracker_file(uploaded_tracker: Any) -> Optional[str]:
    if uploaded_tracker is None:
        return None
    path = os.path.join(UPLOAD_DIR, uploaded_tracker.name)
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(uploaded_tracker.getbuffer())
    return path


# --------------------------------------------------------------------------- #
# Barra Lateral (Sidebar) - Limpia y priorizada
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### 🎛️ Configuración")

    mode_label = st.radio(
        "Método de seguimiento",
        options=["Color HSV (sub-píxel)", "Red neuronal YOLO"],
        index=0,
        help="HSV es el método recomendado para marcas de color (más rápido y preciso). YOLO sirve para objetos complejos sin marca de color.",
    )
    mode = "hsv" if mode_label.startswith("Color") else "yolo"

    color_preset = st.session_state["ui_color_preset"]
    hsv_lower = hsv_upper = None
    if mode == "hsv":
        color_preset = st.selectbox(
            "Color del marcador",
            options=list(COLOR_PRESET_OPTIONS.keys()),
            format_func=lambda k: COLOR_PRESET_OPTIONS[k],
            key="ui_color_preset",
            help="Elegí el color manualmente o usá los botones 'Auto-detectar color' / 'Elegir con clic' en el Paso 2.",
        )
        if color_preset == "custom":
            st.caption("Rango HSV personalizado")
            h_lo, s_lo, v_lo = st.columns(3)
            lower = [
                h_lo.number_input("H↓", min_value=0, max_value=179, key="hsv_h_lo"),
                s_lo.number_input("S↓", min_value=0, max_value=255, key="hsv_s_lo"),
                v_lo.number_input("V↓", min_value=0, max_value=255, key="hsv_v_lo"),
            ]
            h_hi, s_hi, v_hi = st.columns(3)
            upper = [
                h_hi.number_input("H↑", min_value=0, max_value=179, key="hsv_h_hi"),
                s_hi.number_input("S↑", min_value=0, max_value=255, key="hsv_s_hi"),
                v_hi.number_input("V↑", min_value=0, max_value=255, key="hsv_v_hi"),
            ]
            hsv_lower, hsv_upper = tuple(lower), tuple(upper)
    else:
        if not HAS_YOLO:
            st.warning("`ultralytics` no está instalado en este entorno. Usá **Color HSV** o instalá `ultralytics` para activar YOLO.")
        else:
            st.info("YOLO usa `yolov8n.pt`. Para marcas de color en la rueda, **Color HSV** ofrece mayor precisión sub-píxel.")

    st.divider()

    st.markdown("### 📏 Escala activa")
    pixel_dist = st.number_input(
        "Patrón en píxeles (px)",
        min_value=1.0,
        value=float(st.session_state["calib_pixel_dist"]),
        step=1.0,
        help="Se completa automáticamente al hacer los 2 clics sobre el video.",
    )
    st.session_state["calib_pixel_dist"] = float(pixel_dist)

    real_dist = st.number_input(
        "Longitud real del patrón (m)",
        min_value=0.001,
        value=float(st.session_state["calib_real_dist"]),
        step=0.005,
        format="%.3f",
        help="Ejemplo: 0.100 m para un cartel o regla de 10 cm.",
    )
    st.session_state["calib_real_dist"] = float(real_dist)

    st.divider()

    st.markdown("### 📋 Comparar con Tracker")
    tracker_file = st.file_uploader(
        "Archivo de Tracker (.txt / .csv)",
        type=["txt", "csv"],
        help="Opcional: cargá los datos exportados de Tracker para calcular RMSE, MAE y residuos.",
    )

    with st.expander("🔧 Ajustes avanzados (incertezas y filtro)", expanded=False):
        pixel_uncert = st.number_input("Incerteza en píxeles σ_px (px)", min_value=0.0, value=2.0, step=0.5)
        real_uncert = st.number_input("Incerteza de la regla σ_L (m)", min_value=0.0, value=0.002, step=0.001, format="%.3f")
        savgol_window = st.slider(
            "Ventana Savitzky-Golay (cuadros impares)",
            min_value=5,
            max_value=41,
            value=15,
            step=2,
            help="Mayor ventana = señal más suave. Recomendado ~15 cuadros a 30 FPS.",
        )
        savgol_polyorder = st.slider(
            "Orden polinomial del filtro",
            min_value=2,
            max_value=5,
            value=3,
            step=1,
        )

    # Mostrar escala propagada con incerteza al pie del sidebar
    scale_est, sigma_scale_est = calculate_scale(
        pixel_distance=float(pixel_dist),
        real_distance_meters=float(real_dist),
        pixel_uncertainty=float(pixel_uncert),
        real_uncertainty_meters=float(real_uncert),
    )
    st.caption(f"📐 Escala actual: **({scale_est:.1f} ± {sigma_scale_est:.1f}) px/m**")


# --------------------------------------------------------------------------- #
# Encabezado Hero
# --------------------------------------------------------------------------- #
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🌀 Agente de Cinemática y Visión por Computadora</div>
        <p class="hero-subtitle">
            Seguimiento sub-píxel, calibración con propagación de incertezas, análisis vectorial (MCU/MCUV) y validación automática frente a Tracker.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_upload, tab_demo, tab_guide = st.tabs(
    ["🎬 Analizar video real", "🧪 Demo sintética interactiva", "📖 Guía rápida"]
)

# --------------------------------------------------------------------------- #
# PESTAÑA 1: Analizar video filmado
# --------------------------------------------------------------------------- #
with tab_upload:
    existing_uploads = []
    if os.path.exists(UPLOAD_DIR):
        existing_uploads = sorted(
            f for f in os.listdir(UPLOAD_DIR) if f.lower().endswith((".mp4", ".avi", ".mov"))
        )

    selected_existing = None
    if existing_uploads:
        c_up, c_exist = st.columns([2.2, 1], gap="large")
        with c_up:
            uploaded = st.file_uploader(
                "📂 Arrastrá y soltá tu video aquí, o seleccionalo con el botón (.mp4, .avi, .mov)",
                type=["mp4", "avi", "mov"],
                help="Podés arrastrar el archivo directo desde tu carpeta sobre el recuadro punteado o usar el botón Browse files (hasta 1 GB).",
            )
        with c_exist:
            selected_existing = st.selectbox(
                "O reutilizá un video ya cargado:",
                options=["(Seleccionar)"] + existing_uploads,
                index=0,
            )
    else:
        uploaded = st.file_uploader(
            "📂 Arrastrá y soltá tu video aquí, o seleccionalo con el botón (.mp4, .avi, .mov)",
            type=["mp4", "avi", "mov"],
            help="Podés arrastrar el archivo directo desde tu carpeta sobre el recuadro punteado o usar el botón Browse files (hasta 1 GB).",
        )

    active_video_path = None
    if uploaded is not None:
        os.makedirs(UPLOAD_DIR, exist_ok=True)
        active_video_path = os.path.join(UPLOAD_DIR, uploaded.name)
        if not os.path.exists(active_video_path) or os.path.getsize(active_video_path) != uploaded.size:
            with open(active_video_path, "wb") as fh:
                fh.write(uploaded.getbuffer())
    elif selected_existing and selected_existing != "(Seleccionar)":
        active_video_path = os.path.join(UPLOAD_DIR, selected_existing)

    # Si cambió el video activo, limpiar calibración y resultados previos
    current_name = os.path.basename(active_video_path) if active_video_path else None
    if current_name != st.session_state.get("active_video_name"):
        st.session_state["active_video_name"] = current_name
        st.session_state["calib_p1"] = None
        st.session_state["calib_p2"] = None
        st.session_state["calib_target"] = "P1"
        st.session_state["calib_frame_idx"] = 0
        st.session_state["last_click_ts"] = None
        st.session_state["pipeline_results"] = None
        st.session_state["color_pick_info"] = None

    has_video = bool(active_video_path and os.path.exists(active_video_path))
    is_calibrated = st.session_state["calib_p1"] is not None and st.session_state["calib_p2"] is not None
    has_results = st.session_state["pipeline_results"] is not None

    render_stepper(has_video=has_video, is_calibrated=is_calibrated, has_results=has_results)

    if not has_video:
        st.markdown(
            '<div class="status-pill status-info">'
            '👋 <b>Para empezar:</b> subí un video arriba o probá primero la pestaña '
            '<b>🧪 Demo sintética interactiva</b> para ver el pipeline completo con un clic.'
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        cap = cv2.VideoCapture(active_video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        v_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        v_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_s = total_frames / fps if fps > 0 else 0.0

        st.markdown(
            f'<div class="meta-strip">'
            f'<span class="meta-chip">📹 <b>{os.path.basename(active_video_path)}</b></span>'
            f'<span class="meta-chip">🖥️ <b>{v_width} × {v_height}</b> px</span>'
            f'<span class="meta-chip">🎞️ <b>{total_frames}</b> cuadros</span>'
            f'<span class="meta-chip">⏱️ <b>{fps:.1f}</b> FPS ({duration_s:.1f} s)</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

        # Paso 2: Calibración interactiva + Vista previa HSV en vivo
        with st.expander("📐 Paso 2 · Calibración de escala (2 clics) y vista previa de tracking", expanded=not has_results):
            max_frame = max(0, total_frames - 1)
            cur_frame = min(st.session_state["calib_frame_idx"], max_frame)

            # Controles rápidos de navegación de cuadros
            n1, n2, n3, n4, n5, n6 = st.columns([0.55, 0.55, 3.2, 0.55, 0.55, 1.0])
            with n1:
                if st.button("⏮ -10", use_container_width=True, key="f_m10"):
                    st.session_state["calib_frame_idx"] = max(0, cur_frame - 10)
                    st.rerun()
            with n2:
                if st.button("◀ -1", use_container_width=True, key="f_m1"):
                    st.session_state["calib_frame_idx"] = max(0, cur_frame - 1)
                    st.rerun()
            with n3:
                new_frame = st.slider(
                    "Cuadro del video",
                    min_value=0,
                    max_value=max_frame,
                    value=cur_frame,
                    step=1,
                    label_visibility="collapsed",
                )
                if new_frame != cur_frame:
                    st.session_state["calib_frame_idx"] = new_frame
                    cur_frame = new_frame
            with n4:
                if st.button("+1 ▶", use_container_width=True, key="f_p1"):
                    st.session_state["calib_frame_idx"] = min(max_frame, cur_frame + 1)
                    st.rerun()
            with n5:
                if st.button("+10 ⏭", use_container_width=True, key="f_p10"):
                    st.session_state["calib_frame_idx"] = min(max_frame, cur_frame + 10)
                    st.rerun()
            with n6:
                st.markdown(f"**#{cur_frame}** · `{cur_frame / fps:.2f} s`")

            cap.set(cv2.CAP_PROP_POS_FRAMES, cur_frame)
            ret, frame_bgr = cap.read()
            cap.release()

            if not ret or frame_bgr is None:
                st.error("No se pudo leer el cuadro seleccionado del video.")
            else:
                p1 = st.session_state["calib_p1"]
                p2 = st.session_state["calib_p2"]
                target = st.session_state["calib_target"]

                col_canvas, col_controls = st.columns([1.75, 1.0], gap="large")

                with col_canvas:
                    if target == "COLOR":
                        st.markdown(
                            '<div class="status-pill status-info">💧 <b>Modo cuentagotas activo:</b> hacé clic directo sobre el marcador/pelotita en la imagen para copiar su color HSV automáticamente.</div>',
                            unsafe_allow_html=True,
                        )
                    elif p1 is None:
                        st.markdown(
                            '<div class="status-pill status-info">👉 <b>Clic 1 de 2:</b> marcá el primer extremo (<b>P1</b>) del patrón de medida sobre la imagen.</div>',
                            unsafe_allow_html=True,
                        )
                    elif p2 is None:
                        st.markdown(
                            f'<div class="status-pill status-info">👉 <b>Clic 2 de 2:</b> P1 fijado en {p1}. Marcá el segundo extremo (<b>P2</b>).</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        d_now = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                        st.markdown(
                            f'<div class="status-pill status-ok">✅ <b>Calibración lista:</b> distancia medida = <b>{d_now:.1f} px</b> (próximo clic mueve <b>{target}</b>).</div>',
                            unsafe_allow_html=True,
                        )

                    vis_frame = frame_bgr.copy()
                    if p1 is not None:
                        cv2.circle(vis_frame, p1, 7, (0, 230, 255), -1)
                        cv2.circle(vis_frame, p1, 11, (15, 23, 42), 2)
                        cv2.putText(vis_frame, "P1", (p1[0] + 12, p1[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 255), 2)
                    if p2 is not None:
                        cv2.circle(vis_frame, p2, 7, (80, 255, 120), -1)
                        cv2.circle(vis_frame, p2, 11, (15, 23, 42), 2)
                        cv2.putText(vis_frame, "P2", (p2[0] + 12, p2[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 255, 120), 2)
                    if p1 is not None and p2 is not None:
                        cv2.line(vis_frame, p1, p2, (80, 255, 120), 3)
                        d_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                        mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                        cv2.putText(vis_frame, f"{d_px:.1f} px", (mx + 12, my - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 120), 2)

                    click = streamlit_image_coordinates(
                        cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB),
                        use_column_width=True,
                        cursor="crosshair",
                        image_format="JPEG",
                        jpeg_quality=85,
                        key="calib_click_canvas",
                    )

                    if click is not None and "unix_time" in click:
                        ts = click["unix_time"]
                        if ts != st.session_state["last_click_ts"]:
                            st.session_state["last_click_ts"] = ts
                            orig_h, orig_w = frame_bgr.shape[:2]
                            rend_w = click.get("width", orig_w)
                            rend_h = click.get("height", orig_h)
                            if rend_w and rend_h and rend_w > 0 and rend_h > 0:
                                cx = int(round(click["x"] * (orig_w / float(rend_w))))
                                cy = int(round(click["y"] * (orig_h / float(rend_h))))
                            else:
                                cx, cy = int(round(click["x"])), int(round(click["y"]))
                            cx = max(0, min(orig_w - 1, cx))
                            cy = max(0, min(orig_h - 1, cy))

                            if st.session_state["calib_target"] == "COLOR":
                                sampled = sample_hsv_at_point(frame_bgr, cx, cy)
                                med = sampled["median_hsv"]
                                sampled["info"] = f"Color tomado en ({cx}, {cy}) · HSV mediano {med}"
                                st.session_state["_pending_color_update"] = sampled
                                # Volver automáticamente a calibración de P1/P2 si falta completar
                                st.session_state["calib_target"] = (
                                    "P1" if st.session_state["calib_p1"] is None else "P2"
                                )
                            elif st.session_state["calib_target"] == "P1":
                                st.session_state["calib_p1"] = (cx, cy)
                                if st.session_state["calib_p2"] is None:
                                    st.session_state["calib_target"] = "P2"
                            else:
                                st.session_state["calib_p2"] = (cx, cy)

                            p1_c, p2_c = st.session_state["calib_p1"], st.session_state["calib_p2"]
                            if p1_c is not None and p2_c is not None:
                                st.session_state["calib_pixel_dist"] = round(
                                    float(np.hypot(p2_c[0] - p1_c[0], p2_c[1] - p1_c[1])), 1
                                )
                            st.rerun()

                with col_controls:
                    st.markdown("##### 🎯 Puntos del patrón")
                    b_p1, b_p2, b_rst = st.columns(3)
                    with b_p1:
                        if st.button("P1", type="primary" if target == "P1" else "secondary", use_container_width=True):
                            st.session_state["calib_target"] = "P1"
                            st.rerun()
                    with b_p2:
                        if st.button("P2", type="primary" if target == "P2" else "secondary", use_container_width=True):
                            st.session_state["calib_target"] = "P2"
                            st.rerun()
                    with b_rst:
                        if st.button("🔄 Reset", use_container_width=True):
                            st.session_state["calib_p1"] = None
                            st.session_state["calib_p2"] = None
                            st.session_state["calib_target"] = "P1"
                            st.session_state["last_click_ts"] = None
                            st.rerun()

                    cm_val = st.number_input(
                        "Longitud real del patrón (cm)",
                        min_value=0.5,
                        value=float(st.session_state["calib_real_dist"] * 100.0),
                        step=1.0,
                        format="%.1f",
                        help="Por ejemplo: 10.0 cm para la marca o regla de referencia.",
                    )
                    st.session_state["calib_real_dist"] = cm_val / 100.0

                    s_now, s_err = calculate_scale(
                        pixel_distance=float(st.session_state["calib_pixel_dist"]),
                        real_distance_meters=float(st.session_state["calib_real_dist"]),
                        pixel_uncertainty=float(pixel_uncert),
                        real_uncertainty_meters=float(real_uncert),
                    )
                    st.metric(
                        "Escala calibrada",
                        f"{s_now:.1f} px/m",
                        f"± {s_err:.1f} px/m ({st.session_state['calib_pixel_dist']:.1f} px / {cm_val:.1f} cm)",
                        delta_color="off",
                    )

                    st.markdown("---")
                    st.markdown("##### 🔍 Vista previa de detección en vivo")
                    if mode == "hsv":
                        bc1, bc2 = st.columns(2)
                        with bc1:
                            if st.button("✨ Auto-detectar", use_container_width=True, help="Analiza el movimiento del video y configura el color HSV automáticamente."):
                                with st.spinner("Detectando marcador en movimiento..."):
                                    auto_res = auto_detect_marker_hsv(active_video_path, ref_frame_bgr=frame_bgr)
                                if auto_res is not None:
                                    med = auto_res["median_hsv"]
                                    auto_res["info"] = f"Auto-detectado ({auto_res['color_preset']}) · HSV mediano {med}"
                                    st.session_state["_pending_color_update"] = auto_res
                                    st.rerun()
                                else:
                                    st.warning("No se detectó movimiento claro. Probá con '💧 Elegir con clic'.")
                        with bc2:
                            if st.button(
                                "💧 Elegir con clic",
                                type="primary" if target == "COLOR" else "secondary",
                                use_container_width=True,
                                help="Activá este modo y hacé clic directo sobre el marcador en la imagen izquierda.",
                            ):
                                st.session_state["calib_target"] = "COLOR"
                                st.rerun()

                        if st.session_state.get("color_pick_info"):
                            st.caption(f"🎯 {st.session_state['color_pick_info']}")

                        prev_rgb, det = build_hsv_preview(frame_bgr, color_preset, hsv_lower, hsv_upper)
                        st.image(prev_rgb, use_container_width=True, caption="Máscara HSV (cian) y centroide detectado (cruz verde)")
                        if det is not None:
                            cx, cy, area, s_px = det
                            st.markdown(
                                f'<div class="status-pill status-ok">✓ Detectado en <b>({cx:.1f}, {cy:.1f}) px</b> · área {area:.0f} px² · σ ≈ {s_px:.1f} px</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                '<div class="status-pill status-warn">⚠️ Sin detección en este cuadro. Usá <b>✨ Auto-detectar</b> o <b>💧 Elegir con clic</b> sobre el marcador.</div>',
                                unsafe_allow_html=True,
                            )
                    else:
                        st.info("La vista previa instantánea corresponde al modo **Color HSV**. En modo YOLO la detección corre al procesar el video.")

        # Paso 3: Botón de análisis
        st.markdown("#### 🚀 Paso 3 · Ejecutar análisis cinemático")
        c_proc, c_clean = st.columns([3, 1])
        with c_proc:
            run_disabled = mode == "yolo" and not HAS_YOLO
            if st.button("🚀 Analizar movimiento del video", type="primary", use_container_width=True, disabled=run_disabled):
                tracker_path = save_tracker_file(tracker_file)
                try:
                    res = run_with_progress(
                        video_path=active_video_path,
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
                        savgol_window=int(savgol_window),
                        savgol_polyorder=int(savgol_polyorder),
                    )
                    st.session_state["pipeline_results"] = res
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"No se pudo procesar el video: {exc}")
        with c_clean:
            if has_results:
                if st.button("🗑️ Limpiar resultados", use_container_width=True):
                    st.session_state["pipeline_results"] = None
                    st.rerun()

        # Paso 4: Resultados
        if has_results:
            st.divider()
            st.markdown("#### 📈 Paso 4 · Resultados del análisis")
            render_results(st.session_state["pipeline_results"], key_prefix="real")


# --------------------------------------------------------------------------- #
# PESTAÑA 2: Demo sintética interactiva (autocalibrada y a prueba de fallos)
# --------------------------------------------------------------------------- #
with tab_demo:
    st.markdown(
        '<div class="status-pill status-info">'
        "🧪 <b>Laboratorio virtual:</b> genera un video calibrado de movimiento circular (1200 px/m, marcador naranja) "
        "y valida automáticamente el pipeline contra su ground truth exacto sin afectar tu calibración real."
        "</div>",
        unsafe_allow_html=True,
    )

    p1_col, p2_col, p3_col, p4_col = st.columns(4)
    with p1_col:
        demo_r = st.slider("Radio R (m)", min_value=0.10, max_value=0.28, value=0.25, step=0.01)
    with p2_col:
        demo_omega = st.slider("Velocidad angular ω (rad/s)", min_value=1.0, max_value=8.0, value=3.50, step=0.25)
    with p3_col:
        demo_dur = st.slider("Duración (s)", min_value=3.0, max_value=10.0, value=6.0, step=1.0)
    with p4_col:
        demo_noise = st.slider("Ruido σ_px (px)", min_value=0.0, max_value=3.0, value=0.8, step=0.2)

    c_run_demo, c_clear_demo = st.columns([3, 1])
    with c_run_demo:
        if st.button("🧪 Generar y ejecutar demo sintética", type="primary", use_container_width=True):
            from scripts.generate_synthetic_video import generate_synthetic_circular_video

            with st.spinner("Generando video sintético calibrado..."):
                generate_synthetic_circular_video(
                    output_video_path=DEMO_VIDEO,
                    output_csv_path=DEMO_GROUND_TRUTH,
                    duration_sec=float(demo_dur),
                    fps=30.0,
                    radius_meters=float(demo_r),
                    omega_rad_s=float(demo_omega),
                    scale_px_per_m=1200.0,
                    noise_std_px=float(demo_noise),
                )
            try:
                # Calibración exacta del simulador (barra de 0.20 m = 240 px, marcador naranja)
                res = run_with_progress(
                    video_path=DEMO_VIDEO,
                    output_dir=OUTPUT_DIR,
                    pixel_dist=240.0,
                    real_dist=0.20,
                    pixel_uncert=1.0,
                    real_uncert=0.001,
                    mode="hsv",
                    color_preset="orange",
                    tracker_file=DEMO_GROUND_TRUTH,
                    savgol_window=int(savgol_window),
                    savgol_polyorder=int(savgol_polyorder),
                )
                st.session_state["demo_results"] = res
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Falló la ejecución de la demo: {exc}")

    with c_clear_demo:
        if st.session_state["demo_results"] is not None:
            if st.button("🗑️ Limpiar demo", use_container_width=True):
                st.session_state["demo_results"] = None
                st.rerun()

    if st.session_state["demo_results"] is not None:
        st.divider()
        render_results(st.session_state["demo_results"], key_prefix="demo")


# --------------------------------------------------------------------------- #
# PESTAÑA 3: Guía rápida para laboratorio y defensa
# --------------------------------------------------------------------------- #
with tab_guide:
    g_left, g_right = st.columns(2, gap="large")
    with g_left:
        st.markdown("### 📸 Cómo usar con un video real")
        st.markdown(
            """
            1. **Subí la filmación** en la pestaña **🎬 Analizar video real** (`.mp4`, `.avi` o `.mov`).
            2. **Calibrá la escala:** buscá un cuadro nítido, hacé **2 clics** en los extremos de la regla o papel de referencia e ingresá su longitud en centímetros.
            3. **Comprobá la vista previa HSV:** verificá que aparezca la cruz verde sobre el marcador. Si no lo toma, cambiá el **Color del marcador** en la barra lateral.
            4. **(Opcional) Validación con Tracker:** cargá el `.txt` o `.csv` exportado desde Tracker en la barra lateral.
            5. **Presioná Analizar movimiento** y descargá el video anotado y el dashboard de gráficos.
            """
        )
    with g_right:
        st.markdown("### 📐 Qué valida físicamente el agente")
        st.markdown(
            """
            - **Escala con incerteza:** $S = L_{\\text{px}} / L_{\\text{real}}$ con propagación formal $\\sigma_S$.
            - **Centro y perspectiva (Kåsa):** ajusta $(x_c, y_c)$ y evalúa $r_{\\min}/r_{\\max}$ para detectar inclinación de cámara.
            - **Filtrado Savitzky-Golay:** suaviza el ruido de cuantización antes de derivar $\\vec{v}(t)$ y $\\vec{a}(t)$.
            - **Contraste físico obligatorio:** compara la aceleración centrípeta proyectada $a_n = \\vec{a}\\cdot\\hat{u}_n$ contra $a_n = \\omega^2 R$.
            - **Validación vs. Tracker:** sincroniza tiempos y reporta $RMSE$, $MAE$, sesgo y gráficos de residuos.
            """
        )
