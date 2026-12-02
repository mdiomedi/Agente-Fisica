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

import os
import sys
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
from st_copy import copy_button
from streamlit_image_coordinates import streamlit_image_coordinates

# Asegurar importación de src (raíz del proyecto)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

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

UPLOAD_DIR = os.path.join(ROOT, "data", "videos", "uploads")
OUTPUT_DIR = os.path.join(ROOT, "data", "output")
DEMO_VIDEO = os.path.join(ROOT, "data", "videos", "movimiento_circular_sintetico.mp4")
DEMO_GROUND_TRUTH = os.path.join(ROOT, "data", "tracker", "sintetico_ground_truth.csv")
DEMO_FREE_FALL_VIDEO = os.path.join(ROOT, "data", "videos", "pelota_cayendo_sintetica.mp4")
DEMO_FREE_FALL_GROUND_TRUTH = os.path.join(ROOT, "data", "tracker", "caida_libre_ground_truth.csv")
CHAT_MESSAGES_MAX_HEIGHT = 420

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
if "assistant_chat" not in st.session_state:
    st.session_state["assistant_chat"] = []
if "assistant_chat_pending" not in st.session_state:
    st.session_state["assistant_chat_pending"] = None
if "assistant_chat_use_measurement" not in st.session_state:
    st.session_state["assistant_chat_use_measurement"] = False


# --------------------------------------------------------------------------- #
# Utilidades de render
# --------------------------------------------------------------------------- #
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
    reference = (
        result.get("dashboard_path")
        or result.get("video_path")
        or "medicion"
    )
    return f"{source}:{os.path.basename(str(reference))}"


def _available_measurements() -> list[tuple[str, str, Dict[str, Any]]]:
    measurements = []
    pipeline_result = st.session_state.get("pipeline_results")
    if isinstance(pipeline_result, dict):
        measurements.append((
            "Video subido",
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
    title_col, clear_col = st.columns([6, 1])
    with title_col:
        st.subheader("💬 Asistente de física y del agente")
        st.caption(
            "Consultá conceptos de física, el funcionamiento del agente o la "
            "medición procesada."
        )
    with clear_col:
        if st.button("Limpiar chat", key="assistant_chat_clear", width="stretch"):
            st.session_state["assistant_chat"] = []
            st.session_state["assistant_chat_pending"] = None
            st.rerun()

    measurements = _available_measurements()
    has_measurement = bool(measurements)
    if not has_measurement and st.session_state.get("assistant_chat_use_measurement"):
        st.session_state["assistant_chat_use_measurement"] = False

    use_measurement = st.toggle(
        "Usar la medición procesada",
        disabled=not has_measurement,
        key="assistant_chat_use_measurement",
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
            selected_label = st.selectbox(
                "Medición activa",
                options=labels,
                key="assistant_chat_measurement",
            )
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
        messages = st.session_state.get("assistant_chat", [])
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


def render_results(res: Dict[str, Any]) -> None:
    """Muestra las métricas, las fuerzas y los artefactos del pipeline."""
    st.success("✓ Procesamiento completado con éxito.")

    st.subheader("Resultados cinemáticos principales")
    if res.get("motion_type") == "caida_libre":
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("g experimental", f"{res['g']:.4f} m/s²", f"± {res['sigma_g']:.4f}")
        c2.metric("R² de y(t)", f"{res['r_squared']:.6f}")
        c3.metric("y₀ ajustado", f"{res['y_0']:.4f} m", f"± {res['sigma_y_0']:.4f}")
        c4.metric("v₀ ajustado", f"{res['v_0']:.4f} m/s", f"± {res['sigma_v_0']:.4f}")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Δg vs. referencia", f"{res['discrepancy_g']:.4f} m/s²")
        c6.metric("z-score vs. g ref.", f"{res['z_score_g']:.2f}")
        c7.metric("RMSE de residuos", f"{res['rmse_residuals']:.4f} m")
        c8.metric("Puntos detectados", f"{res['n_detected']}/{res['n_frames']}")

        st.caption(
            f"Escala espacial: {res['scale']:.2f} ± {res['sigma_scale']:.2f} px/m · "
            f"altura mínima filtrada: {res['min_height_m']:.2f} m · "
            f"g de referencia: {res['g_ref_m_s2']:.5f} m/s²"
        )
        z_score = abs(float(res["z_score_g"]))
        if z_score <= 2.0:
            st.info("|z| ≤ 2: g experimental compatible con la referencia dentro de 2σ.")
        else:
            st.warning("|z| > 2: revisar calibración y seguimiento; la diferencia supera 2σ.")
    else:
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

    render_force_results(res)

    comp = res.get("tracker_comparison")
    if isinstance(comp, dict) and comp:
        st.subheader("Validación vs. Tracker (Línea II)")
        if "radio" in comp and "omega" in comp:
            r1, r2 = st.columns(2)
            r1.metric(
                "RMSE en Radio",
                f"{float(comp['radio']['rmse']):.4f} m",
                f"{float(comp['radio']['mean_relative_error_pct']):.2f} % error medio",
            )
            r2.metric(
                "RMSE en ω",
                f"{float(comp['omega']['rmse']):.4f} rad/s",
                f"{float(comp['omega']['mean_relative_error_pct']):.2f} % error medio",
            )
        else:
            columns = st.columns(min(len(comp), 4))
            for column, (variable, data) in zip(columns, comp.items()):
                if not isinstance(data, dict) or "rmse" not in data:
                    continue
                delta = None
                if "mean_relative_error_pct" in data:
                    delta = f"{float(data['mean_relative_error_pct']):.2f} % error medio"
                column.metric(
                    f"RMSE en {variable}",
                    f"{float(data['rmse']):.4g}",
                    delta,
                )

    st.subheader("Artefactos generados")
    left, right = st.columns(2)

    with left:
        st.markdown("##### 📊 Dashboard de gráficos cinemáticos")
        dash_path = res.get("dashboard_path")
        if dash_path and os.path.exists(dash_path):
            st.image(dash_path, width="stretch")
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

    st.subheader("Informe científico local")
    report_context = build_report_context(res)

    try:
        ollama_status = check_ollama_connection(timeout_seconds=3.0)
        configured_models = ollama_status["models"]
        st.caption(
            "Ollama disponible. Modelos detectados: "
            + (", ".join(configured_models) if configured_models else "ninguno")
        )
    except Exception as exc:  # noqa: BLE001
        st.warning(f"No se pudo consultar Ollama: {exc}")

    report_key = f"report_{os.path.basename(res.get('dashboard_path', 'medicion'))}"
    if st.button(
        "Generar borrador de informe",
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
            label="Descargar informe (.md)",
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
    st.header("🧭 Tipo de análisis")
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

    st.header("⚖️ Análisis de fuerzas")
    use_mass = st.checkbox(
        "Proporcionar masa conocida",
        value=False,
        key="use_mass_checkbox",
        help="Si se desactiva, las fuerzas se informan en N/kg; nunca se inventa la masa.",
    )
    if use_mass:
        mass_kg: Optional[float] = st.number_input(
            "Masa del objeto (kg)",
            min_value=0.001,
            value=0.500,
            step=0.010,
            format="%.3f",
            key="mass_kg_input",
        )
        sigma_mass_kg: Optional[float] = st.number_input(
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
        st.caption("Sin masa: los resultados se expresan en **N/kg**.")

    contact_models = available_contact_models(motion_type)
    contact_model = st.selectbox(
        "Modelo de contacto",
        options=contact_models,
        index=contact_models.index(str(motion_spec["default_contact_model"])),
        key=f"contact_model_{motion_type}",
        help="Las fuerzas individuales se inferen de este modelo; no son medidas directas.",
    )

    mu: Optional[float] = None
    if motion_spec["family"] == "circular" and contact_model == "superficie":
        mu = st.number_input(
            "Coeficiente de fricción μ (supuesto)",
            min_value=0.0,
            value=0.50,
            step=0.05,
            format="%.2f",
            key="mu_input",
            help="Valor supuesto por el usuario, no medido experimentalmente.",
        )

    g_ref_m_s2 = st.number_input(
        "g de referencia (m/s²)",
        min_value=0.0,
        value=G_LOCAL,
        step=0.001,
        format="%.5f",
        key="g_ref_input",
    )

    vector_scale_f = st.slider(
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
        min_height_m = st.number_input(
            "Altura mínima del vuelo (m)",
            min_value=0.0,
            value=0.20,
            step=0.05,
            format="%.2f",
            key="min_height_input",
            help="Excluye cuadros en que la pelota ya reposa en el suelo.",
        )

    st.header("📋 Validación con Tracker")
    tracker_file = st.file_uploader("Archivo de Tracker (.txt / .csv)", type=["txt", "csv"], help="Exportación de Línea II para contraste automático de RMSE.")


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
st.title("⚪️ Agente de Cinemática y Visión por Computadora")
st.caption("Laboratorio de Física Línea III · Análisis Vectorial de Movimiento Circular")

with st.container():
    render_assistant_chat()

st.divider()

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
                "2. Hacé **click sobre la imagen** para marcar el **extremo A (P1)** y luego el **extremo B (P2)**.\n"
                "3. Podés alternar qué extremo mover con los botones o reiniciar la selección."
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
                p1 = st.session_state.get("calib_p1")
                p2 = st.session_state.get("calib_p2")
                target = st.session_state.get("calib_target", "P1")

                # Botones de control para seleccionar qué punto marcar
                c_btn1, c_btn2, c_btn_rst = st.columns([1, 1, 1])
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
                with c_btn_rst:
                    if st.button("🔄 Reiniciar ambos puntos", width="stretch"):
                        st.session_state["calib_p1"] = None
                        st.session_state["calib_p2"] = None
                        st.session_state["calib_target"] = "P1"
                        st.session_state["last_click_ts"] = None
                        st.rerun()

                # Cartel informativo del estado
                if p1 is None and p2 is None:
                    st.info("👉 **Hacé click sobre la imagen** para marcar el primer extremo (**P1**).")
                elif p1 is not None and p2 is None:
                    st.info(f"👉 **P1 fijado en {p1}**. Hacé click sobre la imagen para marcar el segundo extremo (**P2**).")
                else:
                    dist_px_now = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                    st.success(
                        f"✅ **Patrón medido:** P1={p1}, P2={p2} ➔ **{dist_px_now:.1f} píxeles**. "
                        f"(Modo actual: haciendo click moverás **{target}**)"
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

                        # Asignar según target activo
                        current_target = st.session_state.get("calib_target", "P1")
                        if current_target == "P1":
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

                # Si ambos puntos están marcados, permitir ajustar la longitud real en cm
                if p1 is not None and p2 is not None:
                    st.markdown("---")
                    c_cm, c_sc = st.columns([1, 2])
                    with c_cm:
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
                        scale_val = st.session_state["calib_pixel_dist"] / st.session_state["calib_real_dist"] if st.session_state["calib_real_dist"] > 0 else 0
                        st.metric(
                            "Factor de escala calibrado",
                            f"{scale_val:.2f} px/m",
                            f"{st.session_state['calib_pixel_dist']:.1f} px / {st.session_state['calib_real_dist']:.3f} m",
                        )

        st.markdown("### 3. Procesar y analizar cinemática")
        c_proc, c_clean = st.columns([2, 1])
        with c_proc:
            if st.button("🚀 Procesar video", type="primary", width="stretch"):
                tracker_path = save_tracker_file()
                try:
                    res = run_with_progress(**base_kwargs(active_video_path, tracker_path))
                except Exception as exc:  # noqa: BLE001
                    st.error(f"No se pudo procesar el video: {exc}")
                else:
                    st.session_state["pipeline_results"] = res
                    st.rerun()
        with c_clean:
            if st.session_state.get("pipeline_results") is not None:
                if st.button("🗑️ Limpiar resultados", width="stretch"):
                    st.session_state["pipeline_results"] = None
                    st.rerun()

        # Renderizar resultados persistidos
        if st.session_state.get("pipeline_results") is not None:
            render_results(st.session_state["pipeline_results"])

    else:
        st.info("Subí un video filmado o seleccioná uno previamente subido para comenzar.")

with tab_demo:
    st.write(
        "Corre el pipeline completo sobre videos sintéticos calibrados y los valida "
        "contra su ground truth. Podés probar movimiento circular (R = 0.25 m, "
        "ω = 3.50 rad/s) o caída libre (y₀ = 1.60 m, g ≈ 9.81 m/s²)."
    )
    c_demo_circ, c_demo_free, c_clear_demo = st.columns([1, 1, 1])

    with c_demo_circ:
        if st.button("🧪 Demo circular", type="primary", width="stretch"):
            from scripts.generate_synthetic_video import generate_synthetic_circular_video

            with st.spinner("Generando video circular sintético..."):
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
            demo_kwargs = base_kwargs(DEMO_VIDEO, DEMO_GROUND_TRUTH)
            demo_kwargs.update(
                pixel_dist=240.0,
                real_dist=0.20,
                color_preset="custom",
                hsv_lower=(10, 100, 100),
                hsv_upper=(35, 255, 255),
                motion_type="circular_horizontal",
            )
            try:
                st.session_state["demo_results"] = run_with_progress(**demo_kwargs)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Falló la demo circular: {exc}")
            else:
                st.rerun()

    with c_demo_free:
        if st.button("🧪 Demo caída libre", type="primary", width="stretch"):
            from scripts.generate_synthetic_falling_ball import generate_synthetic_falling_ball

            with st.spinner("Generando video de caída libre..."):
                generate_synthetic_falling_ball(
                    output_video_path=DEMO_FREE_FALL_VIDEO,
                    output_csv_path=DEMO_FREE_FALL_GROUND_TRUTH,
                    fps=30.0,
                    scale_px_per_m=650.0,
                    y0_meters=1.60,
                    simulate_motion_blur=True,
                )
            demo_kwargs = base_kwargs(DEMO_FREE_FALL_VIDEO, None)
            demo_kwargs.update(
                pixel_dist=325.0,
                real_dist=0.50,
                color_preset="custom",
                hsv_lower=(10, 100, 100),
                hsv_upper=(35, 255, 255),
                motion_type="caida_libre",
                min_height_m=0.20,
            )
            try:
                st.session_state["demo_results"] = run_with_progress(**demo_kwargs)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Falló la demo de caída libre: {exc}")
            else:
                st.rerun()

    with c_clear_demo:
        if st.session_state.get("demo_results") is not None:
            if st.button("🗑️ Limpiar demo", width="stretch"):
                st.session_state["demo_results"] = None
                st.rerun()

    if st.session_state.get("demo_results") is not None:
        render_results(st.session_state["demo_results"])
