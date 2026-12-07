"""Generación local de borradores de informe mediante Ollama."""

import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib import request
from urllib.error import HTTPError, URLError

from src.assistant_knowledge import (
    KnowledgeChunk,
    format_knowledge_for_prompt,
    retrieve_knowledge,
)
from src.report_contract import (
    DASHBOARD_PANELS_BY_EXPERIMENT,
    FORCE_METRIC_LABELS,
    REPORT_METRIC_LABELS,
    ReportContext,
    ReportMetric,
    format_metric,
)


DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
CHAT_MODES = ("auto", "general", "measurement")
CHAT_MAX_CHARS = 1500
DEFAULT_CHAT_HISTORY_MESSAGES = 12
MAX_CHAT_HISTORY_MESSAGES = 20
DEFAULT_CHAT_HISTORY_CHARS = 12000
MAX_CHAT_HISTORY_CHARS = 20000
ARTIFACT_DESCRIPTIONS = {
    "dashboard_path": (
        "Panel de gráficos del análisis: trayectoria X-Y con ajuste circular, "
        "constancia del radio R(t), posición angular theta(t), velocidad "
        "angular omega(t), contraste de aceleración normal, residuos, posición "
        "horizontal x(t), posición vertical y(t) y análisis de fuerzas según "
        "el experimento."
    ),
    "force_diagram_path": (
        "Diagrama de cuerpo libre con los vectores de fuerza medidos o "
        "inferidos según el modelo de contacto."
    ),
    "annotated_video_path": (
        "Video anotado con el seguimiento del marcador y las magnitudes "
        "principales superpuestas cuadro a cuadro."
    ),
}
ARTIFACT_FALLBACK_DESCRIPTION = "Artefacto generado por el análisis."
CHAT_METRIC_LABEL_OVERRIDES = {
    "xc": "Centro del ajuste X (xc, no es x(t))",
    "yc": "Centro del ajuste Y (yc, no es y(t))",
    "radius": "Radio medio (incertidumbre 1σ)",
}


def _bounded_env_int(name: str, default: int, lower: int, upper: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return max(lower, min(value, upper))


def get_ollama_config() -> Dict[str, Any]:
    return {
        "base_url": os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).rstrip("/"),
        "model": os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        "timeout_seconds": float(os.getenv("OLLAMA_TIMEOUT", "120")),
        "chat_num_ctx": int(os.getenv("OLLAMA_CHAT_NUM_CTX", "8192")),
        "chat_temperature": float(os.getenv("OLLAMA_CHAT_TEMPERATURE", "0.25")),
        "chat_num_predict": int(os.getenv("OLLAMA_CHAT_NUM_PREDICT", "300")),
        "chat_history_messages": _bounded_env_int(
            "OLLAMA_CHAT_HISTORY_MESSAGES",
            DEFAULT_CHAT_HISTORY_MESSAGES,
            0,
            MAX_CHAT_HISTORY_MESSAGES,
        ),
        "chat_history_chars": _bounded_env_int(
            "OLLAMA_CHAT_HISTORY_CHARS",
            DEFAULT_CHAT_HISTORY_CHARS,
            0,
            MAX_CHAT_HISTORY_CHARS,
        ),
    }


def check_ollama_connection(
    base_url: Optional[str] = None,
    timeout_seconds: float = 5.0,
) -> Dict[str, Any]:
    """Comprueba Ollama y devuelve los modelos disponibles."""
    config = get_ollama_config()
    url = (base_url or config["base_url"]).rstrip("/") + "/api/tags"

    req = request.Request(url=url, method="GET")
    try:
        with request.urlopen(req, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError) as exc:
        raise ConnectionError(
            "Ollama no está disponible. Verificá que el servicio esté activo "
            "y que la URL sea correcta."
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Ollama devolvió una respuesta inválida.") from exc

    models = [
        str(model["name"])
        for model in payload.get("models", [])
        if isinstance(model, dict) and model.get("name")
    ]
    return {"available": True, "models": models}


def build_report_prompt(context: ReportContext) -> tuple[str, str]:
    system_prompt = (
        "Actuás como redactor técnico de un informe de Física experimental. "
        "Redactás exclusivamente una síntesis cualitativa breve a partir de "
        "los hechos proporcionados. No agregás números, unidades, cálculos, "
        "conclusiones experimentales ni datos que no estén en esos hechos."
    )

    user_prompt = (
        "Redactá una síntesis cualitativa en español, de máximo tres "
        "oraciones, usando solo estos hechos:\n"
        f"- Tipo de experimento: {context.experiment_type.replace('_', ' ')}.\n"
        "- Perspectiva: no determinada o se registró una advertencia según las limitaciones.\n"
        f"- Comparación externa disponible: {'sí' if context.validation else 'no'}.\n"
        "- Análisis de fuerzas disponible: "
        + (
            "sí"
            if any(name in FORCE_METRIC_LABELS for name in context.metrics)
            else "no"
        )
        + ".\n"
        "- Limitaciones registradas:\n"
        + "\n".join(f"  - {item}" for item in context.limitations)
    )
    return system_prompt, user_prompt


def _resolve_chat_mode(
    context: Optional[ReportContext],
    mode: str,
) -> str:
    if mode not in CHAT_MODES:
        raise ValueError(f"Modo de chat no válido: {mode!r}")

    resolved = "measurement" if context is not None else "general"
    if mode != "auto":
        resolved = mode

    if resolved == "measurement" and context is None:
        raise ValueError(
            "El modo medición requiere un contexto de medición disponible."
        )
    return resolved


def _filter_chat_history(
    history: Optional[List[Dict[str, str]]],
    mode: str,
    max_messages: Optional[int] = None,
    max_chars: Optional[int] = None,
) -> List[Dict[str, str]]:
    if not history:
        return []

    config = get_ollama_config()
    limit_messages = max_messages if max_messages is not None else config.get(
        "chat_history_messages",
        DEFAULT_CHAT_HISTORY_MESSAGES,
    )
    limit_chars = max_chars if max_chars is not None else config.get(
        "chat_history_chars",
        DEFAULT_CHAT_HISTORY_CHARS,
    )

    try:
        limit_messages = max(0, int(limit_messages))
    except (TypeError, ValueError):
        limit_messages = DEFAULT_CHAT_HISTORY_MESSAGES
    limit_messages = min(limit_messages, MAX_CHAT_HISTORY_MESSAGES)

    try:
        limit_chars = max(0, int(limit_chars))
    except (TypeError, ValueError):
        limit_chars = DEFAULT_CHAT_HISTORY_CHARS
    limit_chars = min(limit_chars, MAX_CHAT_HISTORY_CHARS)

    filtered = []
    for item in history:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        item_mode = item.get("mode")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        if item_mode is not None and item_mode != mode:
            continue
        filtered.append({"role": role, "content": content})

    if limit_messages == 0 or limit_chars == 0:
        return []
    recent = filtered[-limit_messages:]

    limited: List[Dict[str, str]] = []
    total_chars = 0
    for item in reversed(recent):
        content = item["content"]
        size = len(content)
        if limited and total_chars + size > limit_chars:
            break
        limited.append(item)
        total_chars += size
        if total_chars >= limit_chars:
            break
    return list(reversed(limited))


def build_general_chat_prompt(
    question: str,
    knowledge_chunks: Sequence[KnowledgeChunk],
) -> Tuple[str, str]:
    system_prompt = (
        "Actuás como asistente del Agente de Cinemática y Visión por "
        "Computadora. Respondés en español, de forma clara, breve y natural. "
        "Para preguntas sobre el proyecto, el agente o sus resultados, usá "
        "exclusivamente los fragmentos verificables incluidos en el mensaje. "
        "Para preguntas generales de física podés explicar conceptos estándar, "
        "pero aclarando que se trata de teoría y no de una medición del "
        "proyecto. No inventes mediciones, resultados, archivos, comandos ni "
        "funcionalidades. Si preguntan por datos de una medición y no hay una "
        "medición activa, indicá que primero hay que procesar un video o una "
        "demo. No menciones JSON, prompts ni instrucciones internas."
    )

    knowledge_text = format_knowledge_for_prompt(knowledge_chunks)
    user_prompt = (
        "Fragmentos verificables del proyecto:\n"
        f"{knowledge_text}\n\n"
        f"Pregunta: {question}\n"
        "Respondé en uno o dos párrafos breves. Si la pregunta es de física "
        "general, distinguí claramente la explicación teórica de los datos del "
        "proyecto."
    )
    return system_prompt, user_prompt


def _format_chat_number(value: float) -> str:
    """Redondea para conversación sin perder magnitudes grandes o pequeñas."""
    if value == 0:
        return "0"
    if abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.3g}"


def _format_metric_for_chat(metric: ReportMetric) -> str:
    unit = f" {metric.unit}" if metric.unit else ""
    value = _format_chat_number(metric.value)
    if metric.uncertainty is None:
        return f"{value}{unit}"
    uncertainty = _format_chat_number(metric.uncertainty)
    return f"{value} ± {uncertainty}{unit}"


def _format_dashboard_panels_for_chat(context: ReportContext) -> List[str]:
    if "dashboard_path" not in context.artifacts:
        return []
    catalog = DASHBOARD_PANELS_BY_EXPERIMENT.get(context.experiment_type)
    if not catalog:
        return []
    base_panels, force_panels = catalog
    has_forces = "force_diagram_path" in context.artifacts
    panels = base_panels + (force_panels if has_forces else ())
    experiment_label = context.experiment_type.replace("_", " ")
    lines = [
        f"- Títulos exactos de los paneles del dashboard ({experiment_label}):"
    ]
    lines.extend(f"  - {panel}" for panel in panels)
    if force_panels and not has_forces:
        lines.append(
            "  - Los paneles de fuerzas no están disponibles en esta medición."
        )
    return lines


def _number_in(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _xy_text(data: Dict[str, Any], keys: Sequence[str], unit: str) -> str:
    parts = []
    for key in keys:
        value = _number_in(data.get(key))
        if value is not None:
            suffix = f" {unit}" if unit else ""
            parts.append(f"{key} = {_format_chat_number(value)}{suffix}")
    return ", ".join(parts)


def _format_vectors_for_chat(vectors: Dict[str, Any]) -> List[str]:
    """Resume los vectores de un cuadro representativo para el chat.

    Solo presenta componentes ya calculadas; no deriva productos, ángulos ni
    magnitudes nuevas.
    """
    if not isinstance(vectors, dict) or not vectors:
        return []

    kinematics = vectors.get("kinematics")
    force = vectors.get("force")
    kinematics = kinematics if isinstance(kinematics, dict) else {}
    force = force if isinstance(force, dict) else {}

    frame_value = _number_in(kinematics.get("frame"))
    frame_index = _number_in(kinematics.get("frame_index"))
    if frame_index is None:
        frame_index = _number_in(force.get("frame_index"))
    frame_text = ""
    if frame_value is not None:
        frame_text = f" (cuadro {int(frame_value)}"
        if (
            frame_index is not None
            and int(frame_index) != int(frame_value)
        ):
            frame_text += f", fila {int(frame_index)} del análisis"
        frame_text += ")"
    elif frame_index is not None:
        frame_text = f" (fila {int(frame_index)} del análisis)"
    time_text = ""
    time_value = _number_in(kinematics.get("t"))
    if time_value is not None:
        time_text = f", t = {_format_chat_number(time_value)} s"

    lines = [
        f"- Vectores del cuadro representativo{frame_text}{time_text} "
        "(X hacia la derecha, Y hacia arriba):"
    ]

    position = kinematics.get("position")
    if isinstance(position, dict):
        text = _xy_text(position, ("x", "y"), "m")
        if text:
            lines.append(f"  - Posición: {text}")

    velocity = kinematics.get("velocity")
    if isinstance(velocity, dict):
        text = _xy_text(velocity, ("vx", "vy"), "m/s")
        if text:
            magnitude = _number_in(velocity.get("magnitude"))
            if magnitude is not None:
                text += f", módulo = {_format_chat_number(magnitude)} m/s"
            lines.append(
                "  - Velocidad (dirección instantánea del movimiento): " + text
            )

    acceleration = kinematics.get("acceleration")
    if isinstance(acceleration, dict):
        text = _xy_text(acceleration, ("ax", "ay"), "m/s²")
        if text:
            magnitude = _number_in(acceleration.get("magnitude"))
            if magnitude is not None:
                text += f", módulo = {_format_chat_number(magnitude)} m/s²"
            lines.append("  - Aceleración: " + text)

    scalar_parts = []
    for key, label, unit in (
        ("theta", "theta (desenrollado)", "rad"),
        ("omega", "omega", "rad/s"),
        ("alpha", "alpha", "rad/s²"),
        ("radius", "radio R", "m"),
    ):
        value = _number_in(kinematics.get(key))
        if value is not None:
            scalar_parts.append(
                f"{label} = {_format_chat_number(value)} {unit}"
            )
    if scalar_parts:
        lines.append("  - " + ", ".join(scalar_parts))

    basis = kinematics.get("basis")
    if isinstance(basis, dict):
        basis_parts = []
        tangent = basis.get("tangent")
        if isinstance(tangent, dict):
            text = _xy_text(tangent, ("x", "y"), "")
            if text:
                basis_parts.append(f"u_t = ({text})")
        normal = basis.get("normal")
        if isinstance(normal, dict):
            text = _xy_text(normal, ("x", "y"), "")
            if text:
                basis_parts.append(f"u_n = ({text}) (apunta hacia el centro)")
        if basis_parts:
            lines.append("  - Base intrínseca: " + "; ".join(basis_parts))

    intrinsic = kinematics.get("intrinsic")
    if isinstance(intrinsic, dict):
        intrinsic_labels = {
            "v_tangencial": ("v_tangencial", "m/s"),
            "v_normal_residuo": ("v_normal_residuo", "m/s"),
            "a_tangencial": ("a_tangencial", "m/s²"),
            "a_centripeta_derivada": ("a_centripeta_derivada", "m/s²"),
            "a_centripeta_cinematica": ("a_centripeta_cinematica", "m/s²"),
        }
        intrinsic_parts = []
        for key, (label, unit) in intrinsic_labels.items():
            value = _number_in(intrinsic.get(key))
            if value is not None:
                intrinsic_parts.append(
                    f"{label} = {_format_chat_number(value)} {unit}"
                )
        if intrinsic_parts:
            lines.append(
                "  - Componentes intrínsecas: " + ", ".join(intrinsic_parts)
            )

    arrows = force.get("arrows")
    if isinstance(arrows, list) and arrows:
        contact_model = force.get("contact_model")
        title = "  - Vectores de fuerza"
        if contact_model:
            title += f" (modelo de contacto: {contact_model})"
        lines.append(title + ":")
        for arrow in arrows:
            if not isinstance(arrow, dict):
                continue
            label = str(arrow.get("label", "Fuerza"))
            unit = str(arrow.get("unit", ""))
            suffix = f" {unit}" if unit else ""
            fx = _number_in(arrow.get("fx"))
            fy = _number_in(arrow.get("fy"))
            if fx is None or fy is None:
                continue
            lines.append(
                f"    - {label}: Fx = {_format_chat_number(fx)}{suffix}, "
                f"Fy = {_format_chat_number(fy)}{suffix}"
            )

    lines.append(
        "  - Estos vectores son instantáneos (un solo cuadro), no una serie "
        "temporal. Podés leer sus componentes y describir su dirección, pero "
        "no combinarlos para calcular trabajo, productos escalares, ángulos "
        "ni otras magnitudes nuevas."
    )
    return lines


def _format_context_for_chat(context: ReportContext) -> str:
    """Resume la medición sin rutas ni estructuras internas."""
    lines = [
        f"- Tipo de experimento: {context.experiment_type.replace('_', ' ')}"
    ]

    if context.metrics:
        lines.append("- Métricas de la medición:")
        for name, metric in context.metrics.items():
            label = CHAT_METRIC_LABEL_OVERRIDES.get(
                name,
                FORCE_METRIC_LABELS.get(
                    name,
                    REPORT_METRIC_LABELS.get(name, name),
                ),
            )
            lines.append(f"  - {label}: {_format_metric_for_chat(metric)}")
    else:
        lines.append("- Métricas de la medición: no disponibles.")

    lines.extend(_format_vectors_for_chat(context.vectors))

    if context.validation:
        lines.append("- Validación externa con Tracker:")
        labels = (
            ("rmse", "RMSE"),
            ("mae", "MAE"),
            ("bias", "Sesgo"),
            ("max_abs_error", "Máximo absoluto"),
            ("n_points_compared", "Puntos comparados"),
            ("t_span_seconds", "Intervalo temporal"),
        )
        for name, comparison in context.validation.items():
            parts = []
            for key, label in labels:
                value = comparison.get(key)
                if value is not None:
                    parts.append(
                        f"{label}={_format_chat_number(float(value))}"
                    )
            if parts:
                lines.append(f"  - {name}: " + ", ".join(parts))
    else:
        lines.append("- Validación externa con Tracker: no disponible.")

    if context.limitations:
        lines.append(
            "- Limitaciones registradas: " + "; ".join(context.limitations)
        )
    else:
        lines.append("- Limitaciones registradas: ninguna advertencia registrada.")

    if context.artifacts:
        lines.append("- Gráficos generados disponibles:")
        for key, path in context.artifacts.items():
            filename = os.path.basename(str(path))
            description = ARTIFACT_DESCRIPTIONS.get(
                key,
                ARTIFACT_FALLBACK_DESCRIPTION,
            )
            lines.append(f"  * {filename}: {description}")

    lines.extend(_format_dashboard_panels_for_chat(context))

    return "\n".join(lines)


def build_measurement_chat_prompt(
    context: ReportContext,
    question: str,
    knowledge_chunks: Sequence[KnowledgeChunk],
) -> Tuple[str, str]:
    system_prompt = (
        "Actuás como físico experimental que interpreta los resultados de un "
        "video ya procesado. Respondés en español, con un tono claro, directo "
        "y natural, como un colega de laboratorio.\n"
        "REGLAS:\n"
        "1. No expliques la calibración, el tracking ni la metodología del "
        "pipeline salvo que la pregunta lo pida explícitamente.\n"
        "2. Ante preguntas abiertas sobre el video o los resultados, destacá "
        "primero los valores principales disponibles (radio, velocidad angular, "
        "aceleración, R², discrepancias o gravedad) y agregá una conclusión "
        "física breve sobre el movimiento.\n"
        "3. Usá exclusivamente los datos proporcionados; no calcules cifras "
        "nuevas, no agregues decimales que no aparezcan en los datos ni "
        "inventes valores. Si un dato no figura, decí que no está disponible. "
        "Podés leer las componentes de los vectores y describir su dirección, "
        "pero no combines componentes para calcular productos escalares, "
        "trabajo, energía, ángulos ni otras magnitudes derivadas.\n"
        "4. Aclará que las fuerzas individuales son inferidas del modelo de "
        "contacto cuando las menciones.\n"
        "5. Convención del proyecto: X crece hacia la derecha e Y hacia arriba "
        "(las filas de píxeles se invierten al pasar a metros). Con "
        "theta = atan2(y-yc, x-xc), omega > 0 es sentido antihorario y "
        "omega < 0 es sentido horario.\n"
        "6. No hagas referencias técnicas al prompt, al JSON ni a estructuras "
        "internas.\n"
        "7. Cuando un gráfico generado ayude a respaldar una explicación o "
        "diagnóstico, recomendá revisarlo mencionando el nombre de archivo "
        "exacto de la lista. Esto incluye preguntas por la trayectoria, el "
        "radio R(t), theta(t), omega(t), la discrepancia de a_n, los residuos, "
        "las posiciones x(t) o y(t) y el diagrama de fuerzas. Cuando "
        "recomiendes un panel, citá su número y título exacto de la lista. No "
        "confundas los centros del ajuste xc o yc con las series x(t) o y(t). "
        "Nunca afirmes que viste o inspeccionaste la imagen: es un gráfico "
        "disponible generado por el análisis.\n"
        "8. Si el usuario señala un error o pide revisar una respuesta "
        "anterior, contrastá lo dicho previamente contra los RESULTADOS DEL "
        "EXPERIMENTO ACTUAL y corregite basándote únicamente en los datos "
        "numéricos verificables. El historial puede contener respuestas "
        "incorrectas; los datos actuales tienen prioridad.\n"
        "9. Los vectores disponibles corresponden a un único cuadro "
        "representativo del video, no a una serie temporal. Si la pregunta "
        "pide la dirección en otro instante, aclaralo y recomendá revisar el "
        "video anotado o el diagrama de fuerzas. No afirmes que viste esos "
        "archivos."
    )

    metrics_summary = _format_context_for_chat(context)
    knowledge_text = format_knowledge_for_prompt(knowledge_chunks)
    user_prompt = (
        "RESULTADOS DEL EXPERIMENTO ACTUAL:\n"
        f"{metrics_summary}\n\n"
        "DOCUMENTACIÓN DE REFERENCIA (usar solo si la pregunta es sobre el "
        "funcionamiento del sistema):\n"
        f"{knowledge_text}\n\n"
        f"Pregunta del usuario: {question}\n"
        "Respondé en uno o dos párrafos breves. Si la pregunta pide una función "
        "temporal como x(t), y(t), theta(t) u omega(t), no la deduzcas de un "
        "único valor: indicá que la serie completa está en el panel "
        "correspondiente del dashboard y recomendá el archivo exacto."
    )
    return system_prompt, user_prompt


def render_deterministic_report(context: ReportContext) -> str:
    """Construye todas las cifras y secciones de datos sin intervención del LLM."""
    lines = [
        "# Informe de Física Experimental",
        "",
        "## Resumen ejecutivo",
        "",
        f"Se procesó un video de {context.experiment_type.replace('_', ' ')}.",
        "",
        "## Método",
        "",
        "El pipeline realizó calibración espacial, seguimiento cuadro a cuadro,",
        "procesamiento cinemático y generación de artefactos visuales.",
        "",
        "## Resultados",
        "",
        "| Parámetro | Resultado |",
        "| --- | --- |",
    ]

    for name, metric in context.metrics.items():
        if name in FORCE_METRIC_LABELS:
            continue
        lines.append(
            f"| {REPORT_METRIC_LABELS.get(name, name)} | "
            f"{format_metric(metric)} |"
        )

    force_names = [
        name for name in FORCE_METRIC_LABELS if name in context.metrics
    ]
    if force_names:
        lines.extend([
            "",
            "## Análisis de fuerzas",
            "",
            "La fuerza resultante se obtiene de la aceleración medida; las "
            "demás magnitudes se infieren del modelo de contacto declarado.",
            "",
            "| Magnitud | Resultado |",
            "| --- | --- |",
        ])
        for name in force_names:
            lines.append(
                f"| {FORCE_METRIC_LABELS[name]} | "
                f"{format_metric(context.metrics[name])} |"
            )

        margin = context.metrics.get("margen_friccion")
        if margin is not None:
            verdict = (
                "alcanza para cubrir la fricción requerida"
                if margin.value >= 0.0
                else "no alcanza para cubrir la fricción requerida"
            )
            lines.extend([
                "",
                f"Con el coeficiente μ supuesto, la fricción disponible "
                f"{verdict} (margen {format_metric(margin)}).",
            ])

        arrastre = context.metrics.get("f_arrastre")
        if arrastre is not None:
            direction = "hacia arriba" if arrastre.value >= 0.0 else "hacia abajo"
            lines.extend([
                "",
                f"El arrastre inferido es {format_metric(arrastre)} "
                f"({direction}); se calcula como la diferencia entre la "
                "gravedad de referencia y la gravedad experimental.",
            ])

    lines.extend(["", "## Comparación con Tracker", ""])
    if context.validation:
        lines.append("| Variable | RMSE | MAE | Sesgo | Máximo absoluto |")
        lines.append("| --- | --- | --- | --- | --- |")
        for name, comparison in context.validation.items():
            lines.append(
                "| "
                f"{name} | "
                f"{comparison.get('rmse', 0.0):.6g} | "
                f"{comparison.get('mae', 0.0):.6g} | "
                f"{comparison.get('bias', 0.0):.6g} | "
                f"{comparison.get('max_abs_error', 0.0):.6g} |"
            )
    else:
        lines.append(
            "No se proporcionó un archivo de Tracker para validación externa."
        )

    lines.extend(["", "## Artefactos", ""])
    if context.artifacts:
        for name, path in context.artifacts.items():
            lines.append(f"- {name}: `{path}`")
    else:
        lines.append("No se registraron rutas de artefactos.")

    lines.extend(["", "## Limitaciones", ""])
    if context.limitations:
        for limitation in context.limitations:
            lines.append(f"- {limitation}")
    else:
        lines.append(
            "- No se registraron limitaciones adicionales en el procesamiento."
        )

    return "\n".join(lines)


def generate_report(
    context: ReportContext,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
) -> str:
    """Solicita a Ollama un informe local y devuelve Markdown."""
    config = get_ollama_config()
    selected_url = (base_url or config["base_url"]).rstrip("/")
    selected_model = model or config["model"]
    selected_timeout = (
        float(timeout_seconds)
        if timeout_seconds is not None
        else float(config["timeout_seconds"])
    )

    deterministic_report = render_deterministic_report(context)
    system_prompt, user_prompt = build_report_prompt(context)
    body = json.dumps({
        "model": selected_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
    }).encode("utf-8")

    req = request.Request(
        url=selected_url + "/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=selected_timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama rechazó la solicitud (HTTP {exc.code}): {detail}"
        ) from exc
    except (URLError, TimeoutError) as exc:
        raise ConnectionError(
            "No se pudo conectar con Ollama. Verificá que esté ejecutándose "
            "y que el modelo esté instalado."
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Ollama devolvió una respuesta JSON inválida.") from exc

    message = payload.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise RuntimeError("Ollama no devolvió contenido de mensaje válido.")

    synthesis = message["content"].strip()
    if not synthesis:
        synthesis = "El procesamiento fue completado y los resultados se muestran en las secciones anteriores."
    if any(character.isdigit() for character in synthesis):
        synthesis = "El procesamiento fue completado y los resultados se muestran en las secciones anteriores."
    if len(synthesis) > 900:
        synthesis = synthesis[:900].rsplit(" ", 1)[0] + "."

    return (
        deterministic_report
        + "\n\n## Síntesis de interpretación\n\n"
        + synthesis
    )


def generate_chat_response(
    context: Optional[ReportContext],
    question: str,
    history: Optional[List[Dict[str, str]]] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
    mode: str = "auto",
) -> str:
    """Responde en modo general o medición según el contexto disponible."""
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("La pregunta no puede estar vacía.")

    resolved_mode = _resolve_chat_mode(context, mode)
    knowledge_top_k = 2 if resolved_mode == "measurement" else 4
    knowledge_chunks = retrieve_knowledge(clean_question, top_k=knowledge_top_k)

    if resolved_mode == "measurement" and context is not None:
        system_prompt, user_prompt = build_measurement_chat_prompt(
            context,
            clean_question,
            knowledge_chunks,
        )
    else:
        system_prompt, user_prompt = build_general_chat_prompt(
            clean_question,
            knowledge_chunks,
        )
    max_length = CHAT_MAX_CHARS

    config = get_ollama_config()
    selected_url = (base_url or config["base_url"]).rstrip("/")
    selected_model = model or config["model"]
    selected_timeout = (
        float(timeout_seconds)
        if timeout_seconds is not None
        else float(config["timeout_seconds"])
    )

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(
        _filter_chat_history(
            history,
            resolved_mode,
            config.get("chat_history_messages"),
            config.get("chat_history_chars"),
        )
    )
    messages.append({"role": "user", "content": user_prompt})

    body = json.dumps({
        "model": selected_model,
        "messages": messages,
        "stream": False,
        "options": {
            "num_ctx": int(config.get("chat_num_ctx", 8192)),
            "temperature": float(config.get("chat_temperature", 0.25)),
            "num_predict": int(config.get("chat_num_predict", 300)),
        },
    }).encode("utf-8")

    req = request.Request(
        url=selected_url + "/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=selected_timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ollama rechazó la solicitud (HTTP {exc.code}): {detail}"
        ) from exc
    except (URLError, TimeoutError) as exc:
        raise ConnectionError(
            "No se pudo conectar con Ollama. Verificá que esté ejecutándose "
            "y que el modelo esté instalado."
        ) from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Ollama devolvió una respuesta JSON inválida.") from exc

    message = payload.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise RuntimeError("Ollama no devolvió contenido de mensaje válido.")

    answer = message["content"].strip()
    if not answer:
        raise RuntimeError("El modelo devolvió una respuesta vacía.")
    answer = answer.replace("según el JSON", "según los datos disponibles")
    answer = answer.replace("según el contexto JSON", "según los datos disponibles")
    if len(answer) > max_length:
        answer = answer[:max_length].rsplit(" ", 1)[0] + "."
    return answer
