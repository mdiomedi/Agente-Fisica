"""Generación local de borradores de informe mediante Ollama."""

import json
import os
from typing import Any, Dict, Optional
from urllib import request
from urllib.error import HTTPError, URLError

from src.report_contract import FORCE_METRIC_LABELS, ReportContext, format_metric


DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"


def get_ollama_config() -> Dict[str, Any]:
    return {
        "base_url": os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).rstrip("/"),
        "model": os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        "timeout_seconds": float(os.getenv("OLLAMA_TIMEOUT", "120")),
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


def render_deterministic_report(context: ReportContext) -> str:
    """Construye todas las cifras y secciones de datos sin intervención del LLM."""
    metric_labels = {
        "fps": "FPS",
        "n_detected": "Cuadros detectados",
        "n_frames": "Cuadros totales",
        "scale": "Escala espacial",
        "xc": "Centro X",
        "yc": "Centro Y",
        "radius": "Radio medio",
        "omega": "Velocidad angular",
        "r_squared": "Coeficiente R²",
        "a_n_derivada": "Aceleración normal derivada",
        "a_n_cinematica": "Aceleración normal cinemática",
        "disc_an": "Discrepancia media de aceleración normal",
        "disc_an_pct": "Discrepancia relativa de aceleración normal",
        "ellipticity_ratio": "Relación r_min/r_max",
        "y_0": "Posición inicial",
        "v_0": "Velocidad inicial",
        "g": "Gravedad",
        "rmse_residuals": "RMSE de residuos",
    }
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
            f"| {metric_labels.get(name, name)} | {format_metric(metric)} |"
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
    context: ReportContext,
    question: str,
    history: Optional[list[dict[str, str]]] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
) -> str:
    """Responde una pregunta sobre una medición usando solo su contexto."""
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("La pregunta no puede estar vacía.")

    config = get_ollama_config()
    selected_url = (base_url or config["base_url"]).rstrip("/")
    selected_model = model or config["model"]
    selected_timeout = (
        float(timeout_seconds)
        if timeout_seconds is not None
        else float(config["timeout_seconds"])
    )

    system_prompt = (
        "Actuás como asistente técnico de un análisis de cinemática. "
        "Respondé en máximo tres oraciones breves, claras y naturales. "
        "Usá solamente los datos verificables proporcionados. "
        "No calculés métricas nuevas, no mencionés datos JSON internos, "
        "no inventés resultados y no hagás referencias técnicas al prompt. "
        "Las fuerzas individuales son inferidas del modelo de contacto, no "
        "medidas directamente: presentálas como tales. "
        "Si falta información, indicá que no está disponible."
    )

    messages = [{"role": "system", "content": system_prompt}]
    if history:
        for item in history[-6:]:
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str):
                messages.append({"role": role, "content": content})

    messages.append({
        "role": "user",
        "content": (
            "Datos verificables de la medición:\n"
            f"{json.dumps(context.as_dict(), ensure_ascii=False, indent=2)}\n\n"
            f"Pregunta: {clean_question}\n"
            "Respondé en uno o dos párrafos breves. "
            "No uses expresiones como \"según el JSON\"."
        ),
    })

    body = json.dumps({
        "model": selected_model,
        "messages": messages,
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

    answer = message["content"].strip()
    if not answer:
        raise RuntimeError("El modelo devolvió una respuesta vacía.")
    answer = answer.replace("según el JSON", "según los datos disponibles")
    answer = answer.replace("según el contexto JSON", "según los datos disponibles")
    if len(answer) > 700:
        answer = answer[:700].rsplit(" ", 1)[0] + "."
    return answer
