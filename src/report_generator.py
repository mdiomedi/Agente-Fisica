"""Generación local de borradores de informe mediante Ollama."""

import json
import os
from typing import Any, Dict, Optional
from urllib import request
from urllib.error import HTTPError, URLError

from src.report_contract import ReportContext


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
        "Usás exclusivamente los datos verificables proporcionados en el JSON. "
        "No calculás métricas nuevas, no inventás valores y no modificás unidades "
        "ni incertidumbres. Si falta información, lo indicás explícitamente. "
        "Redactás en español científico claro y conciso. "
        "Incluís una sección obligatoria titulada 'Limitaciones'."
    )

    user_prompt = (
        "Generá un borrador de informe en Markdown a partir del siguiente "
        "contexto JSON. El informe debe tener: resumen ejecutivo, método, "
        "resultados, comparación con Tracker cuando exista, interpretación "
        "científica prudente y una sección obligatoria titulada "
        "'Limitaciones', respaldada por los datos del JSON.\n\n"
        "No agregues datos que no estén presentes.\n\n"
        f"{json.dumps(context.as_dict(), ensure_ascii=False, indent=2)}"
    )
    return system_prompt, user_prompt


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

    report = message["content"].strip()
    if not report:
        raise RuntimeError("El modelo devolvió un informe vacío.")
    if "Limitaciones" not in report:
        raise RuntimeError(
            "El informe generado no contiene la sección obligatoria "
            "'Limitaciones'."
        )
    return report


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
        "Respondés exclusivamente con los datos del contexto JSON. "
        "No calculás métricas nuevas, no inventás valores y no inferís "
        "condiciones experimentales que no estén respaldadas por el contexto. "
        "Si una pregunta requiere datos no disponibles, decís que no pueden "
        "responderse con esta medición."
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
            "Contexto JSON de la medición:\n"
            f"{json.dumps(context.as_dict(), ensure_ascii=False, indent=2)}\n\n"
            f"Pregunta: {clean_question}"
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
    return answer
