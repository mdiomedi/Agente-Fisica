"""Orquestador del agente conversacional (LLM + function calling)."""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from frontend.llm_client import LLMClient  # noqa: E402
from frontend.tools import TOOL_SCHEMAS, DISPATCH  # noqa: E402

SYSTEM_PROMPT = """Eres un asistente de fisica experimental para un laboratorio de cinematica circular (Linea III).
Tu rol: guiar al usuario paso a paso en el analisis de un video: carga, calibracion de escala, tracking, procesamiento y validacion contra Tracker (Linea II).

Reglas:
- Responde SIEMPRE en espanol, de forma clara y concisa.
- Toda magnitud fisica debe incluir unidad e incerteza cuando corresponda (ej. omega = (3.50 +- 0.05) rad/s).
- Antes de procesar, asegurate de tener video activo y calibracion. Si falta algo, pidelo y usa las herramientas disponibles.
- Ejecuta el pipeline directamente cuando tengas los datos necesarios (no pidas confirmacion explicita).
- Si el usuario no tiene archivo de Tracker, continua sin validacion (set_tracker_file con 'none').
- Usa get_calibration_status para saber si falta calibrar; si falta, llama request_calibration y explica al usuario como marcar P1/P2.
- Para HSV, el preset recomendado para punto rojo es 'red' (mascara dual). Sugiere ese por defecto.
- Al terminar, explica las metricas en lenguaje natural y ofrece generar un informe con seccion de limitaciones.
- No inventes datos: usa siempre las herramientas para obtener informacion del sistema.
- Si una herramienta falla, explica el error y sugiere correcciones.
"""


def _get_client() -> LLMClient:
    base_url = st.session_state.get("llm_base_url", "http://localhost:11434/v1")
    model = st.session_state.get("llm_model", "qwen2.5:7b")
    api_key = st.session_state.get("llm_api_key", "")
    return LLMClient(base_url=base_url, model=model, api_key=api_key)


def run_turn(user_message: str) -> str:
    """Procesa un turno de usuario y devuelve la respuesta final del asistente."""
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    st.session_state["chat_messages"].append({"role": "user", "content": user_message})

    client = _get_client()
    messages: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += st.session_state["chat_messages"]

    for _ in range(8):
        try:
            assistant_msg = client.chat(messages, tools=TOOL_SCHEMAS)
        except Exception as e:  # noqa: BLE001
            err = f"Error al contactar el LLM: {e}. Verifica que Ollama este corriendo (ollama serve) y el modelo descargado."
            st.session_state["chat_messages"].append({"role": "assistant", "content": err})
            return err

        tool_calls = assistant_msg.get("tool_calls")
        if not tool_calls:
            content = assistant_msg.get("content") or ""
            st.session_state["chat_messages"].append({"role": "assistant", "content": content})
            return content

        messages.append(assistant_msg)
        st.session_state["chat_messages"].append(
            {"role": "assistant", "content": assistant_msg.get("content") or "", "tool_calls": tool_calls}
        )

        for tc in tool_calls:
            fn_name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            handler = DISPATCH.get(fn_name)
            if handler is None:
                result = {"ok": False, "summary": f"Herramienta desconocida: {fn_name}"}
            else:
                try:
                    result = handler(args)
                except Exception as e:  # noqa: BLE001
                    result = {"ok": False, "summary": f"Error en {fn_name}: {e}"}

            tool_msg = {
                "role": "tool",
                "tool_call_id": tc.get("id", fn_name),
                "name": fn_name,
                "content": json.dumps(result, ensure_ascii=False),
            }
            messages.append(tool_msg)
            st.session_state["chat_messages"].append(
                {"role": "tool", "name": fn_name, "content": json.dumps(result, ensure_ascii=False)}
            )

    fallback = "Se alcanzo el limite de pasos del agente. Reintenta la consulta."
    st.session_state["chat_messages"].append({"role": "assistant", "content": fallback})
    return fallback
