"""Cliente HTTP para LLMs con soporte de function calling (API OpenAI-compatible).

Funciona con Ollama (http://localhost:11434/v1), LM Studio, Groq, OpenRouter, etc.
No requiere SDKs pesados: solo httpx (ya presente en requirements).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import httpx


class LLMClient:
    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5:7b",
        api_key: str = "",
        timeout: float = 120.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        """Devuelve el message del asistente (dict) con content y/o tool_calls."""
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choice = data["choices"][0]["message"]
        return choice

    @staticmethod
    def is_available(base_url: str = "http://localhost:11434/v1", timeout: float = 5.0) -> bool:
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.get(base_url.replace("/v1", "") + "/api/tags")
                return r.status_code == 200
        except Exception:
            return False