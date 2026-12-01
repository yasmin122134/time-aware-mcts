"""LLM clients — Gemini (default if API key set), OpenAI, or Ollama (local)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol


class LlmClient(Protocol):
    name: str

    def ping(self) -> bool:
        """True when the provider looks configured and reachable."""

    def complete(self, *, system: str, user: str) -> str:
        """Return assistant text."""


@dataclass
class OpenAIClient:
    """OpenAI Chat Completions API (needs OPENAI_API_KEY)."""

    model: str = "gpt-4o-mini"
    api_key: str = ""
    base_url: str = "https://api.openai.com/v1"
    timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if not self.api_key:
            self.api_key = os.environ.get("OPENAI_API_KEY", "")

    @property
    def name(self) -> str:
        return f"OpenAI ({self.model})"

    def ping(self) -> bool:
        return bool(self.api_key.strip())

    def complete(self, *, system: str, user: str) -> str:
        if not self.api_key.strip():
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Create a key at https://platform.openai.com/api-keys "
                "and set it in your environment."
            )
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.4,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key.strip()}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"OpenAI request failed (HTTP {exc.code}). {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(
                "Could not reach OpenAI. Check your network connection and OPENAI_BASE_URL."
            ) from exc
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAI returned no choices: {data!r}")
        message = choices[0].get("message") or {}
        text = (message.get("content") or "").strip()
        if not text:
            raise RuntimeError(f"OpenAI returned empty content: {data!r}")
        return text


def _gemini_visible_text(parts: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for p in parts:
        if p.get("thought"):
            continue
        t = p.get("text")
        if t:
            chunks.append(t)
    return "".join(chunks).strip()


@dataclass
class GeminiClient:
    """Google Gemini API (free tier on AI Studio; needs GEMINI_API_KEY)."""

    model: str = "gemini-2.5-flash"
    api_key: str = ""
    base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    timeout_s: float = 60.0

    def __post_init__(self) -> None:
        if not self.api_key:
            self.api_key = os.environ.get("GEMINI_API_KEY", "") or os.environ.get(
                "GOOGLE_API_KEY", ""
            )

    @property
    def name(self) -> str:
        return f"Gemini ({self.model})"

    def ping(self) -> bool:
        return bool(self.api_key.strip())

    def complete(self, *, system: str, user: str) -> str:
        if not self.api_key.strip():
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Create a free key at "
                "https://aistudio.google.com/apikey and set it in your environment."
            )
        max_output = int(os.environ.get("GEMINI_MAX_OUTPUT_TOKENS", "1024"))
        body = json.dumps(
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {
                    "temperature": 0.4,
                    "maxOutputTokens": max_output,
                    "thinkingConfig": {"thinkingBudget": 0},
                },
            }
        ).encode("utf-8")
        url = (
            f"{self.base_url.rstrip('/')}/models/{self.model}:generateContent"
            f"?key={urllib.request.quote(self.api_key.strip(), safe='')}"
        )
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Gemini request failed (HTTP {exc.code}). {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(
                "Could not reach Google Gemini API. Check your network connection."
            ) from exc
        if data.get("promptFeedback", {}).get("blockReason"):
            raise RuntimeError(f"Gemini blocked the prompt: {data!r}")
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {data!r}")
        candidate = candidates[0]
        parts = (candidate.get("content") or {}).get("parts") or []
        text = _gemini_visible_text(parts)
        if not text:
            raise RuntimeError(f"Gemini returned empty content: {data!r}")
        return text


@dataclass
class OllamaClient:
    """Free local models via Ollama (https://ollama.com)."""

    model: str = "llama3.2"
    base_url: str = "http://localhost:11434"
    timeout_s: float = 45.0

    @property
    def name(self) -> str:
        return f"Ollama ({self.model})"

    def ping(self) -> bool:
        try:
            req = urllib.request.Request(
                f"{self.base_url.rstrip('/')}/api/tags", method="GET"
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def complete(self, *, system: str, user: str) -> str:
        body = json.dumps(
            {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {"temperature": 0.4},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Could not reach Ollama at {self.base_url}. Is Ollama running? (ollama serve)"
            ) from exc
        msg = data.get("message") or {}
        text = (msg.get("content") or "").strip()
        if not text:
            raise RuntimeError(f"Ollama returned empty message: {data!r}")
        return text


def get_default_client() -> LlmClient:
    """Pick client based on environment variables."""
    pref = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if pref == "openai":
        return OpenAIClient()
    if pref == "gemini":
        return GeminiClient()
    if pref == "ollama":
        return OllamaClient()

    # Automatic detection: Gemini -> OpenAI -> Ollama
    g = GeminiClient()
    if g.ping():
        return g
    o = OpenAIClient()
    if o.ping():
        return o
    ol = OllamaClient()
    if ol.ping():
        return ol
    # Default to Gemini guidance
    return g


def provider_status() -> dict[str, Any]:
    """Diagnostic info for UIs."""
    client = get_default_client()
    return {
        "active": client.name,
        "configured": client.ping(),
        "has_gemini": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
        "has_openai": bool(os.environ.get("OPENAI_API_KEY")),
        "ollama_up": OllamaClient().ping(),
    }
