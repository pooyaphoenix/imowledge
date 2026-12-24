"""Model providers. Any object with `name` and `complete()` works as a provider."""

from __future__ import annotations

import base64
import os
from typing import Protocol, runtime_checkable

import httpx

TIMEOUT = 600.0


class ProviderUnavailable(RuntimeError):
    """The model server cannot be reached or refuses the request."""


@runtime_checkable
class Provider(Protocol):
    name: str

    def complete(
        self, prompt: str, image: bytes | None = None, schema: dict | None = None
    ) -> str:
        """Return the model's text reply. `image` is PNG bytes.

        Providers may set `last_usage = {"input": n, "output": n}` for the report.
        """


def _post(url: str, payload: dict, headers: dict | None = None) -> dict:
    try:
        response = httpx.post(url, json=payload, headers=headers, timeout=TIMEOUT)
    except httpx.HTTPError as error:
        raise ProviderUnavailable(f"Cannot reach {url}: {error!r}") from error
    if response.is_error:
        message = f"{url} returned {response.status_code}: {response.text[:300]}"
        if response.status_code in (401, 403, 404, 429) or response.status_code >= 500:
            raise ProviderUnavailable(message)
        raise RuntimeError(message)
    return response.json()


def _b64(image: bytes) -> str:
    return base64.b64encode(image).decode()


def _usage(data: dict, input_key: str, output_key: str) -> dict:
    return {"input": data.get(input_key) or 0, "output": data.get(output_key) or 0}


class Ollama:
    def __init__(self, model: str, host: str | None = None):
        host = host or os.getenv("OLLAMA_HOST") or "http://localhost:11434"
        self.host = (host if "://" in host else f"http://{host}").rstrip("/")
        self.model = model
        self.name = f"ollama:{model}"
        self.last_usage: dict = {}

    def complete(self, prompt, image=None, schema=None):
        message = {"role": "user", "content": prompt}
        if image:
            message["images"] = [_b64(image)]
        context = int(os.getenv("IMOWLEDGE_NUM_CTX") or 8192)
        payload = {
            "model": self.model, "messages": [message], "stream": False,
            "options": {"temperature": 0, "num_ctx": context},
        }
        if schema:
            payload["format"] = schema
        data = _post(f"{self.host}/api/chat", payload)
        self.last_usage = _usage(data, "prompt_eval_count", "eval_count")
        return data["message"]["content"]

    def embed(self, text):
        payload = {"model": self.model, "input": text}
        return _post(f"{self.host}/api/embed", payload)["embeddings"][0]


# name: (default base URL, API key variable)
COMPATIBLE = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "lmstudio": ("http://localhost:1234/v1", "LMSTUDIO_API_KEY"),
    "vllm": ("http://localhost:8000/v1", "VLLM_API_KEY"),
}


class OpenAICompatible:
    """Any API with /chat/completions. `service` picks the default URL and key."""

    def __init__(
        self, model: str, base_url: str | None = None, api_key: str | None = None,
        service: str = "openai",
    ):
        default_url, key_var = COMPATIBLE[service]
        url = base_url or os.getenv(f"{service.upper()}_BASE_URL") or default_url
        self.base_url = url.rstrip("/")
        self.api_key = api_key or os.getenv(key_var, "")
        self.model = model
        self.name = f"{service}:{model}"
        self.last_usage: dict = {}

    def _headers(self):
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def complete(self, prompt, image=None, schema=None):
        content: list[dict] = [{"type": "text", "text": prompt}]
        if image:
            url = "data:image/png;base64," + _b64(image)
            content.append({"type": "image_url", "image_url": {"url": url}})
        payload = {"model": self.model, "messages": [{"role": "user", "content": content}]}
        data = _post(f"{self.base_url}/chat/completions", payload, self._headers())
        self.last_usage = _usage(data.get("usage") or {}, "prompt_tokens", "completion_tokens")
        return data["choices"][0]["message"]["content"]

    def embed(self, text):
        payload = {"model": self.model, "input": text}
        data = _post(f"{self.base_url}/embeddings", payload, self._headers())
        return data["data"][0]["embedding"]


class Anthropic:
    def __init__(self, model: str, api_key: str | None = None):
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY", "")
        self.model = model
        self.name = f"anthropic:{model}"
        self.last_usage: dict = {}

    def complete(self, prompt, image=None, schema=None):
        content: list[dict] = []
        if image:
            source = {"type": "base64", "media_type": "image/png", "data": _b64(image)}
            content.append({"type": "image", "source": source})
        content.append({"type": "text", "text": prompt})
        data = _post(
            "https://api.anthropic.com/v1/messages",
            {"model": self.model, "max_tokens": 8192,
             "messages": [{"role": "user", "content": content}]},
            {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
        )
        self.last_usage = _usage(data.get("usage") or {}, "input_tokens", "output_tokens")
        return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")


class Gemini:
    URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(self, model: str, api_key: str | None = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model = model
        self.name = f"gemini:{model}"
        self.last_usage: dict = {}

    def _call(self, method: str, payload: dict) -> dict:
        url = f"{self.URL}/{self.model}:{method}"
        return _post(url, payload, {"x-goog-api-key": self.api_key})

    def complete(self, prompt, image=None, schema=None):
        parts: list[dict] = [{"text": prompt}]
        if image:
            parts.append({"inline_data": {"mime_type": "image/png", "data": _b64(image)}})
        payload: dict = {"contents": [{"parts": parts}]}
        if schema:
            payload["generationConfig"] = {"responseMimeType": "application/json"}
        data = self._call("generateContent", payload)
        usage = data.get("usageMetadata") or {}
        self.last_usage = _usage(usage, "promptTokenCount", "candidatesTokenCount")
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])

    def embed(self, text):
        data = self._call("embedContent", {"content": {"parts": [{"text": text}]}})
        return data["embedding"]["values"]


NATIVE = {"ollama": Ollama, "anthropic": Anthropic, "gemini": Gemini}


def provider_table() -> list[tuple[str, str]]:
    rows = [
        ("ollama:<model>", "OLLAMA_HOST (default http://localhost:11434)"),
        ("anthropic:<model>", "ANTHROPIC_API_KEY"),
        ("gemini:<model>", "GEMINI_API_KEY"),
    ]
    for name, (url, key) in COMPATIBLE.items():
        rows.append((f"{name}:<model>", f"{key}, {name.upper()}_BASE_URL (default {url})"))
    return rows


def get_provider(spec: str):
    """Build a provider from '<provider>:<model>', e.g. 'ollama:gemma3:12b'."""
    kind, _, model = spec.partition(":")
    if model and kind in NATIVE:
        return NATIVE[kind](model)
    if model and kind in COMPATIBLE:
        return OpenAICompatible(model, service=kind)
    known = ", ".join([*NATIVE, *COMPATIBLE])
    raise ValueError(f"Bad model spec {spec!r}. Use '<provider>:<model>' with one of: {known}")
