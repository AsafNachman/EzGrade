"""Fail-safe access to a JSON-producing LLM, with pluggable backends.

Backends (Strategy pattern) are tried in order by :func:`get_provider`
(Chain of Responsibility):

1. **Gemini** - when ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``) is set.
2. **Ollama** - a local model served by `Ollama <https://ollama.com>`_. Needs no key
   and runs fully offline.

If no backend is available, :func:`ask_llm_json` returns the caller's fallback data,
and the app uses its rule-based parser and offline question generator instead.

The single public entry point, :func:`ask_llm_json`, NEVER raises for
network/API/parsing problems: it returns ``fallback_data`` instead.

Configuration (environment variables):
    EZGRADE_LLM                        - "auto" (default), "gemini", "ollama" or "none"
    GEMINI_API_KEY (or GOOGLE_API_KEY) - enables Gemini
    GEMINI_MODEL                       - overrides the default Gemini model
    OLLAMA_HOST                        - Ollama server URL (default http://localhost:11434)
    OLLAMA_MODEL                       - local model to use (default: best installed chat model;
                                         the app's sidebar can also switch it at runtime)
    OLLAMA_NUM_CTX                     - context window in tokens (default 8192)
"""

from __future__ import annotations

import copy
import json
import logging
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import requests
from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

BACKEND_ENV_VAR = "EZGRADE_LLM"
BACKENDS = ("auto", "gemini", "ollama", "none")

DEFAULT_MODEL = "gemini-2.5-flash"
API_KEY_ENV_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
REQUEST_TIMEOUT_MS = 60_000

DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_PORT = 11434
OLLAMA_PROBE_TIMEOUT_S = 1.5
# The first call loads the model into memory, which can take a minute for large models.
OLLAMA_REQUEST_TIMEOUT_S = 600
DEFAULT_OLLAMA_CONTEXT_TOKENS = 8_192
OLLAMA_KEEP_ALIVE = "30m"
# Auto-selection prefers these families (best JSON + multilingual quality first).
OLLAMA_PREFERRED_FAMILIES = (
    "gemma4", "qwen3", "gemma3", "qwen2.5", "llama3.3", "llama3.1", "mistral-small",
    "mistral-nemo", "phi4", "llama3", "mistral", "gemma2", "qwen2",
)
# Bigger dense models are usually too slow on consumer GPUs; used only if nothing else exists.
OLLAMA_MAX_AUTO_PARAMS_B = 30.0
# Suggested when Ollama has no model: fast on an 8 GB GPU, good at math and Hebrew.
RECOMMENDED_OLLAMA_MODEL = "qwen3:8b"

_PROVIDER_CACHE_TTL_S = 30.0

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_PARAM_SIZE_RE = re.compile(r"([\d.]+)\s*([BM])", re.IGNORECASE)

_JSON_INSTRUCTIONS = (
    "\n\nRespond with a single valid JSON object only. "
    "Do not wrap it in markdown code fences and do not add any commentary."
)


# --------------------------------------------------------------------------- #
# Providers
# --------------------------------------------------------------------------- #
class LLMProvider(ABC):
    """One LLM backend that turns a prompt into raw JSON text."""

    name: str

    @property
    @abstractmethod
    def model(self) -> str:
        """Model identifier shown to the user."""

    @abstractmethod
    def generate(self, prompt: str, json_schema: dict[str, Any] | None = None) -> str:
        """Return the raw model output for ``prompt``. May raise on any failure."""

    @property
    def label(self) -> str:
        return f"{self.name} ({self.model})"


def get_api_key() -> str | None:
    for env_var in API_KEY_ENV_VARS:
        value = os.environ.get(env_var, "").strip()
        if value:
            return value
    return None


def get_model_name() -> str:
    return os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_MODEL


def _call_gemini(prompt: str, api_key: str, model: str) -> str:
    # Imported lazily so the app (and tests) work even if the SDK is missing.
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS))
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.4,
        ),
    )
    return response.text or ""


class GeminiProvider(LLMProvider):
    name = "Gemini"

    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    def generate(self, prompt: str, json_schema: dict[str, Any] | None = None) -> str:
        return _call_gemini(prompt, self._api_key, self._model)


def get_ollama_host() -> str:
    """Client URL of the Ollama server, normalized like the official Ollama client does.

    ``OLLAMA_HOST`` is also the *server's* bind address, so it is often "0.0.0.0"
    (listen on every interface) or lacks a scheme/port; clients must connect to
    127.0.0.1 and the default port 11434 in those cases.
    """
    value = os.environ.get("OLLAMA_HOST", "").strip() or DEFAULT_OLLAMA_HOST
    if "://" not in value:
        value = f"http://{value}"
    parsed = urlsplit(value)
    host = parsed.hostname or "127.0.0.1"
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    if ":" in host:
        host = f"[{host}]"
    port = parsed.port or (443 if parsed.scheme == "https" else DEFAULT_OLLAMA_PORT)
    return f"{parsed.scheme}://{host}:{port}{parsed.path.rstrip('/')}"


def get_ollama_context_tokens() -> int:
    value = os.environ.get("OLLAMA_NUM_CTX", "").strip()
    return int(value) if value.isdigit() and int(value) >= 2048 else DEFAULT_OLLAMA_CONTEXT_TOKENS


def _parameter_billions(model_info: dict[str, Any]) -> float:
    match = _PARAM_SIZE_RE.search(str(model_info.get("details", {}).get("parameter_size", "")))
    if match is None:
        return 0.0
    value = float(match.group(1))
    return value if match.group(2).upper() == "B" else value / 1000


def _is_chat_model(model_info: dict[str, Any]) -> bool:
    name = model_info.get("name", "").lower()
    capabilities = model_info.get("capabilities")
    if capabilities is not None and "completion" not in capabilities:
        return False
    return "embed" not in name


def choose_ollama_model(models: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the best installed chat model: preferred family first, then the largest that fits.

    Ranking key (lower is better): (too big?, family rank, -parameter count).
    """
    candidates = [model for model in models if _is_chat_model(model)]
    if not candidates:
        return None

    def family_rank(name: str) -> int:
        base = name.lower()
        return next(
            (i for i, family in enumerate(OLLAMA_PREFERRED_FAMILIES) if base.startswith(family)),
            len(OLLAMA_PREFERRED_FAMILIES),
        )

    def rank(model: dict[str, Any]) -> tuple[bool, int, float]:
        size = _parameter_billions(model)
        return size > OLLAMA_MAX_AUTO_PARAMS_B, family_rank(model.get("name", "")), -size

    return min(candidates, key=rank)


class OllamaProvider(LLMProvider):
    name = "Ollama"

    def __init__(self, host: str, model: str, supports_thinking: bool = False) -> None:
        self._host = host
        self._model = model
        self._supports_thinking = supports_thinking

    @property
    def model(self) -> str:
        return self._model

    @staticmethod
    def _load_options() -> dict[str, Any]:
        # Ollama reloads the model whenever num_ctx changes, so every request
        # (including the warm-up) must send the same value.
        return {"num_ctx": get_ollama_context_tokens()}

    def _payload(self, prompt: str, json_schema: dict[str, Any] | None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            # A JSON schema makes Ollama constrain decoding to that exact structure.
            "format": json_schema if json_schema is not None else "json",
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": {"temperature": 0.4, **self._load_options()},
        }
        if self._supports_thinking:
            # Reasoning traces are slow and would break the JSON output.
            payload["think"] = False
        return payload

    def generate(self, prompt: str, json_schema: dict[str, Any] | None = None) -> str:
        response = requests.post(
            f"{self._host}/api/chat",
            json=self._payload(prompt, json_schema),
            timeout=OLLAMA_REQUEST_TIMEOUT_S,
        )
        response.raise_for_status()
        return response.json().get("message", {}).get("content", "")

    def warm_up(self) -> None:
        """Load the model into memory so the first real request is fast."""
        requests.post(
            f"{self._host}/api/generate",
            json={"model": self._model, "keep_alive": OLLAMA_KEEP_ALIVE, "options": self._load_options()},
            timeout=OLLAMA_REQUEST_TIMEOUT_S,
        )


@dataclass(frozen=True)
class OllamaModel:
    """An installed Ollama chat model, as shown in the app's model picker."""

    name: str
    parameters_b: float
    size_gb: float


def _fetch_ollama_tags() -> list[dict[str, Any]] | None:
    """Installed models reported by the Ollama server, or ``None`` if it is not reachable."""
    try:
        response = requests.get(f"{get_ollama_host()}/api/tags", timeout=OLLAMA_PROBE_TIMEOUT_S)
        response.raise_for_status()
        return list(response.json().get("models", []))
    except (requests.RequestException, ValueError):
        return None


def _matches(model_info: dict[str, Any], wanted: str) -> bool:
    return model_info.get("name") in (wanted, f"{wanted}:latest")


def _detect_ollama() -> OllamaProvider | None:
    models = _ollama_tags()
    if models is None:
        return None

    wanted = get_ollama_model_setting()
    chosen = next((m for m in models if _matches(m, wanted)), None) if wanted else None
    if wanted and chosen is None:
        logger.warning("Ollama model %r is not installed; choosing one automatically.", wanted)
    if chosen is None:
        chosen = choose_ollama_model(models)
    if chosen is None:
        logger.info("Ollama is running but has no chat model installed.")
        return None
    return OllamaProvider(get_ollama_host(), chosen["name"], "thinking" in (chosen.get("capabilities") or ()))


# --------------------------------------------------------------------------- #
# Provider selection
# --------------------------------------------------------------------------- #
_provider_cache: tuple[float, LLMProvider | None] | None = None
_tags_cache: tuple[float, list[dict[str, Any]] | None] | None = None
_selected_ollama_model: str | None = None
# Re-entrant: get_provider() holds the lock while _detect_ollama() reads the tags cache.
_cache_lock = threading.RLock()


def _ollama_tags() -> list[dict[str, Any]] | None:
    """Cached :func:`_fetch_ollama_tags`, so Streamlit reruns do not probe the server every time."""
    global _tags_cache
    with _cache_lock:
        now = time.monotonic()
        if _tags_cache is None or now - _tags_cache[0] > _PROVIDER_CACHE_TTL_S:
            _tags_cache = (now, _fetch_ollama_tags())
        return _tags_cache[1]


def list_ollama_models() -> list[OllamaModel] | None:
    """Installed chat models, smallest (fastest) first; ``None`` if Ollama is not running."""
    models = _ollama_tags()
    if models is None:
        return None
    found = [
        OllamaModel(m["name"], _parameter_billions(m), round(m.get("size", 0) / 1e9, 1))
        for m in models
        if _is_chat_model(m) and m.get("name")
    ]
    return sorted(found, key=lambda model: (model.parameters_b, model.name))


def get_ollama_model_setting() -> str | None:
    """The model chosen in the app, else ``OLLAMA_MODEL``, else ``None`` (choose automatically)."""
    return _selected_ollama_model or os.environ.get("OLLAMA_MODEL", "").strip() or None


def select_ollama_model(name: str | None) -> None:
    """Use ``name`` for every following request (``None`` restores the default choice)."""
    global _selected_ollama_model, _provider_cache
    name = (name or "").strip() or None
    with _cache_lock:
        if name != _selected_ollama_model:
            _selected_ollama_model = name
            _provider_cache = None


def get_backend_setting() -> str:
    value = os.environ.get(BACKEND_ENV_VAR, "").strip().lower() or "auto"
    return value if value in BACKENDS else "auto"


def _resolve_provider() -> LLMProvider | None:
    setting = get_backend_setting()
    if setting == "none":
        return None
    if setting in ("auto", "gemini"):
        api_key = get_api_key()
        if api_key is not None:
            return GeminiProvider(api_key, get_model_name())
    if setting in ("auto", "ollama"):
        return _detect_ollama()
    return None


def get_provider() -> LLMProvider | None:
    """Return the active backend, or ``None`` when no LLM is reachable.

    The result is cached for a few seconds, because Streamlit calls this on every
    rerun and probing Ollama is a network request.
    """
    global _provider_cache
    with _cache_lock:
        now = time.monotonic()
        if _provider_cache is None or now - _provider_cache[0] > _PROVIDER_CACHE_TTL_S:
            _provider_cache = (now, _resolve_provider())
        return _provider_cache[1]


def reset_provider_cache() -> None:
    """Forget the detected backend and installed models (e.g. after ``ollama pull``)."""
    global _provider_cache, _tags_cache
    with _cache_lock:
        _provider_cache = None
        _tags_cache = None


def is_llm_available() -> bool:
    return get_provider() is not None


def describe_backend() -> str | None:
    """Human-readable name of the active backend, e.g. ``"Ollama (gemma4:26b)"``."""
    provider = get_provider()
    return provider.label if provider is not None else None


_warmed_up: set[str] = set()


def warm_up_in_background() -> None:
    """Start loading a local model in a background thread (once per model)."""
    provider = get_provider()
    if not isinstance(provider, OllamaProvider) or provider.model in _warmed_up:
        return
    _warmed_up.add(provider.model)

    def _run() -> None:
        try:
            provider.warm_up()
        except requests.RequestException as exc:
            logger.info("Could not pre-load %s: %s", provider.label, exc)

    threading.Thread(target=_run, name="ezgrade-ollama-warmup", daemon=True).start()


# --------------------------------------------------------------------------- #
# JSON requests
# --------------------------------------------------------------------------- #
def extract_json_text(raw: str) -> str:
    """Strip reasoning blocks, markdown fences and surrounding chatter; return the JSON object text."""
    raw = _THINK_BLOCK_RE.sub("", raw)
    match = _CODE_FENCE_RE.match(raw)
    text = match.group(1) if match else raw.strip()
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return text


def ask_llm_json(
    prompt: str,
    fallback_data: dict,
    *,
    response_model: type[BaseModel] | None = None,
    json_schema: dict[str, Any] | None = None,
) -> dict:
    """Ask the active LLM for a JSON object; return ``fallback_data`` on any failure.

    Schema enforcement:
      * If ``response_model`` is given, the response must validate against it.
      * Otherwise the response must contain every top-level key of ``fallback_data``.

    ``json_schema`` (or, if omitted, the schema of ``response_model``) is passed to
    backends that support constrained decoding (Ollama).

    A deep copy of ``fallback_data`` is returned so callers can mutate the
    result without corrupting shared defaults.
    """
    provider = get_provider()
    if provider is None:
        logger.info("No LLM backend available; using fallback data.")
        return copy.deepcopy(fallback_data)

    if json_schema is None and response_model is not None:
        json_schema = response_model.model_json_schema()

    try:
        raw_text = provider.generate(prompt + _JSON_INSTRUCTIONS, json_schema)
        data = json.loads(extract_json_text(raw_text))
        if not isinstance(data, dict):
            raise ValueError(f"expected a JSON object, got {type(data).__name__}")

        if response_model is not None:
            return response_model.model_validate(data).model_dump(mode="json")

        missing_keys = set(fallback_data) - set(data)
        if missing_keys:
            raise ValueError(f"response is missing keys: {sorted(missing_keys)}")
        return data
    except (ValidationError, ValueError) as exc:
        logger.warning("%s returned unusable JSON (%s); using fallback data.", provider.label, exc)
    except Exception as exc:  # network errors, quota, auth, missing SDK, ...
        logger.warning("%s call failed (%s: %s); using fallback data.", provider.label, type(exc).__name__, exc)
    return copy.deepcopy(fallback_data)
