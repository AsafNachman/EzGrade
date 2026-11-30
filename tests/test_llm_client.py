import pytest
import requests

from src import llm_client
from src.llm_client import (
    GeminiProvider,
    OllamaModel,
    OllamaProvider,
    ask_llm_json,
    choose_ollama_model,
    extract_json_text,
    get_provider,
    list_ollama_models,
    select_ollama_model,
)
from src.models import StrictModel

FALLBACK = {"answer": "fallback", "items": [1, 2]}


class Answer(StrictModel):
    answer: str
    items: list[int]


class FakeResponse:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self._payload = payload
        self.status_code = status

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")


def _model(name: str, size: str, capabilities: list[str] | None = None) -> dict:
    return {"name": name, "details": {"parameter_size": size}, "capabilities": capabilities or ["completion"]}


@pytest.fixture
def gemini_backend(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv(llm_client.BACKEND_ENV_VAR, "gemini")
    llm_client.reset_provider_cache()


def fake_gemini(monkeypatch, text: str | Exception):
    def _call(prompt, api_key, model):
        if isinstance(text, Exception):
            raise text
        return text

    monkeypatch.setattr(llm_client, "_call_gemini", _call)


# --------------------------------------------------------------------------- fallback behaviour


def test_no_backend_returns_fallback_copy():
    result = ask_llm_json("prompt", FALLBACK)
    assert result == FALLBACK
    assert result is not FALLBACK


@pytest.mark.parametrize(
    "raw",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        'Sure! Here you go: {"a": 1} Hope that helps.',
        '<think>let me think {"b": 2}</think>{"a": 1}',
    ],
)
def test_extract_json_text(raw):
    assert extract_json_text(raw) == '{"a": 1}'


def test_valid_response_is_returned(monkeypatch, gemini_backend):
    fake_gemini(monkeypatch, '```json\n{"answer": "llm", "items": [3]}\n```')
    assert ask_llm_json("prompt", FALLBACK, response_model=Answer) == {"answer": "llm", "items": [3]}


@pytest.mark.parametrize(
    "response",
    ["not json at all", "[1, 2, 3]", '{"answer": "missing items key"}', RuntimeError("network down")],
)
def test_bad_responses_fall_back(monkeypatch, gemini_backend, response):
    fake_gemini(monkeypatch, response)
    assert ask_llm_json("prompt", FALLBACK) == FALLBACK


def test_schema_mismatch_falls_back(monkeypatch, gemini_backend):
    fake_gemini(monkeypatch, '{"answer": "llm", "items": ["not-an-int"]}')
    assert ask_llm_json("prompt", FALLBACK, response_model=Answer) == FALLBACK


# --------------------------------------------------------------------------- provider selection


def test_backend_none_disables_llm(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert get_provider() is None


def test_auto_prefers_gemini_when_key_is_set(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv(llm_client.BACKEND_ENV_VAR, "auto")
    assert isinstance(get_provider(), GeminiProvider)


def test_auto_uses_ollama_without_key(monkeypatch):
    monkeypatch.setenv(llm_client.BACKEND_ENV_VAR, "auto")
    models = [_model("llama3:8b", "8.0B"), _model("gemma4:26b", "25.8B", ["completion", "thinking"])]
    monkeypatch.setattr(llm_client.requests, "get", lambda url, timeout: FakeResponse({"models": models}))

    provider = get_provider()

    assert isinstance(provider, OllamaProvider)
    assert provider.model == "gemma4:26b"
    assert provider.label == "Ollama (gemma4:26b)"


def test_auto_without_key_or_ollama_is_offline(monkeypatch):
    monkeypatch.setenv(llm_client.BACKEND_ENV_VAR, "auto")

    def refuse(url, timeout):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(llm_client.requests, "get", refuse)
    assert get_provider() is None


def test_ollama_model_env_var_overrides_choice(monkeypatch):
    monkeypatch.setenv(llm_client.BACKEND_ENV_VAR, "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3:8b")
    models = [_model("llama3:8b", "8.0B"), _model("gemma4:26b", "25.8B")]
    monkeypatch.setattr(llm_client.requests, "get", lambda url, timeout: FakeResponse({"models": models}))
    assert get_provider().model == "llama3:8b"


def test_selected_model_overrides_env_var(monkeypatch):
    monkeypatch.setenv(llm_client.BACKEND_ENV_VAR, "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3:8b")
    models = [_model("llama3:8b", "8.0B"), _model("qwen3:8b", "8.2B")]
    monkeypatch.setattr(llm_client.requests, "get", lambda url, timeout: FakeResponse({"models": models}))

    assert get_provider().model == "llama3:8b"
    select_ollama_model("qwen3:8b")
    assert get_provider().model == "qwen3:8b"
    select_ollama_model(None)
    assert get_provider().model == "llama3:8b"


def test_missing_selected_model_falls_back_to_auto_choice(monkeypatch):
    monkeypatch.setenv(llm_client.BACKEND_ENV_VAR, "ollama")
    models = [_model("llama3:8b", "8.0B"), _model("qwen3:8b", "8.2B")]
    monkeypatch.setattr(llm_client.requests, "get", lambda url, timeout: FakeResponse({"models": models}))
    select_ollama_model("not-installed:1b")
    assert get_provider().model == "qwen3:8b"


def test_list_ollama_models_sorted_fastest_first(monkeypatch):
    models = [
        {**_model("gemma4:26b", "25.8B"), "size": 17_000_000_000},
        _model("nomic-embed-text:latest", "137M", ["embedding"]),
        {**_model("qwen3:8b", "8.2B"), "size": 5_200_000_000},
    ]
    monkeypatch.setattr(llm_client.requests, "get", lambda url, timeout: FakeResponse({"models": models}))
    assert list_ollama_models() == [
        OllamaModel("qwen3:8b", 8.2, 5.2),
        OllamaModel("gemma4:26b", 25.8, 17.0),
    ]


def test_list_ollama_models_distinguishes_not_running_from_empty(monkeypatch):
    def refuse(url, timeout):
        raise requests.ConnectionError("connection refused")

    monkeypatch.setattr(llm_client.requests, "get", refuse)
    assert list_ollama_models() is None

    llm_client.reset_provider_cache()
    monkeypatch.setattr(llm_client.requests, "get", lambda url, timeout: FakeResponse({"models": []}))
    assert list_ollama_models() == []


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        (None, "http://127.0.0.1:11434"),
        ("0.0.0.0", "http://127.0.0.1:11434"),
        ("0.0.0.0:8080", "http://127.0.0.1:8080"),
        ("gpu-box", "http://gpu-box:11434"),
        ("https://ollama.example.com/", "https://ollama.example.com:443"),
        ("http://localhost:11434", "http://localhost:11434"),
    ],
)
def test_ollama_host_is_normalized_for_clients(monkeypatch, env_value, expected):
    if env_value is None:
        monkeypatch.delenv("OLLAMA_HOST", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_HOST", env_value)
    assert llm_client.get_ollama_host() == expected


@pytest.mark.parametrize(
    ("models", "expected"),
    [
        # Preferred family wins over size.
        ([_model("llama3:8b", "8.0B"), _model("qwen2.5:14b", "14.8B")], "qwen2.5:14b"),
        # Within a family, the largest model that fits is chosen; huge dense models are avoided.
        ([_model("qwen2.5:14b", "14.8B"), _model("qwen2.5:32b", "32.8B")], "qwen2.5:14b"),
        # Embedding models are never chosen.
        ([_model("nomic-embed-text:latest", "137M", ["embedding"]), _model("phi3:mini", "3.8B")], "phi3:mini"),
        ([_model("nomic-embed-text:latest", "137M", ["embedding"])], None),
        ([], None),
    ],
)
def test_choose_ollama_model(models, expected):
    chosen = choose_ollama_model(models)
    assert (chosen["name"] if chosen else None) == expected


def test_ollama_request_uses_schema_and_disables_thinking(monkeypatch):
    sent = {}

    def fake_post(url, json, timeout):
        sent.update(url=url, payload=json)
        return FakeResponse({"message": {"content": '{"answer": "local", "items": [7]}'}})

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    monkeypatch.setattr(llm_client, "get_provider", lambda: OllamaProvider("http://ollama:11434", "gemma4:26b", True))

    assert ask_llm_json("prompt", FALLBACK, response_model=Answer) == {"answer": "local", "items": [7]}
    assert sent["url"] == "http://ollama:11434/api/chat"
    assert sent["payload"]["format"]["properties"].keys() == {"answer", "items"}
    assert sent["payload"]["think"] is False
    assert sent["payload"]["stream"] is False


def test_warm_up_uses_the_same_context_size_as_requests(monkeypatch):
    payloads = []
    monkeypatch.setattr(
        llm_client.requests,
        "post",
        lambda url, json, timeout: payloads.append(json) or FakeResponse({"message": {"content": "{}"}}),
    )
    provider = OllamaProvider("http://ollama:11434", "llama3:8b")

    provider.warm_up()
    provider.generate("prompt")

    assert payloads[0]["options"]["num_ctx"] == payloads[1]["options"]["num_ctx"]


def test_ollama_http_error_falls_back(monkeypatch):
    monkeypatch.setattr(llm_client.requests, "post", lambda url, json, timeout: FakeResponse({}, status=500))
    monkeypatch.setattr(llm_client, "get_provider", lambda: OllamaProvider("http://ollama:11434", "llama3:8b"))
    assert ask_llm_json("prompt", FALLBACK) == FALLBACK
