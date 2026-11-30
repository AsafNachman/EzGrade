import pytest

from src import llm_client
from src.generator import build_placeholder_questions
from src.llm_client import API_KEY_ENV_VARS, BACKEND_ENV_VAR
from src.models import Exam, SyllabusTopic


@pytest.fixture(autouse=True)
def no_llm_backend(monkeypatch):
    """Guarantee tests never call a real LLM (Gemini or a local Ollama server)."""
    for env_var in API_KEY_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.setenv(BACKEND_ENV_VAR, "none")
    llm_client.select_ollama_model(None)
    llm_client.reset_provider_cache()
    yield
    llm_client.select_ollama_model(None)
    llm_client.reset_provider_cache()


@pytest.fixture
def sample_topics() -> list[SyllabusTopic]:
    return [
        SyllabusTopic(id="t1", title="Data Structures", subtopics=["Stacks", "Queues"]),
        SyllabusTopic(id="t2", title="Algorithms", subtopics=["Sorting"]),
    ]


@pytest.fixture
def sample_exam(sample_topics) -> Exam:
    return Exam(
        id="exam123",
        topics=sample_topics,
        difficulty="easy",
        questions=build_placeholder_questions(sample_topics, 4, "easy"),
    )
