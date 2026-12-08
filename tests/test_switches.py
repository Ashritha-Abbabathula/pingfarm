"""The two switches that put the LangGraph engine and the LangChain answerer into the running app."""
import pytest

from pingfarm import app as app_module
from pingfarm import generation


class _Nothing:
    def __init__(self, *args, **kwargs):
        pass


def _build(monkeypatch):
    """build_agent without loading any model: only the choice of engine and answerer is under test."""
    from pingfarm import agent as agent_module

    seen = {}

    def fake_init(self, retriever, answerer, *args, **kwargs):
        seen["answerer"] = answerer

    monkeypatch.setattr(app_module, "load_documents", lambda: [])
    monkeypatch.setattr(app_module, "chunk_all", lambda *a, **k: [])
    monkeypatch.setattr(app_module, "Embedder", _Nothing)
    monkeypatch.setattr(app_module, "Retriever", _Nothing)
    monkeypatch.setattr(agent_module.Agent, "__init__", fake_init)
    try:
        from pingfarm import graph_agent
    except ImportError:
        pytest.skip("langgraph is not installed")
    monkeypatch.setattr(graph_agent.GraphAgent, "_build_graph", lambda self: None)
    engine = app_module.build_agent(state=object())
    return type(engine).__name__, seen["answerer"]


def test_default_is_the_plain_agent(monkeypatch):
    engine, answerer = _build(monkeypatch)
    assert engine == "Agent" and isinstance(answerer, generation.ExtractiveAnswerer)  # no key in tests


def test_engine_switch_runs_the_graph_agent(monkeypatch):
    monkeypatch.setenv("PINGFARM_ENGINE", "LangGraph")
    assert _build(monkeypatch)[0] == "GraphAgent"


def test_answerer_switch_uses_langchain_with_the_same_safety_net(monkeypatch):
    monkeypatch.setenv("PINGFARM_ANSWERER", "langchain")
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    answerer = generation.choose_answerer()
    assert answerer.label.startswith("LangChainAnswerer")
    assert isinstance(answerer.fallback, generation.ExtractiveAnswerer)


def test_answerer_switch_without_a_key_stays_on_quoting(monkeypatch):
    monkeypatch.setenv("PINGFARM_ANSWERER", "langchain")
    assert isinstance(generation.choose_answerer(), generation.ExtractiveAnswerer)
