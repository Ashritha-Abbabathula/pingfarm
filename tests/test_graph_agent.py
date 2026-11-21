"""The LangGraph agent must behave exactly like the plain agent: same steps, same replies.

Two agents get the same scripted conversations (own databases, same retriever and fake weather/places); every reply is compared.
Needs the corpus and the embedding model, like tests/test_agent.py."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "raw").exists(), reason="run scripts/fetch_corpus.py first")


class FakeClassifier:
    def __init__(self, label, prob):
        self.label, self.prob = label, prob

    def predict(self, image_bytes):
        return self.label, self.prob


@pytest.fixture(scope="module")
def parts():
    from pingfarm.generation import ExtractiveAnswerer
    from pingfarm.rag.chunking import chunk_all
    from pingfarm.rag.documents import load_documents
    from pingfarm.rag.embed import Embedder
    from pingfarm.rag.search import Retriever

    emb = Embedder()
    retr = Retriever(chunk_all(load_documents(), "fixed", header=True, size=200, overlap=40), emb)
    return emb, retr, ExtractiveAnswerer()


def build(cls, parts, classifier=None):
    from pingfarm.state import State
    from pingfarm.tools.weather import DayForecast

    emb, retr, ans = parts
    rainy = [DayForecast("d1", 0, 10, 20, 30), DayForecast("d2", 9, 90, 20, 30)]
    return cls(retr, ans, emb, State(), classifier=classifier, abstain_threshold=0.79,
               weather_fn=lambda lat, lon: rainy, price_fn=lambda crop, state: None,
               geocode_fn=lambda name, state, cache: (19.99, 73.79) if name.lower() == "nashik" else None)


CONVERSATIONS = {
    "advice then off-topic": [("text", "How do I control leaf curl virus in tomato?"), ("text", "What is the capital of France?")],
    "spray needs a place, then uses weather": [("text", "Can I spray tomorrow?"), ("loc", (17.4, 78.5)), ("text", "Is it ok to spray tomorrow?")],
    "place typed as words": [("text", "Can I spray tomorrow?"), ("text", "I live in Nashik, Maharashtra"), ("text", "Can I spray tomorrow?")],
    "unknown place": [("text", "Can I spray tomorrow?"), ("text", "I live in Atlantis, Maharashtra")],
    "price without and with a crop": [("text", "What is the rate in the mandi?"), ("text", "What is the potato rate in the mandi?")],
    "soil and planting date are remembered": [("text", "my soil is black"), ("text", "I planted tomato on 2026-10-01"), ("text", "What is the weather outlook for my crop?")],
    "alerts need a place and a crop": [("text", "alerts on"), ("text", "alerts off")],
    "delete my data": [("text", "How do I control leaf curl virus in tomato?"), ("text", "delete my data")],
    "empty message": [("text", "   ")],
    "hindi advice": [("text", "आलू में पछेती झुलसा रोग का प्रबंधन कैसे करें?")],
}


def play(agent, script, user):
    out = []
    for kind, payload in script:
        if kind == "text":
            r = agent.handle(user, text=payload)
        elif kind == "loc":
            r = agent.handle(user, location=payload)
        else:
            r = agent.handle(user, image=payload)
        out.append((r.text, r.abstained, [s["doc_id"] for s in r.sources], r.trace))
    return out


@pytest.mark.parametrize("name", list(CONVERSATIONS))
def test_graph_agent_replies_exactly_like_the_plain_agent(parts, name):
    from pingfarm.agent import Agent
    from pingfarm.graph_agent import GraphAgent

    plain = play(build(Agent, parts), CONVERSATIONS[name], "u")
    graph = play(build(GraphAgent, parts), CONVERSATIONS[name], "u")
    assert graph == plain


@pytest.mark.parametrize("label,prob", [("tomato__late_blight", 0.93), (None, 0.3), ("tomato__healthy", 0.95)])
def test_photo_paths_match(parts, label, prob):
    from pingfarm.agent import Agent
    from pingfarm.graph_agent import GraphAgent

    script = [("img", b"fake")]
    assert play(build(GraphAgent, parts, FakeClassifier(label, prob)), script, "p") == play(build(Agent, parts, FakeClassifier(label, prob)), script, "p")


def test_no_classifier_photo_message_matches(parts):
    from pingfarm.agent import Agent
    from pingfarm.graph_agent import GraphAgent

    script = [("img", b"fake")]
    assert play(build(GraphAgent, parts), script, "p") == play(build(Agent, parts), script, "p")


def test_graph_has_the_expected_steps_and_a_picture(parts):
    from pingfarm.graph_agent import GraphAgent

    agent = build(GraphAgent, parts)
    nodes = set(agent.graph.get_graph().nodes)
    assert {"intake", "photo", "profile", "route", "spray", "outlook", "price", "advice"} <= nodes
    diagram = agent.mermaid()
    assert "intake" in diagram and "advice" in diagram
