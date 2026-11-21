"""The LangChain pipeline, tested offline with a stand-in model (no network, no key)."""
import sys
from pathlib import Path

from langchain_core.runnables import RunnableLambda

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pingfarm.langchain_pipeline import (  # noqa: E402
    CitedAnswer, LangChainAnswerer, PingFarmRetriever, build_rag_chain, format_passages,
)
from pingfarm.rag.documents import Chunk  # noqa: E402
from pingfarm.rag.search import Hit  # noqa: E402


class FakeLLM:
    """Stands in for ChatGoogleGenerativeAI: `with_structured_output(CitedAnswer)` returns a runnable that records the prompt."""

    def __init__(self, reply: CitedAnswer):
        self.reply, self.seen = reply, []

    def with_structured_output(self, schema):
        assert schema is CitedAnswer

        def respond(prompt_value):
            self.seen.append(prompt_value.to_string())
            return self.reply

        return RunnableLambda(respond)


def _hit(text, doc="d1"):
    return Hit(Chunk(doc, 0, text, "Early blight", "http://x"), 1.0)


def test_prompt_shows_numbered_passages_and_the_question():
    llm = FakeLLM(CitedAnswer(answer="Spray early [1].", cited_passages=[1], sufficient_evidence=True))
    ans = LangChainAnswerer(llm).answer("When to spray?", [_hit("Spray at first sign."), _hit("Remove old leaves.", "d2")])
    prompt = llm.seen[0]
    assert "[1] Spray at first sign." in prompt and "[2] Remove old leaves." in prompt and "When to spray?" in prompt
    assert "Answer ONLY from the numbered passages" in prompt          # the same safety rules as the hand-built prompt
    assert ans.text == "Spray early [1]." and [s["doc_id"] for s in ans.sources] == ["d1", "d2"]


def test_the_same_dose_guard_runs_on_the_langchain_answer():
    llm = FakeLLM(CitedAnswer(answer="Use 2.5 g per litre [1]. Add 900 ml of copper per acre.", cited_passages=[1], sufficient_evidence=True))
    ans = LangChainAnswerer(llm).answer("dose?", [_hit("Spray mancozeb at 2.5 g per litre of water.")])
    assert "2.5 g" in ans.text and "900" not in ans.text and ans.guard_triggered


def test_insufficient_evidence_becomes_an_honest_not_sure():
    llm = FakeLLM(CitedAnswer(answer="Maybe use something.", cited_passages=[], sufficient_evidence=False))
    ans = LangChainAnswerer(llm).answer("dose?", [_hit("Unrelated text.")])
    assert "not sure" in ans.text.lower() and "Maybe" not in ans.text


class FakeRetriever:
    def search(self, query, mode="dense", k=3, rerank=False, balance_languages=False):
        self.args = (query, mode, k, rerank, balance_languages)
        return [_hit("Spray at first sign.", "tnau_1"), _hit("Remove old leaves.", "tnau_2")][:k]


def test_pingfarm_retriever_is_a_langchain_retriever_with_metadata():
    fake = FakeRetriever()
    docs = PingFarmRetriever(retriever=fake, k=2).invoke("blight?")
    assert [d.metadata["doc_id"] for d in docs] == ["tnau_1", "tnau_2"]
    assert fake.args == ("blight?", "dense", 2, True, True)           # same settings the app uses
    assert "[1] Spray at first sign." in format_passages(docs)


def test_full_chain_goes_retriever_prompt_model_typed_answer():
    llm = FakeLLM(CitedAnswer(answer="Spray early [1].", cited_passages=[1], sufficient_evidence=True))
    chain = build_rag_chain(PingFarmRetriever(retriever=FakeRetriever(), k=2), llm)
    out = chain.invoke("When to spray?")
    assert isinstance(out, CitedAnswer) and out.cited_passages == [1]
    assert "Remove old leaves." in llm.seen[0]
