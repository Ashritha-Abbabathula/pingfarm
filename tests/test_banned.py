"""No reply may advise a product that is not allowed, even when our own sources do."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pingfarm.banned import ADVICE, screen, warning_for  # noqa: E402


@pytest.mark.parametrize("sentence", [
    "Spray Endosulfan 2 ml per litre.",
    "Use monocrotophos on the crop.",
    "Apply Thimet granules in the furrow.",                # brand of phorate
    "Treat the seed with 5 g of Emisan.",
    "Make a bait with carbaryl and bran.",
    "फोरेट-10 जी को मिट्टी में मिलाएं।",
    "ఎండోసల్ఫాన్ లీటరు నీటికి 2 మి.లీ. పిచికారి చేయాలి.",
    "మోనోక్రోటోఫాస్ పిచికారి చేయాలి.",
])
def test_a_sentence_naming_a_blocked_product_is_removed(sentence):
    out, removed = screen("Remove infected leaves. " + sentence, "tomato")
    assert removed and sentence not in out and out.startswith("Remove infected leaves.") and ADVICE in out


def test_a_reply_about_allowed_products_is_untouched():
    reply = "1. Remove infected leaves.\n2. Spray Mancozeb at 2 g per litre [1]."
    assert screen(reply, "tomato") == (reply, [])


@pytest.mark.parametrize("word", ["गिलासों में पानी रखें।", "Spray in the evening."])
def test_ordinary_words_do_not_look_like_a_product(word):
    assert screen(word, "tomato") == (word, [])


def test_dimethoate_on_tomato_carries_a_caution_and_not_on_potato():
    assert "eaten raw" in screen("Spray Dimethoate 200 ml/ac.", "tomato")[0]
    assert "eaten raw" not in screen("Spray Dimethoate 200 ml/ac.", "potato")[0]


def test_a_question_about_a_banned_product_gets_a_clear_no():
    assert warning_for("Can I spray endosulfan on my tomato?").startswith("Do not use endosulfan: it is banned")
    assert "not allowed on vegetables" in warning_for("monocrotophos dose for potato")
    assert warning_for("How do I control whitefly?") is None


@pytest.mark.skipif(not (ROOT / "data" / "raw").exists(), reason="run scripts/fetch_corpus.py first")
def test_the_agent_applies_the_check_to_whatever_the_writer_returns():
    from pingfarm.agent import Agent
    from pingfarm.generation import Answer
    from pingfarm.rag.chunking import chunk_all
    from pingfarm.rag.documents import load_documents
    from pingfarm.rag.embed import Embedder
    from pingfarm.rag.search import Retriever
    from pingfarm.state import State

    class OldAdvice:
        def answer(self, question, hits, context=""):
            return Answer("Destroy infected plants. Then spray Endosulfan 2 ml per litre.", [], False)

    emb = Embedder()
    agent = Agent(Retriever(chunk_all(load_documents(), "fixed", header=True, size=200, overlap=40), emb), OldAdvice(), emb, State())
    reply = agent.handle("u", text="How do I control leaf curl virus in tomato?")
    assert "spray Endosulfan" not in reply.text and "banned in India" in reply.text and "removed advice on: endosulfan" in reply.trace
    asked = agent.handle("u", text="Can I use endosulfan?")
    assert asked.text.startswith("Do not use endosulfan")


def test_no_stray_list_number_is_left_behind():
    out, _ = screen("1. Remove infected leaves. 2. Treat furrows with PCNB.", "potato")
    assert out.startswith("1. Remove infected leaves.\n\nI left out") and " 2." not in out


def test_a_poison_not_on_the_lists_carries_a_warning():
    out, removed = screen("Dip tubers in mercuric chloride solution.", "potato")
    assert removed == [] and "highly toxic" in out
