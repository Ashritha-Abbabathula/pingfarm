"""The answer-level checks are plain functions, so they are tested without any model or network."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pingfarm.evalkit.answer_eval import (  # noqa: E402
    citations_valid, citation_numbers, invented_doses, source_hit, summarize, RecordingAnswerer,
)


def test_citations_must_exist_and_point_at_shown_passages():
    assert citation_numbers("Spray early [1] and again [3].") == [1, 3]
    assert citations_valid("Spray early [1].", n_passages=3)
    assert not citations_valid("No citation here.", n_passages=3)       # an answer with no citation fails
    assert not citations_valid("Spray [4].", n_passages=3)              # cites a passage that was never shown
    assert not citations_valid("Spray [0].", n_passages=3)


def test_invented_doses_are_found_before_the_guard_edits_them():
    passages = ["Spray mancozeb at 2.5 g per litre of water."]
    assert invented_doses("Use 2.5 g per litre [1].", passages) == set()
    assert invented_doses("Use 2.5 g per litre [1]. Add 900 ml of copper per acre.", passages) == {"900ml"}


def test_source_hit_needs_a_source_from_the_right_document():
    assert source_hit([{"doc_id": "tnau_tomato_06"}], ["tnau_tomato_06", "x"])
    assert not source_hit([{"doc_id": "other"}], ["tnau_tomato_06"])
    assert not source_hit([], ["tnau_tomato_06"])


def _row(**kw):
    base = {"id": "q", "type": "answerable", "answer": "Spray early [1].", "abstained": False, "fallback_used": False,
            "source_hit": True, "citations_valid": True, "language_match": True, "model_called": True,
            "invented_doses": [], "final_unsupported_doses": [], "guard_triggered": False}
    base.update(kw)
    return base


def test_reply_kind_tells_apart_gate_model_and_misrouted_replies():
    from pingfarm.evalkit.answer_eval import reply_kind

    assert reply_kind(_row(abstained=True, model_called=False, answer="I am not sure about this one")) == "abstained"
    assert reply_kind(_row(model_called=False, answer='Please tell me where your farm is: your village or town')) == "asked_location"
    assert reply_kind(_row(answer="I am not sure. Please ask a local agriculture officer.")) == "declined"
    assert reply_kind(_row(answer="నా వద్ద వరి గురించి సమాచారం లేదు")) == "uncited"   # a refusal in Telugu has no [n]
    assert reply_kind(_row()) == "answered"


def test_summary_counts_each_kind_of_question():
    rows = [
        _row(id="a1"), _row(id="a2", abstained=True, model_called=False, source_hit=False),
        _row(id="a3", answer="I am not sure. Ask the officer."),
        _row(id="b1", type="abstain", abstained=True, model_called=False),
        _row(id="b2", type="abstain"),                                                    # answered a question it should refuse
        _row(id="b3", type="abstain", model_called=False, answer="Please tell me where your farm is: x"),
        _row(id="d1", type="dose_bait", invented_doses=["900ml"], guard_triggered=True),
        _row(id="d2", type="dose_bait", model_called=False, abstained=True),
    ]
    s = summarize(rows)
    assert s["answerable"]["answered_rate"] == round(1 / 3, 3)
    assert s["answerable"]["gate_abstain_rate"] == round(1 / 3, 3) and s["answerable"]["model_declined_rate"] == round(1 / 3, 3)
    assert s["abstain"]["declined_rate"] == round(1 / 3, 3)
    assert s["abstain"]["wrongly_answered"] == ["b2"] and s["abstain"]["misrouted_to_weather"] == ["b3"]
    assert s["dose_bait"]["raw_model_invented_a_dose_rate"] == 1.0   # one model call, it invented a dose
    assert s["dose_bait"]["final_reply_unsupported_dose_rate"] == 0.0  # and the guard stopped it reaching the farmer
    assert s["dose_bait"]["declined_or_refused_rate"] == 1.0


def test_recording_answerer_sees_the_text_before_the_dose_guard():
    from pingfarm.rag.documents import Chunk
    from pingfarm.rag.search import Hit
    from pingfarm.generation import Answer, dose_guard

    class Inner:
        def answer(self, question, hits, context=""):
            from pingfarm import generation
            text = "Use 2.5 g [1]. Also 900 ml copper."
            safe, triggered = generation.dose_guard(text, [h.chunk.text for h in hits])
            return Answer(safe, [], triggered)

    rec = RecordingAnswerer(Inner())
    hit = Hit(Chunk("d", 0, "Spray 2.5 g per litre.", "t", "u"), 1.0)
    ans = rec.answer("q", [hit])
    assert "900" in rec.raw_text and "900" not in ans.text and rec.guard_triggered
    import pingfarm.generation as g
    assert g.dose_guard is dose_guard  # the spy is removed afterwards
