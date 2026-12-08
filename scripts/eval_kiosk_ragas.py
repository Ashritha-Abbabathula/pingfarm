"""RAGAS on the village-centre bot: questions typed in Telugu, Tamil and English go through the whole new flow
(Gemini reads them, retrieval and the guarded answerer reply in English), then RAGAS judges the English answer against
the passages it was written from. The translation step is checked separately, in code (brain.same_facts).

    python scripts/eval_kiosk_ragas.py       -> results/kiosk_ragas.json

Small and AI-written, scored by a Gemini judge: indicative only.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

from pingfarm.app import build_agent  # noqa: E402
from pingfarm.evalkit.ragas_eval import mean, ragas_scores  # noqa: E402
from pingfarm.kiosk import KioskAgent  # noqa: E402
from pingfarm.state import State  # noqa: E402

QUESTIONS = [
    "How do I control early blight in tomato?",
    "naa tomato aakulu mudathalu paduthunnayi, em cheyali?",
    "உருளைக்கிழங்கில் late blight வராமல் தடுக்க என்ன செய்ய வேண்டும்?",
    "టమాటాలో బాక్టీరియల్ విల్ట్ ఎలా అరికట్టాలి?",
    "thakkali chediyil whitefly irukku, enna pannanum",
    "How much fertiliser does a potato crop need?",
    "naa bangaladumpa panta lo early blight undi, em mandu kottali?",
    "What soil does tomato need?",
]


def main():
    import os

    os.environ["PINGFARM_MODE"] = "classic"
    agent = build_agent(State())
    kiosk = KioskAgent(agent)
    kiosk.brain.translate = lambda english, language, romanised: english  # judge the English the translation is made from
    seen: list = []
    write = agent.answerer.answer

    def record(question, hits, context=""):
        answer = write(question, hits, context)
        seen.append((question, hits, answer, getattr(agent.answerer, "label", "")))
        return answer

    agent.answerer.answer = record
    for t in ["▶️ Start", "➕ New farmer", "Eval", "English"]:
        kiosk.handle("eval", t)

    rows, notes = [], []
    for i, question in enumerate(QUESTIONS, 1):
        seen.clear()
        reply = kiosk.handle("eval", question)
        english = next((t.split("in English: ", 1)[1] for t in reply.trace if t.startswith("in English: ")), question)
        quoted = bool(seen) and seen[-1][2].text.startswith("Here is what trusted sources say")
        kind = "refused" if reply.abstained else "answered by rules" if not seen else "quoted (model unavailable)" if quoted else "written"
        notes.append({"id": f"k{i}", "typed": question, "read_as": english, "kind": kind, "reply": reply.text})
        print(f"k{i} {kind}: {english}", flush=True)
        if kind == "written":
            rows.append({"id": f"k{i}", "question": english, "answer": seen[-1][2].text,
                         "contexts": [h.chunk.text for h in seen[-1][1]]})
        time.sleep(20)  # the free limit is small

    scores = ragas_scores(rows) if rows else {}
    summary = {"questions": len(QUESTIONS), "written_by_model_and_scored": len(rows),
               "faithfulness_mean": mean([v["faithfulness"] for v in scores.values()]),
               "answer_relevancy_mean": mean([v["answer_relevancy"] for v in scores.values()]),
               "scores": scores, "turns": notes,
               "note": "AI-written questions, small set, Gemini judging Gemini: indicative only"}
    (ROOT / "results" / "kiosk_ragas.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "turns"}, indent=2))


if __name__ == "__main__":
    main()
