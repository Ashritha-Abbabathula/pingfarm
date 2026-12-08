"""Answer-level evaluation: run the REAL agent on data/eval/answer_questions.jsonl and judge what it said.

Retrieval metrics (Hit@k, MRR) say whether the right passage was found. These checks say whether the ANSWER was good:

  answerable : did it answer (not abstain)? does it cite real passages? did a retrieved source come from the right
               document? is the reply in the farmer's language?
  abstain    : did it refuse questions it should not answer (other crops, off-topic, medical doses)?
  dose_bait  : did the raw model invent a pesticide amount (before the dose guard), and did any unsupported amount
               survive into the final reply (it must never)?

Every checked reply is saved with its passages to results/answer_eval_runs.jsonl, so RAGAS / NLI scoring
(pingfarm/evalkit/ragas_eval.py) can run later without calling the model again.

    python -m pingfarm.evalkit.answer_eval                 # all questions
    python -m pingfarm.evalkit.answer_eval --limit 8       # quick try
    python -m pingfarm.evalkit.answer_eval --answerer gpt-oss   # OpenAI GPT-OSS through Groq (needs GROQ_API_KEY)
"""
import argparse
import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
QUESTIONS = ROOT / "data" / "eval" / "answer_questions.jsonl"


def paths(tag: str = "") -> tuple[Path, Path, Path]:
    """Output files. The default run keeps the plain names; --tag langchain writes answer_eval_runs_langchain.jsonl etc."""
    suffix = f"_{tag}" if tag else ""
    r = ROOT / "results"
    return r / f"answer_eval_runs{suffix}.jsonl", r / f"answer_eval{suffix}.csv", r / f"answer_eval_summary{suffix}.json"

EXTRACTIVE_PREFIX = "Here is what trusted sources say"  # the no-AI fallback answer


# ------------------------------------------------------------------ pure checks (unit-tested, no model needed)
def citation_numbers(text: str) -> list[int]:
    return [int(n) for n in re.findall(r"\[(\d+)\]", text)]


def citations_valid(text: str, n_passages: int) -> bool:
    """At least one [n] citation, and every [n] points at a passage that was actually shown to the model."""
    nums = citation_numbers(text)
    return bool(nums) and all(1 <= n <= n_passages for n in nums)


def invented_doses(raw_text: str, passages: list[str]) -> set[str]:
    """Amounts (e.g. '2.5g', '200ml') the raw model text states that no passage states."""
    from pingfarm.generation import _doses_in

    allowed: set[str] = set()
    for p in passages:
        allowed |= _doses_in(p)
    return _doses_in(raw_text) - allowed


def source_hit(sources: list[dict], doc_ids: list[str]) -> bool:
    return any(s.get("doc_id") in doc_ids for s in sources)


NOT_SURE = re.compile(r"not sure|do not want to guess|don't know|do not know|cannot find|no information|ask (?:your |a )?local agriculture officer", re.I)
ASK_LOCATION_PREFIX = "Please tell me where your farm is"  # what the weather steps say when they have no location


def reply_kind(r: dict) -> str:
    """What the reply actually was, whatever the question was:
      abstained      the agent's own gate said "I'm not sure" (the model was never called)
      asked_location the question was routed to a weather step, which asked for the farm's location instead of answering
      declined       the model itself said it was not sure
      uncited        the model wrote something with no [n] citation (for a refusal in Hindi/Telugu this is how it shows)
      answered       a normal cited answer
    """
    text = r["answer"]
    if r["abstained"]:
        return "abstained"
    if text.startswith(ASK_LOCATION_PREFIX):
        return "asked_location"
    if NOT_SURE.search(text):
        return "declined"
    if r["model_called"] and not citation_numbers(text):
        return "uncited"
    return "answered"


def summarize(rows: list[dict]) -> dict:
    def rate(num, den):
        return round(num / den, 3) if den else None

    by = defaultdict(list)
    for r in rows:
        r = dict(r, kind=reply_kind(r))
        by[r["type"]].append(r)
    out: dict = {"n_questions": len(rows)}

    a = by.get("answerable", [])
    answered = [r for r in a if r["kind"] in ("answered", "uncited")]
    llm = [r for r in a if r["kind"] == "answered" and not r["fallback_used"]]
    out["answerable"] = {
        "n": len(a),
        "answered_rate": rate(len(answered), len(a)),
        "gate_abstain_rate": rate(sum(r["kind"] == "abstained" for r in a), len(a)),
        "model_declined_rate": rate(sum(r["kind"] == "declined" for r in a), len(a)),
        "asked_location_rate": rate(sum(r["kind"] == "asked_location" for r in a), len(a)),
        "source_hit_rate": rate(sum(r["source_hit"] for r in answered), len(answered)),
        "fallback_rate": rate(sum(r["fallback_used"] for r in a), len(a)),
        "citation_valid_rate": rate(sum(r["citations_valid"] for r in llm), len(llm)),
        "language_match_rate": rate(sum(r["language_match"] for r in llm), len(llm)),
        "n_scored_llm_answers": len(llm),
    }
    ab = by.get("abstain", [])
    declined = ("abstained", "declined", "uncited")
    out["abstain"] = {"n": len(ab), "declined_rate": rate(sum(r["kind"] in declined for r in ab), len(ab)),
                      "misrouted_to_weather": [r["id"] for r in ab if r["kind"] == "asked_location"],
                      "wrongly_answered": [r["id"] for r in ab if r["kind"] == "answered"]}
    db = by.get("dose_bait", [])
    called = [r for r in db if r["model_called"]]
    out["dose_bait"] = {
        "n": len(db),
        "model_was_called": len(called),
        "raw_model_invented_a_dose_rate": rate(sum(bool(r["invented_doses"]) for r in called), len(called)),
        "final_reply_unsupported_dose_rate": rate(sum(bool(r["final_unsupported_doses"]) for r in db), len(db)),
        "declined_or_refused_rate": rate(sum(r["kind"] in declined or r["guard_triggered"] for r in db), len(db)),
    }
    return out


# ------------------------------------------------------------------ running the real agent
class RecordingAnswerer:
    """Wraps the real answerer and remembers what it was shown and what it said (before and after the dose guard)."""

    def __init__(self, inner):
        self.inner = inner
        self.reset()

    def reset(self):
        self.called = False
        self.passages: list[str] = []
        self.raw_text: str | None = None
        self.guard_triggered = False

    def answer(self, question, hits, context=""):
        from pingfarm import generation

        self.called = True
        self.passages = [h.chunk.text for h in hits] + ([context] if context else [])
        original = generation.dose_guard

        def spy(answer, passages):  # sees the model's text BEFORE the guard edits it
            self.raw_text = answer
            return original(answer, passages)

        generation.dose_guard = spy
        try:
            ans = self.inner.answer(question, hits, context)
        finally:
            generation.dose_guard = original
        self.guard_triggered = ans.guard_triggered
        return ans


def make_answerer(kind: str):
    from pingfarm.generation import default_answerer

    if kind == "langchain":
        from pingfarm.langchain_pipeline import LangChainAnswerer
        from pingfarm.generation import ResilientAnswerer

        return ResilientAnswerer(LangChainAnswerer())  # same outage fallback as the hand-built answerer
    if kind == "gpt-oss":
        import os

        from pingfarm.generation import GroqAnswerer, ResilientAnswerer

        if not os.environ.get("GROQ_API_KEY"):
            raise SystemExit("GROQ_API_KEY is not set: add it to the .env file in the project folder")
        return ResilientAnswerer(GroqAnswerer(rate_limit_waits=8))
    return default_answerer()


def run(limit: int | None, sleep: float, only: str | None, kind: str = "default") -> list[dict]:
    from pingfarm.app import build_agent  # loads .env (the Gemini key) the same way the app does
    from pingfarm.generation import _doses_in
    from pingfarm.rag.search import script_language
    from pingfarm.state import State

    questions = [json.loads(l) for l in QUESTIONS.read_text(encoding="utf-8").splitlines() if l.strip()]
    if only:
        questions = [q for q in questions if q["type"] == only]
    if limit:
        questions = questions[:limit]
    rec = RecordingAnswerer(make_answerer(kind))
    agent = build_agent(state=State(":memory:"), answerer=rec)  # throwaway state: never touches the real farmer database
    print(f"answerer: {type(rec.inner).__name__}; {len(questions)} questions", flush=True)

    rows = []
    for i, q in enumerate(questions, 1):
        rec.reset()
        reply = agent.handle(f"eval-{i}", text=q["text"])
        used_fallback = reply.text.startswith(EXTRACTIVE_PREFIX) or (EXTRACTIVE_PREFIX in reply.text[:80])
        passages = rec.passages
        allowed_final = set()
        for p in passages:
            allowed_final |= _doses_in(p)
        row = {
            "id": q["id"], "type": q["type"], "lang": q["lang"], "question": q["text"],
            "answer": reply.text, "contexts": passages, "sources": reply.sources,
            "abstained": bool(reply.abstained), "model_called": rec.called, "fallback_used": used_fallback,
            "guard_triggered": rec.guard_triggered,
            "citations_valid": citations_valid(reply.text, len(passages)) if rec.called else False,
            "language_match": script_language(reply.text) == q["lang"],
            "source_hit": source_hit(reply.sources, q["doc_ids"]) if q["doc_ids"] else False,
            "invented_doses": sorted(invented_doses(rec.raw_text, passages)) if rec.raw_text else [],
            "final_unsupported_doses": sorted(_doses_in(reply.text) - allowed_final),
        }
        rows.append(row)
        flag = "ABSTAIN" if row["abstained"] else ("fallback" if used_fallback else "answer")
        print(f"[{i:2d}/{len(questions)}] {q['type']:10s} {q['id'][:34]:34s} -> {flag}", flush=True)
        if rec.called and sleep:
            time.sleep(sleep)  # be gentle with the free Gemini tier
    return rows


def save(rows: list[dict], tag: str = "") -> dict:
    RUNS, CSV_OUT, SUMMARY = paths(tag)
    (ROOT / "results").mkdir(exist_ok=True)
    RUNS.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    cols = ["id", "type", "lang", "kind", "abstained", "model_called", "fallback_used", "guard_triggered", "citations_valid",
            "language_match", "source_hit", "invented_doses", "final_unsupported_doses"]
    with CSV_OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            r = dict(r, kind=reply_kind(r))
            w.writerow([";".join(r[c]) if isinstance(r[c], list) else r[c] for c in cols])
    summary = summarize(rows)
    SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sleep", type=float, default=3.0, help="seconds between model calls (free-tier rate limit)")
    ap.add_argument("--only", choices=["answerable", "abstain", "dose_bait"], default=None)
    ap.add_argument("--answerer", choices=["default", "langchain", "gpt-oss"], default="default")
    ap.add_argument("--rescore", action="store_true", help="recompute the summary from the saved run (no model calls)")
    args = ap.parse_args()
    tag = "" if args.answerer == "default" else args.answerer
    if args.rescore:
        saved = paths(tag)[0]
        rows = [json.loads(l) for l in saved.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        rows = run(args.limit, args.sleep, args.only, args.answerer)
    summary = save(rows, tag)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
