"""Does the bot understand Telugu and Tamil, in their own script and typed in English letters?

    python scripts/eval_understanding.py            # Gemini and the offline rules, side by side
    python scripts/eval_understanding.py --rules    # offline rules only (no key needed)

Writes results/understanding.json. The messages are AI-written (see the note in the data file): a breakage check.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

from pingfarm.kiosk.brain import Brain, read_by_rules  # noqa: E402


def score(rows: list[dict]) -> dict:
    def share(key):
        marked = [r[key] for r in rows if r.get(key) is not None]
        return f"{sum(marked)}/{len(marked)}"

    return {"language": share("language_ok"), "english_letters": share("romanised_ok"), "intent": share("intent_ok"),
            "follow_up_resolved": share("context_ok")}


def main():
    items = json.loads((ROOT / "data" / "eval" / "understanding_messages.json").read_text(encoding="utf-8"))["messages"]
    brain = None if "--rules" in sys.argv else Brain()
    report = {"messages": len(items)}
    for name in ["rules"] + (["gemini"] if brain else []):
        rows = []
        for item in items:
            history = [tuple(h) for h in item.get("history", [])]
            if name == "rules":
                u, reader = read_by_rules(item["text"]), "rules"
            else:
                u, reader = brain.understand(item["text"], history, ("en", False))
                time.sleep(5)  # stay inside the free limit
                if reader != "gemini":
                    print("  (Gemini unavailable for one message: not counted)", flush=True)
                    continue
            rows.append({"text": item["text"], "got": [u.language, u.romanised, u.intent], "english": u.english,
                         "language_ok": u.language == item["language"], "romanised_ok": u.romanised == item["romanised"],
                         "intent_ok": u.intent == item["intent"],
                         "context_ok": item["must_mention"] in u.english.lower() if "must_mention" in item else None})
            r = rows[-1]
            if name == "gemini":
                print(f"{'ok ' if r['intent_ok'] and r['language_ok'] else 'NO '}{r['got']}  {u.english}", flush=True)
        report[name] = {**score(rows), "counted": len(rows),
                        "wrong": [r for r in rows if not (r["intent_ok"] and r["language_ok"] and r["context_ok"] is not False)]}
        print(name, score(rows), f"({len(rows)} counted)")
    (ROOT / "results" / "understanding.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
