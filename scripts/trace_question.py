"""Watch one question go through PingFarm, step by step. Made for learning and for demos.

    python scripts/trace_question.py "How do I control leaf curl virus in tomato?"
    python scripts/trace_question.py "टमाटर में पत्ती मोड़क रोग कैसे रोकें?"
    python scripts/trace_question.py "What is the capital of France?"
    python scripts/trace_question.py --no-llm "..."      # quote the sources instead of calling Gemini

It uses the same objects as the app: nothing here is a copy of the logic. It writes nothing to the farmer database.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def title(n, text):
    print(f"\n=== {n}. {text} ===")


def show(retriever, ids):
    for rank, i in enumerate(ids, 1):
        c = retriever.chunks[i]
        print(f"  {rank}. [{retriever.langs[i]}] {c.doc_id}: {' '.join(c.text.split())[:90]}...")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--no-llm", action="store_true", help="do not call a language model")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    from pingfarm.agent import detect_crop, search_crop
    from pingfarm.app import build_agent
    from pingfarm.generation import ExtractiveAnswerer
    from pingfarm.redact import mask
    from pingfarm.state import State

    print("Loading the models (about a minute)...")
    agent = build_agent(state=State(), answerer=ExtractiveAnswerer() if args.no_llm else None)  # State() = in memory
    r, emb = agent.retriever, agent.embedder
    text = mask(args.question)
    crop = detect_crop(text)
    print(f"Knowledge base: {len(r.chunks)} chunks. Question: {text}")

    title(1, "Embedding: the question becomes a list of numbers")
    vec = emb.embed_queries([text])[0]
    print(f"  {len(vec)} numbers, first five: {[round(float(x), 3) for x in vec[:5]]}")

    title(2, "Intent router: what does the farmer want?")
    scores = agent.intent_clf.scores(vec)
    for name, p in sorted(scores.items(), key=lambda kv: -kv[1]):
        print(f"  {name:13s} {p:.2f}")
    intent = agent.detect_intent(text)
    print(f"  -> route: {intent}   (crop found in the words: {crop})")
    if intent != "advice":
        print("\nThis route does not use retrieval. 'other' gets the scope message; spray, outlook and price call a tool.")
        return

    query = text if (not crop or crop in text.lower()) else f"{crop} {text}"
    only = search_crop(text, crop)
    title(3, "Dense search: nearest chunks by cosine similarity (before the crop filter)")
    show(r, r._dense(query, 5))
    print(f"  closest similarity: {r.top_similarity(text):.3f}")

    title(4, f"Crop filter ({only or 'off'}), then merge with an English-only ranking (RRF)")
    hits = r.search(query, mode="dense", k=5, rerank=False, balance_languages=True, crop=only)
    show(r, [r.chunks.index(h.chunk) for h in hits])

    title(5, "Reranker: a slower model reads question + chunk together; top 3 are kept")
    hits = r.search(query, mode="dense", k=3, rerank=True, balance_languages=True, crop=only)
    for rank, h in enumerate(hits, 1):
        print(f"  [{rank}] score {h.score:6.2f}  {h.chunk.doc_id}: {' '.join(h.chunk.text.split())[:90]}...")

    title(6, "Topic gate: can our documents answer this at all?")
    p = agent.gate.score(vec)
    ok = agent.gate.answerable(vec, text)
    print(f"  p(answerable) = {p:.2f}  (threshold English {agent.gate.threshold:.2f}, Hindi/Telugu {agent.gate.threshold_indic:.2f})")
    if not ok:
        print("  -> NOT SURE: the bot refuses here and never calls the language model.")
        return

    title(7, "Answer writer, then the dose guard and the banned-product check")
    ans = agent.answerer.answer(text, hits)
    print(f"  writer: {getattr(agent.answerer, 'label', type(agent.answerer).__name__)}")
    print(f"  dose guard removed something: {ans.guard_triggered}\n")
    from pingfarm.banned import screen

    final, removed = screen(ans.text, only)
    print(f"  banned-product check removed: {', '.join(removed) or 'nothing'}\n")
    print(final)
    print("\nSources:", "; ".join(s["title"] for s in ans.sources))


if __name__ == "__main__":
    main()
