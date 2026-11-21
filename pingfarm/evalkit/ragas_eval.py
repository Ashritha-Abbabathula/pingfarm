"""Score the saved answers (results/answer_eval_runs.jsonl) for faithfulness and relevancy.

Two independent scorers, so neither is taken on trust:
  * RAGAS (LLM judge = Gemini through LangChain): Faithfulness (is every claim in the answer supported by the retrieved
    passages?) and ResponseRelevancy (does the answer address the question?).
  * An NLI check with a Hugging Face model (transformers): for each sentence of the answer, does any retrieved passage
    entail it? English answers only (the NLI model is English).

Honest limits: the judge is a small LLM scoring its sibling's output, the question set is small, and only answers written
by the language model (not the quote-the-source fallback) are scored. Treat the numbers as indicative.

    python -m pingfarm.evalkit.ragas_eval                # both scorers
    python -m pingfarm.evalkit.ragas_eval --skip-ragas   # NLI only (no Gemini calls)
    python -m pingfarm.evalkit.ragas_eval --limit 5      # quick try
"""
import argparse
import csv
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NLI_MODEL = "cross-encoder/nli-deberta-v3-xsmall"


def scorable(rows: list[dict]) -> list[dict]:
    """Cited answers the language model actually wrote (not refusals, not the quote-the-source fallback)."""
    from pingfarm.evalkit.answer_eval import reply_kind

    return [r for r in rows if r["type"] == "answerable" and reply_kind(r) == "answered" and not r["fallback_used"]]


def answer_sentences(text: str) -> list[str]:
    """Split an answer into claim-sized sentences: drop [n] markers, list numbering ("1."), markdown stars and short fragments."""
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"(?:(?<=\s)|^)\d+[.)]\s+", " ", text)   # "methods: 1. Apply ..." -> "methods: Apply ..."
    text = text.replace("*", "")
    parts = re.split(r"(?<=[.!?।])\s+|\n+", text)
    cleaned = [re.sub(r"^[\-\s]+", "", p).strip() for p in parts]
    return [p for p in cleaned if len(p.split()) >= 4]


def mean(xs):
    xs = [x for x in xs if x is not None and x == x]  # drop None and NaN
    return round(sum(xs) / len(xs), 3) if xs else None


# ------------------------------------------------------------------ Hugging Face NLI
def nli_groundedness(rows: list[dict]) -> dict[str, dict[str, float] | None]:
    """For each answer: the share of its sentences that some passage entails (probability >= 0.5), and the mean of the best
    entailment probability per sentence (a softer number: it does not collapse everything to yes/no)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).eval()
    ent = next(i for i, l in model.config.id2label.items() if l.lower().startswith("entail"))
    scores: dict[str, dict[str, float] | None] = {}
    for r in rows:
        sents = answer_sentences(r["answer"])
        if not sents or not r["contexts"]:
            scores[r["id"]] = None
            continue
        bests = []
        for s in sents:
            best = 0.0
            for passage in r["contexts"]:
                enc = tok(passage, s, truncation="only_first", max_length=512, return_tensors="pt")
                with torch.no_grad():
                    p = torch.softmax(model(**enc).logits, dim=-1)[0, ent].item()
                best = max(best, p)
            bests.append(best)
        scores[r["id"]] = {"supported": round(sum(b >= 0.5 for b in bests) / len(bests), 3),
                           "mean_best_entailment": round(sum(bests) / len(bests), 3)}
    return scores


# ------------------------------------------------------------------ RAGAS with a Gemini judge
def ragas_scores(rows: list[dict]) -> dict[str, dict[str, float | None]]:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_huggingface import HuggingFaceEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy
    from ragas.run_config import RunConfig

    from pingfarm.rag.embed import DEFAULT_MODEL

    model_name = os.environ.get("PINGFARM_GEMINI_MODEL", "gemini-3.8-flash").split(",")[0].strip()
    llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(model=model_name, google_api_key=os.environ["GEMINI_API_KEY"], temperature=0))
    emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=DEFAULT_MODEL))  # the same multilingual model PingFarm retrieves with
    samples = [SingleTurnSample(user_input=r["question"], response=re.sub(r"\[\d+\]", "", r["answer"]),
                                retrieved_contexts=r["contexts"]) for r in rows]
    result = evaluate(EvaluationDataset(samples=samples), metrics=[Faithfulness(), ResponseRelevancy(strictness=1)], llm=llm, embeddings=emb,
                      run_config=RunConfig(max_workers=2, timeout=180, max_retries=4), raise_exceptions=False, show_progress=False)
    df = result.to_pandas()
    fcol = next(c for c in df.columns if c.startswith("faithfulness"))
    rcol = next(c for c in df.columns if "relevancy" in c or "relevance" in c)
    return {r["id"]: {"faithfulness": None if df[fcol].iloc[i] != df[fcol].iloc[i] else float(df[fcol].iloc[i]),
                      "answer_relevancy": None if df[rcol].iloc[i] != df[rcol].iloc[i] else float(df[rcol].iloc[i])}
            for i, r in enumerate(rows)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-ragas", action="store_true")
    ap.add_argument("--skip-nli", action="store_true")
    ap.add_argument("--tag", default="", help="score the run saved with answer_eval --answerer <tag> (e.g. langchain)")
    args = ap.parse_args()
    from pingfarm.evalkit.answer_eval import paths
    RUNS = paths(args.tag)[0]
    suffix = f"_{args.tag}" if args.tag else ""
    OUT_CSV = ROOT / "results" / f"ragas_scores{suffix}.csv"
    OUT_JSON = ROOT / "results" / f"ragas_summary{suffix}.json"

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")  # the Gemini key; never printed

    rows = [json.loads(l) for l in RUNS.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = scorable(rows)
    if args.limit:
        rows = rows[: args.limit]
    print(f"scoring {len(rows)} language-model answers", flush=True)

    rg = {} if args.skip_ragas else ragas_scores(rows)
    english = [r for r in rows if r["lang"] == "en"]
    nli = {} if args.skip_nli else nli_groundedness(english)

    with OUT_CSV.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "lang", "ragas_faithfulness", "ragas_answer_relevancy", "nli_sentences_supported_en", "nli_mean_best_entailment_en"])
        for r in rows:
            n = nli.get(r["id"]) or {}
            w.writerow([r["id"], r["lang"], rg.get(r["id"], {}).get("faithfulness"), rg.get(r["id"], {}).get("answer_relevancy"),
                        n.get("supported"), n.get("mean_best_entailment")])

    def by_lang(metric):
        return {lang: mean([rg[r["id"]][metric] for r in rows if r["lang"] == lang and r["id"] in rg]) for lang in ("en", "hi", "te")}

    summary = {
        "n_scored": len(rows), "judge": "Gemini via LangChain" if rg else None, "nli_model": None if args.skip_nli else NLI_MODEL,
        "ragas_faithfulness_mean": mean([v["faithfulness"] for v in rg.values()]),
        "ragas_answer_relevancy_mean": mean([v["answer_relevancy"] for v in rg.values()]),
        "ragas_faithfulness_by_language": by_lang("faithfulness") if rg else None,
        "nli_sentences_supported_en_mean": mean([v["supported"] for v in nli.values() if v]),
        "nli_mean_best_entailment_en": mean([v["mean_best_entailment"] for v in nli.values() if v]), "nli_n_english": len(nli),
        "note": "small set, small judge scoring a sibling model; indicative only. The NLI model is small and strict on paraphrased "
                "scientific text, so read it as a lower bound next to the RAGAS number, not as a competing truth.",
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
