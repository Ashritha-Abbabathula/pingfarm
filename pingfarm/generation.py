"""Writing the final answer, and making sure it is safe.

Answerers share one interface (GeminiAnswerer is the same idea as ClaudeAnswerer, with Google's API):
  ClaudeAnswerer      : a language model writes a short reply, in the farmer's language,
                        using ONLY the retrieved passages.
  ExtractiveAnswerer  : no AI at all. Quotes the most relevant passages with their source.
                        Used when there is no API key, in tests, and as a fallback.

Whichever one writes the answer, `dose_guard` then checks it. This is Decision D9:
NEVER state a pesticide dose that is not written in a retrieved source.
"""
import logging
import os
import re
import time
from dataclasses import dataclass

from . import dose_pairs
from .rag.search import Hit

log = logging.getLogger(__name__)

REFUSAL = ("I am not sure about the exact amount to use. Please check the label on the product or ask your "
           "local agriculture officer (Krishi Vigyan Kendra) before spraying.")

SYSTEM_PROMPT = """You are PingFarm, a careful assistant for small farmers in India.

Rules you must follow:
1. Answer ONLY from the numbered passages provided. If they do not answer the question, say you are not sure
   and suggest asking a local agriculture officer. Never guess.
2. NEVER state a pesticide, fungicide or fertiliser amount, dose, or concentration unless it is written in
   the passages. If a passage gives one, copy it exactly with its unit.
3. Reply in the same language as the farmer's question (English, Hindi or Telugu). Keep it short and in plain
   words a farmer would use. Use short steps.
4. After each fact, cite its passage like [1]. Do not cite passages you did not use.
5. Never recommend banned products or mixing chemicals. When unsure, recommend asking an expert."""


@dataclass
class Answer:
    text: str
    sources: list[dict]
    guard_triggered: bool = False


def sources_from(hits: list[Hit]) -> list[dict]:
    seen, out = set(), []
    for h in hits:
        if h.chunk.doc_id in seen:
            continue
        seen.add(h.chunk.doc_id)
        out.append({"title": h.chunk.title, "url": h.chunk.url, "doc_id": h.chunk.doc_id})
    return out


# --------------------------------------------------------------------- safety guard
# amount + unit, e.g. "200 ml/ac", "0.2 %", "4g/kg", "2.5 kg per hectare", "500 ppm".
# Hindi and Telugu numerals and unit words are recognised too, so a reply in the farmer's language
# cannot smuggle in an invented dose.
_INDIC_DIGITS = str.maketrans("०१२३४५६७८९౦౧౨౩౪౫౬౭౮౯", "01234567890123456789")
_UNIT_CANON = {
    "ml": "ml", "मिली": "ml", "मि.ली.": "ml", "मि.ली": "ml", "మి.లీ.": "ml", "మి.లీ": "ml", "మిల్లీ": "ml",
    "l": "l", "litre": "l", "litres": "l", "liter": "l", "liters": "l", "लीटर": "l", "లీటర్": "l", "లీటర్లు": "l",
    "kg": "kg", "किलो": "kg", "కిలో": "kg",
    "g": "g", "gm": "g", "ग्राम": "g", "గ్రాము": "g", "గ్రాములు": "g",
    "mg": "mg", "ppm": "ppm", "%": "%", "percent": "%", "प्रतिशत": "%", "శాతం": "%",
    # medicine labels (tests/test_guardrails.py checks the guard on medication-label text): micrograms, IU, tablets, drops
    "mcg": "mcg", "µg": "mcg", "μg": "mcg", "iu": "iu",
    "tablet": "tablet", "tablets": "tablet", "tab": "tablet", "tabs": "tablet", "drop": "drop", "drops": "drop",
    # short forms used by the Hindi and Telugu pages ("2 గ్రా.", "ग्रा."); the longer spelling is always tried first
    "ग्रा": "g", "किग्रा": "kg", "किलोग्राम": "kg", "मिलीग्राम": "mg", "मि.ग्रा": "mg", "మి.గ్రా": "mg", "గ్రా": "g", "లీటరు": "l", "లీ.": "l",
}
_UNITS = sorted(_UNIT_CANON, key=len, reverse=True)  # longest first so "ml" is not read as "m"
_DOSE = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(" + "|".join(re.escape(u) for u in _UNITS) + r")(?![A-Za-z])", re.IGNORECASE
)


def _doses_in(text: str) -> set[str]:
    return {amount for _, _, amount in _dose_spans(text.translate(_INDIC_DIGITS))}


_WATER = re.compile(r"^[^\s\d]{0,4}\s*(?:of\s+)?(?:water|पानी|నీటి|నీళ్ల)", re.IGNORECASE)  # "10 litres of water" is not a product's dose


def _dose_spans(text: str) -> list[tuple[int, int, str]]:
    """(start, end, amount) for every amount in text whose Indic digits are already 0-9. "1.0 kg" and "1 kg" are one amount."""
    return [(m.start(), m.end(), f"{float(m.group(1).replace(',', '.')):g}{_UNIT_CANON[m.group(2).lower()]}")
            for m in _DOSE.finditer(text)]


def dose_guard(answer: str, passages: list[str], check_products: bool = True) -> tuple[str, bool]:
    """Remove any sentence that states an amount the passages do not give FOR THAT PRODUCT.

    Two rules, both must hold:
      1. the amount is written in the passages;
      2. if it can be told which product the amount is for, the passages give that amount for that same product
         (dose_pairs.py).
    check_products=False applies rule 1 only: used when the reply is the sources' own words, quoted.
    Returns (safe_answer, triggered). If every sentence is removed, returns the refusal message.
    Hindi and Telugu numerals are translated to 0-9 first.
    Known limits: only the units above and the products listed in dose_pairs.py are recognised, and the
    "per what" part (per litre, per acre) is not compared.
    """
    allowed: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    for passage in passages:
        text = passage.translate(_INDIC_DIGITS)
        spans = _dose_spans(text)
        allowed |= {amount for _, _, amount in spans}
        pairs |= {(name, amount) for amount, names in dose_pairs.link(text, spans) for name in names}

    # read the whole reply once (so a product named in one sentence can be found from the next), then judge each sentence
    whole = answer.translate(_INDIC_DIGITS)  # same length as `answer`: one digit becomes one digit
    spans = _dose_spans(whole)
    bad: list[int] = []                      # where each unsupported amount starts
    for (start, end, _), (amount, names) in zip(spans, dose_pairs.link(whole, spans)):
        if not check_products or (amount.endswith("l") and not amount.endswith("ml") and _WATER.match(whole[end:end + 16])):
            names = set()                    # quoted text, or the water a product is mixed in: rule 1 only
        if amount not in allowed or any((name, amount) not in pairs for name in names):
            bad.append(start)

    kept, triggered, begin = [], False, 0
    cuts = [m.end() for m in dose_pairs.SENTENCE_END.finditer(answer)] + [len(answer)]
    for cut in cuts:
        sentence = answer[begin:cut]
        if sentence.strip():
            if any(begin <= position < cut for position in bad):
                triggered = True
            else:
                kept.append(sentence.strip())
        begin = cut
    if not kept:
        return REFUSAL, True
    safe = " ".join(kept)
    if triggered:
        safe += " " + REFUSAL
    return safe, triggered


# --------------------------------------------------------------------- answerers
class ExtractiveAnswerer:
    """Quote, do not paraphrase. Honest and fully traceable."""

    def __init__(self, n_passages: int = 2, max_chars: int = 600):
        self.n, self.max_chars = n_passages, max_chars

    def answer(self, question: str, hits: list[Hit], context: str = "") -> Answer:
        chosen = hits[: self.n]
        lines = []
        for i, h in enumerate(chosen, 1):
            text = " ".join(h.chunk.text.split())
            lines.append(f"[{i}] {text[: self.max_chars].rstrip()}...")
        body = "Here is what trusted sources say:\n" + "\n".join(lines)
        if context:
            body = context + "\n\n" + body
        safe, triggered = dose_guard(body, [h.chunk.text for h in chosen] + [context], check_products=False)
        return Answer(safe, sources_from(chosen), triggered)


class ClaudeAnswerer:
    def __init__(self, model: str | None = None, client=None, max_tokens: int = 500):
        import anthropic

        self.client = client or anthropic.Anthropic()
        self.model = model or os.environ.get("PINGFARM_MODEL", "claude-haiku-5-5")
        self.max_tokens = max_tokens

    def answer(self, question: str, hits: list[Hit], context: str = "") -> Answer:
        passages = "\n\n".join(f"[{i}] {' '.join(h.chunk.text.split())}" for i, h in enumerate(hits, 1))
        user = f"Passages:\n{passages}\n\n"
        if context:
            user += f"Extra facts (weather/prices):\n{context}\n\n"
        user += f"Farmer's question: {question}"
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            # the long, unchanging rules are cached so repeat questions cost less
            system=[{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        safe, triggered = dose_guard(text, [h.chunk.text for h in hits] + [context])
        return Answer(safe, sources_from(hits), triggered)


class GeminiAnswerer:
    """Same job as ClaudeAnswerer, using Google's Gemini API (has a free tier). Plain HTTP, no extra package."""

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str | None = None, client=None, max_tokens: int = 1500):  # headroom: newer models count their thinking in this limit
        import httpx

        self.client = client or httpx.Client(timeout=20)  # a farmer is waiting: give up on a slow model quickly
        # one model name, or a comma list: when the first is overloaded the next is tried
        names = model or os.environ.get("PINGFARM_GEMINI_MODEL", "gemini-3.8-flash")
        self.models = [m.strip() for m in names.split(",") if m.strip()]
        self.model = self.models[0]
        self.max_tokens = max_tokens

    def answer(self, question: str, hits: list[Hit], context: str = "") -> Answer:
        passages = "\n\n".join(f"[{i}] {' '.join(h.chunk.text.split())}" for i, h in enumerate(hits, 1))
        user = f"Passages:\n{passages}\n\n"
        if context:
            user += f"Extra facts (weather/prices):\n{context}\n\n"
        user += f"Farmer's question: {question}"
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"maxOutputTokens": self.max_tokens},
        }
        for i, name in enumerate(self.models):
            resp = self.client.post(self.URL.format(model=name), headers={"x-goog-api-key": os.environ.get("GEMINI_API_KEY", "")}, json=body)
            if resp.status_code in (404, 429, 500, 502, 503, 504) and i < len(self.models) - 1:
                log.warning("Gemini model %s unavailable (HTTP %s): trying %s", name, resp.status_code, self.models[i + 1])
                continue
            break
        resp.raise_for_status()
        parts = resp.json()["candidates"][0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        safe, triggered = dose_guard(text, [h.chunk.text for h in hits] + [context])
        return Answer(safe, sources_from(hits), triggered)


class GroqAnswerer:
    """Same job again with OpenAI's open-weight GPT-OSS model, hosted by Groq (free tier, OpenAI-style API)."""

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str | None = None, client=None, max_tokens: int = 1500, rate_limit_waits: int = 0, sleep=time.sleep):
        import httpx

        self.client = client or httpx.Client(timeout=30)
        self.model = model or os.environ.get("PINGFARM_GROQ_MODEL", "openai/gpt-oss-120b")
        self.max_tokens = max_tokens
        self.rate_limit_waits, self.sleep = rate_limit_waits, sleep  # a batch run can wait out the free-tier limit

    def answer(self, question: str, hits: list[Hit], context: str = "") -> Answer:
        passages = "\n\n".join(f"[{i}] {' '.join(h.chunk.text.split())}" for i, h in enumerate(hits, 1))
        user = f"Passages:\n{passages}\n\n"
        if context:
            user += f"Extra facts (weather/prices):\n{context}\n\n"
        user += f"Farmer's question: {question}"
        body = {"model": self.model, "max_completion_tokens": self.max_tokens, "reasoning_effort": "low", "temperature": 0,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]}
        headers = {"Authorization": f"Bearer {os.environ.get('GROQ_API_KEY', '')}"}
        for attempt in range(self.rate_limit_waits + 1):
            resp = self.client.post(self.URL, headers=headers, json=body)
            if resp.status_code != 429 or attempt == self.rate_limit_waits:
                break
            self.sleep(min(float(resp.headers.get("retry-after", 20)), 60))
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"].get("content") or ""
        if not text.strip():
            raise RuntimeError("the model returned no text")
        text = re.sub(r"【(\d+)[^】]*】", r"[\1]", text)  # GPT-OSS sometimes writes citations as 【1】
        safe, triggered = dose_guard(text, [h.chunk.text for h in hits] + [context])
        return Answer(safe, sources_from(hits), triggered)


def _worth_retrying(exc: Exception) -> bool:
    """Timeouts and overloaded/rate-limited servers are temporary; a wrong key or a bad request is not."""
    status = getattr(getattr(exc, "response", None), "status_code", None) or getattr(exc, "status_code", None)
    if status is not None:
        return status in (408, 429, 500, 502, 503, 504, 529)
    return True  # no status: a timeout or a dropped connection


class ResilientAnswerer:
    """Wraps a language-model answerer so an outage never becomes an error for the farmer.

    Temporary failures are retried once; if the model still cannot answer, the reply quotes the
    sources instead (ExtractiveAnswerer), which needs no AI at all. The dose guard runs on both paths."""

    def __init__(self, primary, fallback=None, retries: int = 1, wait: float = 1.0, sleep=time.sleep):  # worst case about 45 s, then the sources are quoted
        self.primary = primary
        self.fallback = fallback or ExtractiveAnswerer()
        self.retries, self.wait, self.sleep = retries, wait, sleep

    @property
    def label(self) -> str:
        return f"{type(self.primary).__name__} (quotes the sources if it is unavailable)"

    def answer(self, question: str, hits: list[Hit], context: str = "") -> Answer:
        for attempt in range(self.retries + 1):
            try:
                return self.primary.answer(question, hits, context)
            except Exception as exc:
                log.warning("%s failed (attempt %d): %s: %s", type(self.primary).__name__, attempt + 1, type(exc).__name__, exc)
                if attempt == self.retries or not _worth_retrying(exc):
                    break
                self.sleep(self.wait * (attempt + 1))
        return self.fallback.answer(question, hits, context)


def default_answerer():
    """Gemini if its key is set, else Claude if its key is set, otherwise the extractive fallback.
    A model answerer is wrapped so that an outage falls back to quoting the sources."""
    if os.environ.get("GEMINI_API_KEY"):
        return ResilientAnswerer(GeminiAnswerer())
    if os.environ.get("ANTHROPIC_API_KEY"):
        return ResilientAnswerer(ClaudeAnswerer())
    return ExtractiveAnswerer()


def choose_answerer():
    """default_answerer(), unless PINGFARM_ANSWERER=langchain asks for the LangChain version (needs the Gemini key).
    It is wrapped the same way, so an outage still falls back to quoting the sources."""
    if os.environ.get("PINGFARM_ANSWERER", "").strip().lower() == "langchain" and os.environ.get("GEMINI_API_KEY"):
        from .langchain_pipeline import LangChainAnswerer

        return ResilientAnswerer(LangChainAnswerer())
    return default_answerer()
