"""Gemini's three jobs in the village-centre bot: read a message, write the reply in the farmer's language, look at a leaf.

The model is never trusted on its own:
  * every number it says the farmer gave must really be in the farmer's message (`keep_typed_numbers`);
  * a translation must keep exactly the same numbers and product names, or the English text is sent instead
    (`same_facts`);
  * if Gemini is down or over its free limit, simple rules still read buttons, kit readings and plain questions.
"""
import base64
import os
import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field

from ..dose_pairs import mentions

Language = Literal["en", "hi", "te", "ta"]
LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "te": "Telugu", "ta": "Tamil"}
Intent = Literal["greeting", "soil_check", "watering", "crop_question", "sell", "finish", "change_farmer", "off_topic"]
NUMBER_SLOTS = ("ph", "moisture_pct", "humidity_pct", "temperature_c", "nitrogen", "phosphorus", "potassium",
                "quantity", "cost_per_km", "price", "market_km", "days_since_planting")


class Understanding(BaseModel):
    """What one message means."""

    language: Language = Field(description="Language the farmer used, even when it is typed in English letters.")
    romanised: bool = Field(description="True if Hindi, Telugu or Tamil is typed in English letters.")
    intent: Intent = Field(description="soil_check: gives soil kit readings or asks which crop to plant. watering: how much or when to "
                                       "water. crop_question: disease, pests, growth, fertiliser, spraying. sell: selling, price, "
                                       "transport. off_topic: nothing to do with farming.")
    english: str = Field(description="The message as one clear English sentence. Replace words like 'it' or 'that' with what they refer to "
                                     "in the earlier chat.")
    crop: Literal["tomato", "potato"] | None = None
    soil_type: Literal["red", "black", "sandy", "loamy", "clay", "laterite", "alluvial"] | None = None
    ph: float | None = None
    moisture_pct: float | None = Field(None, description="Soil moisture in percent.")
    humidity_pct: float | None = Field(None, description="Air humidity in percent.")
    temperature_c: float | None = None
    nitrogen: float | None = None
    phosphorus: float | None = None
    potassium: float | None = None
    quantity: float | None = Field(None, description="How much produce they want to sell.")
    quantity_unit: Literal["kg", "quintal", "tonne"] | None = None
    cost_per_km: float | None = Field(None, description="Rupees per kilometre for transport.")
    price: float | None = Field(None, description="A selling price the farmer reports.")
    price_unit: Literal["kg", "quintal"] | None = None
    market_name: str | None = Field(None, description="A market or town where they could sell, in English letters.")
    market_km: float | None = Field(None, description="Distance to that market in km.")
    village: str | None = Field(None, description="Where the farmer's own field is, in English letters.")
    days_since_planting: float | None = None


UNDERSTAND_PROMPT = """You read messages from small farmers in India who grow (or want to grow) tomato or potato.
They write in English, Hindi, Telugu or Tamil, often in English letters (for example "naa tomato aakulu pasupu avutunnayi",
"en thakkali chediku evvalavu thanni"). Fill in the form for the LAST message only. Take numbers only from that last
message; leave a field empty if the farmer did not say it. Never guess a value."""

TRANSLATE_PROMPT = """Translate this farming reply into {target}, in short plain words a farmer uses.
Rules:
- Translate line by line. Do not add any greeting, name, form of address or sentence that is not in the original.
- Keep every number as digits, exactly as written.
- Keep every unit, chemical or product name, market name and variety name in English letters.
- Keep every emoji and tick or cross mark exactly where it is, and keep the line breaks.
Reply with the translation only."""

LEAF_LABELS = ["tomato__bacterial_spot", "tomato__early_blight", "tomato__late_blight", "tomato__leaf_mold",
               "tomato__septoria_leaf_spot", "tomato__yellow_leaf_curl", "tomato__mosaic_virus", "tomato__healthy",
               "potato__early_blight", "potato__late_blight", "unsure", "not_a_tomato_or_potato_leaf"]


class LeafView(BaseModel):
    label: str = Field(description="One of: " + ", ".join(LEAF_LABELS))
    seen: str = Field(description="One short English sentence: what is visible on the leaf.")


# ------------------------------------------------------------------ checks that do not trust the model
MARKS = "✅❌❔⚠⛔"


def right_script(text: str, language: str, romanised: bool) -> bool:
    """English letters only when asked for English letters; the language's own script otherwise."""
    own = len(re.findall(f"[{SCRIPTS[language]}]", text))
    if romanised:
        return own == 0
    return own > 0 and all(not re.search(f"[{block}]", text) for code, block in SCRIPTS.items() if code != language)


def digits(text: str) -> str:
    """Write Telugu, Tamil and Devanagari digits as 0-9, and drop commas inside numbers."""
    text = "".join(str(unicodedata.digit(c)) if c.isdigit() and not c.isascii() else c for c in text)
    return re.sub(r"(?<=\d),(?=\d)", "", text)


def numbers_in(text: str) -> set[float]:
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", digits(text))}


def keep_typed_numbers(u: Understanding, message: str) -> list[str]:
    """Empty every number field whose value is not in the message. Returns the names of the fields thrown out."""
    typed = numbers_in(message)
    dropped = []
    for name in NUMBER_SLOTS:
        value = getattr(u, name)
        if value is None:
            continue
        allowed = float(value) in typed
        if name == "days_since_planting":  # "3 weeks ago" is 21 days, "2 months" about 60
            allowed = allowed or any(value in (n * 7, n * 30) for n in typed)
        if not allowed:
            setattr(u, name, None)
            dropped.append(name)
    return dropped


def same_facts(english: str, translated: str) -> bool:
    """Same numbers and same chemical names on both sides: nothing lost, nothing invented."""
    def facts(text):
        text = re.sub(r"(?m)^\s*\d{1,2}[.)]\s", "", text)  # "1." at the start of a line is not a fact
        marks = [c for c in text if c in MARKS]            # a tick turned into a cross reverses the advice
        return numbers_in(text), {name for _, _, name in mentions(text)}, marks

    return facts(english) == facts(translated)


# ------------------------------------------------------------------ rules, for when Gemini is unavailable
SCRIPTS = {"hi": "ऀ-ॿ", "te": "ఀ-౿", "ta": "஀-௿"}
ROMAN_HINTS = {
    "te": {"naa", "neellu", "neeru", "enta", "yela", "ela", "cheyali", "pettali", "mokka", "aaku", "aakulu", "panta", "ammali", "avutunnayi"},
    "ta": {"enna", "eppadi", "thanni", "thanneer", "chedi", "chediku", "ilai", "evvalavu", "vilai", "vikka", "naan", "thakkali"},
    "hi": {"mera", "meri", "kitna", "paani", "kaise", "kya", "patte", "fasal", "bechna", "mitti", "tamatar", "aloo"},
}
KEYWORDS = {
    "sell": ["sell", "price", "market", "mandi", "amm", "dhara", "vilai", "vikk", "bech", "ధర", "అమ్మ", "விலை", "விற்", "बेच", "भाव", "दाम"],
    "watering": ["water", "irrigat", "neellu", "neeru", "thanni", "paani", "pani", "నీళ్ళు", "నీరు", "తడి", "தண்ணீர்", "பாசன", "पानी", "सिंचाई"],
    "soil_check": ["soil", "which crop", "ph ", "ph:", "moisture", "nela", "matti", "mitti", "నేల", "మట్టి", "மண்", "मिट्टी"],
    "greeting": ["hello", "hi ", "namaste", "namaskar", "vanakkam", "నమస్", "வணக்கம்", "नमस्ते"],
}
READING_PATTERNS = {
    "ph": r"\bp\.?h\b\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)",
    "moisture_pct": r"\b(?:soil\s*)?moisture\b\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)",
    "humidity_pct": r"\bhumidity\b\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)",
    "temperature_c": r"\btemp(?:erature)?\b\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)",
    "nitrogen": r"\b(?:n|nitrogen)\b\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)",
    "phosphorus": r"\b(?:p|phosphorus)\b\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)",
    "potassium": r"\b(?:k|potassium)\b\s*(?:is|=|:)?\s*(\d+(?:\.\d+)?)",
}


# The order the bot's own example gives: "ph 6.8 moisture 30 humidity 60 temp 28", then N P K.
BARE_ORDER = ("ph", "moisture_pct", "humidity_pct", "temperature_c", "nitrogen", "phosphorus", "potassium")
BARE_LIMITS = {"ph": (3, 10), "moisture_pct": (0, 100), "humidity_pct": (0, 100), "temperature_c": (-5, 60)}
SOIL_WORDS = {"red", "black", "sandy", "loamy", "loam", "clay", "soil"}


def bare_readings(text: str) -> dict[str, float]:
    """"6.8, 30, 60, 28 loamy" read in the order of the example. Only when the message is nothing but 3 to 7 numbers
    (and maybe a soil word) and every value is possible for its place; otherwise nothing, and the bot asks."""
    rest = digits(re.sub(r"[,;/]", " ", text)).lower().split()  # split on commas first: digits() joins "1,500"
    numbers = [w for w in rest if re.fullmatch(r"\d+(?:\.\d+)?", w)]
    if not 3 <= len(numbers) <= len(BARE_ORDER) or any(w not in SOIL_WORDS for w in rest if w not in numbers):
        return {}
    found = dict(zip(BARE_ORDER, map(float, numbers)))
    if any(not lo <= found[k] <= hi for k, (lo, hi) in BARE_LIMITS.items() if k in found):
        return {}
    return found


def guess_language(text: str, previous: tuple[str, bool]) -> tuple[str, bool]:
    for code, block in SCRIPTS.items():
        if re.search(f"[{block}]", text):
            return code, False
    words = set(re.findall(r"[a-z]+", text.lower()))
    for code, hints in ROMAN_HINTS.items():
        if words & hints:
            return code, True
    if len(words) < 3:  # "ok", "ph 6.5": too little to change the farmer's language
        return previous
    return "en", False


def read_by_rules(text: str, previous: tuple[str, bool] = ("en", False)) -> Understanding:
    language, romanised = guess_language(text, previous)
    low = " " + digits(text).lower() + " "
    readings = {k: float(m.group(1)) for k, p in READING_PATTERNS.items() if (m := re.search(p, low))}
    readings = readings or bare_readings(text)
    intent = "soil_check" if len(readings) >= 2 or "ph" in readings else next(
        (name for name, words in KEYWORDS.items() if any(w in low for w in words)), "crop_question")
    crop = "tomato" if re.search(r"tomato|thakkali|tamatar|టమా|టమో|தக்காளி|टमाटर", low) else \
           "potato" if re.search(r"potato|aloo|bangala|urulai|బంగాళ|ఆలు|உருளை|आलू", low) else None
    return Understanding(language=language, romanised=romanised, intent=intent, english=text, crop=crop, **readings)


# ------------------------------------------------------------------ Gemini through LangChain
class Brain:
    """Each method returns None (or falls back to rules) rather than raising: a farmer must always get a reply."""

    def __init__(self, llms: list | None = None):
        self._llms = llms  # injected in tests
        self.problem = ""   # why the last translation was refused

    def llms(self) -> list:
        if self._llms is None:
            self._llms = []
            if os.environ.get("GEMINI_API_KEY"):
                from ..langchain_pipeline import make_llm

                for name in os.environ.get("PINGFARM_GEMINI_MODEL", "gemini-3.8-flash").split(","):
                    if name.strip():
                        self._llms.append(make_llm(name.strip()))
        return self._llms

    def _ask(self, run):
        for llm in self.llms():
            try:
                return run(llm)
            except Exception:  # busy, over the free limit, bad output: try the next model
                continue
        return None

    def understand(self, text: str, history: list[tuple[str, str]], previous: tuple[str, bool]) -> tuple[Understanding, str]:
        """(what it means, who read it: "gemini" or "rules")."""
        chat = "\n".join(f"{role}: {said[:300]}" for role, said in history[-6:]) or "(none)"
        messages = [("system", UNDERSTAND_PROMPT), ("human", f"Earlier chat:\n{chat}\n\nLAST message: {text}")]
        u = self._ask(lambda llm: llm.with_structured_output(Understanding).invoke(messages))
        if u is None:
            return read_by_rules(text, previous), "rules"
        keep_typed_numbers(u, text)
        for name, value in read_by_rules(text, previous):  # a clear "ph 6.5" is never lost
            if name in NUMBER_SLOTS and value is not None and getattr(u, name) is None:
                setattr(u, name, value)
        return u, "gemini"

    def translate(self, english: str, language: str, romanised: bool) -> str | None:
        """The reply in the farmer's language, or None if it could not be done faithfully."""
        if language == "en":
            return english
        target = LANGUAGE_NAMES[language] + (" written in English letters (the way people type it on a phone)" if romanised
                                             else " in its own script")
        messages = [("system", TRANSLATE_PROMPT.format(target=target)), ("human", english)]
        self.problem = "no model answered"
        for _ in range(2):
            out = self._ask(lambda llm: llm.invoke(messages))
            if out is None:
                return None
            text = _plain(out.content).strip()
            if not text or not right_script(text, language, romanised):
                self.problem = "wrong script"
            elif len(text) < 0.5 * len(english):
                self.problem = "most of the reply was left out"
            elif not same_facts(english, text):
                self.problem = "a number, product or mark changed"
            else:
                return text
        return None

    def look_at_leaf(self, image: bytes) -> LeafView | None:
        from langchain_core.messages import HumanMessage

        message = HumanMessage(content=[
            {"type": "text", "text": "Which of these labels fits this leaf photo best? " + ", ".join(LEAF_LABELS) +
                                     ". Choose 'unsure' unless the signs are clear."},
            {"type": "image_url", "image_url": f"data:image/jpeg;base64,{base64.b64encode(image).decode()}"},
        ])
        view = self._ask(lambda llm: llm.with_structured_output(LeafView).invoke([message]))
        return view if view is not None and view.label in LEAF_LABELS else None


def _plain(content) -> str:
    """Newer Gemini models return a list of parts; join the text ones."""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
