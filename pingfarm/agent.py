"""The agent: decide what the farmer wants, call the right tools, answer, stay safe.

A deliberately small loop (no agent framework) so every step can be read and explained:

    1. location message?      -> remember it
    2. photo?                 -> classifier says which disease; low confidence -> ask for a better photo
    3. text?                  -> work out the intent (advice / spray timing / price)
    4. gather facts           -> retrieval (RAG), weather, prices
    5. "do I know this?"      -> if the closest passage is too far away, say "not sure" (abstain)
    6. write the answer       -> language model or extractive, then the dose safety guard
    7. reply with sources

Intent detection uses the SAME multilingual embedder as retrieval: a small trained classifier (logistic
regression on the question embedding) picks the intent; the older nearest-example detector is the fallback
when no trained file exists. No extra language model.
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import banned
from .intents import IntentClassifier, IntentDetector
from .rag.embed import Embedder
from .rag.search import Retriever
from .redact import mask
from .scope import keeps_route
from . import profile as profile_tool
from .state import State
from .tools import markets as markets_tool
from .tools import prices as price_tool
from .tools import risk as risk_tool
from .tools import suitability as suit_tool
from .tools import weather as weather_tool
from .topic_gate import TopicGate

CROP_WORDS = {
    "tomato": ["tomato", "टमाटर", "టమాటా", "టమోటా"],
    "potato": ["potato", "आलू", "బంగాళదుంప", "ఆలు"],
}

ABSTAIN_TEXT = ("I am not sure about this one, and I do not want to guess. Please ask your local agriculture "
                "officer or Krishi Vigyan Kendra. You can also send a clear photo of the leaf.")
SCOPE_TEXT = ("I can help with tomato and potato: disease advice (send a leaf photo or describe the problem), whether it is a good day "
              "to spray, market prices near you, and the weather outlook for your crop. For anything else, please ask your local "
              "agriculture officer or Krishi Vigyan Kendra.")
ASK_LOCATION = ("Please tell me where your farm is: your village or town and state, for example \"Nashik, Maharashtra\". (Or share a location pin if your app has one.) Then I can check the weather.")
PLACE_NOT_FOUND = ("I could not find that place. Please try the nearest bigger town with the state, for example "
                   "\"Nashik, Maharashtra\".")
ASK_BETTER_PHOTO = ("I could not tell clearly from this photo. Please send a close, well-lit photo of one affected "
                    "leaf (top side, and underside if possible).")

# ---- how the classifier's label maps to a question the knowledge base understands
LABEL_TO_QUERY = {
    "tomato__bacterial_spot": "Tomato bacterial leaf spot Xanthomonas management",
    "tomato__early_blight": "Tomato early blight Alternaria solani management",
    "tomato__late_blight": "Tomato late blight Phytophthora infestans management",
    "tomato__leaf_mold": "Tomato leaf mold management",
    "tomato__septoria_leaf_spot": "Tomato Septoria leaf spot management",
    "tomato__yellow_leaf_curl": "Tomato leaf curl virus whitefly management",
    "tomato__mosaic_virus": "Tomato mosaic virus management",
    "tomato__healthy": None,
    "potato__early_blight": "Potato early blight Alternaria solani management",
    "potato__late_blight": "Potato late blight Phytophthora infestans management",
}


@dataclass
class Reply:
    text: str
    sources: list[dict] = field(default_factory=list)
    abstained: bool = False
    trace: list[str] = field(default_factory=list)  # human-readable steps, for debugging and demos


@dataclass
class Turn:
    """One incoming message travelling through the agent's steps.

    The plain `Agent` and the LangGraph `GraphAgent` (pingfarm/graph_agent.py) run these SAME step methods; they differ
    only in who decides which step comes next (a for-loop here, a state graph there)."""
    user_id: str
    text: str | None = None
    image: bytes | None = None
    location: tuple[float, float] | None = None
    trace: list = field(default_factory=list)
    user: object = None
    crop: str | None = None
    intent: str | None = None
    reply: "Reply | None" = None   # set by the step that finishes the conversation turn


def search_crop(text: str, remembered: str | None) -> str | None:
    """Which crop's pages to search: the one the message names; none if it names both; else the remembered crop."""
    low = text.lower()
    named = [crop for crop, words in CROP_WORDS.items() if any(w.lower() in low for w in words)]
    if named:
        return named[0] if len(named) == 1 else None
    return remembered


def detect_crop(text: str) -> str | None:
    low = text.lower()
    for crop, words in CROP_WORDS.items():
        if any(w.lower() in low for w in words):
            return crop
    return None


class Agent:
    def __init__(self, retriever: Retriever, answerer, embedder: Embedder, state: State,
                 classifier=None, abstain_threshold: float | None = None,
                 weather_fn=weather_tool.fetch_forecast, price_fn=price_tool.fetch_prices, geocode_fn=markets_tool.geocode,
                 calibration_path: Path | None = None, rerank: bool = False, use_gate: bool = True,
                 balance_languages: bool = True):
        self.retriever, self.answerer, self.state = retriever, answerer, state
        self.classifier, self.rerank = classifier, rerank
        self.balance_languages = balance_languages  # English pages compete for Hindi/Telugu questions (D37)
        self.weather_fn, self.price_fn, self.geocode_fn = weather_fn, price_fn, geocode_fn
        self.awaiting_place: set[str] = set()  # users we just asked 'where is your farm?'
        self.question_suffix = ""               # the kiosk asks for English here, then translates
        self.embedder = embedder
        self.abstain_threshold = abstain_threshold if abstain_threshold is not None else _load_threshold(calibration_path)
        self.intents = IntentDetector(embedder)                      # nearest-centroid (fallback)
        self.intent_clf = IntentClassifier.load() if use_gate else None  # trained classifier (preferred)
        self._intent_names, self._intent_vecs = self.intents.names, self.intents.vecs  # used by the notebooks
        # the learned "can our documents answer this?" check; falls back to the similarity gate if it is missing
        self.gate = TopicGate.load() if use_gate else None

    # ---------------------------------------------------------------- helpers
    def detect_intent(self, text: str) -> str:
        if self.intent_clf is not None:
            vec = self.embedder.embed_queries([text])[0]
            scores = self.intent_clf.scores(vec)
            intent = max(scores, key=scores.get)
            if not keeps_route(text, intent, scores[intent]):  # off-topic message heading for a weather or price step
                return "other"
            # safety net: if the router says "off-topic" but the topic gate is confident the knowledge base can
            # answer it, trust the gate (an in-scope Hindi/Telugu question must not get the generic scope message)
            if intent == "other" and self.gate is not None and self.gate.answerable(vec, text):
                return "advice"
            return intent
        return self.intents.detect(text)

    def _rag(self, query: str, trace: list[str], k: int = 3, gate_text: str | None = None, crop: str | None = None):
        """Retrieve for `query`. The "do I know this?" gate looks at `gate_text` (the farmer's own words):
        we must NOT judge it on `query`, because adding a crop name ("tomato ...") drags ANY question,
        even about France, closer to our tomato documents and past the cut-off."""
        hits = self.retriever.search(query, mode="dense", k=k, rerank=self.rerank,
                                     balance_languages=self.balance_languages, crop=crop)
        sim = self.retriever.top_similarity(gate_text if gate_text is not None else query)
        trace.append(f"retrieved {len(hits)} passages; closest similarity {sim:.3f} (abstain below {self.abstain_threshold:.3f})")
        return hits, sim

    @staticmethod
    def _checked(ans, crop: str | None) -> tuple[str, list[str]]:
        """Last check on any written answer: no product that is not allowed (banned.py). Returns (text, trace notes)."""
        text, removed = banned.screen(ans.text, crop)
        notes = ["dose guard removed text"] if ans.guard_triggered else []
        if removed:
            notes.append("removed advice on: " + ", ".join(removed))
        return text, notes

    # ---------------------------------------------------------------- main entry point
    def handle(self, user_id: str, text: str | None = None, image: bytes | None = None,
               location: tuple[float, float] | None = None) -> Reply:
        turn = Turn(user_id=user_id, text=text, image=image, location=location)
        for step in (self.step_intake, self.step_photo, self.step_profile, self.step_route):
            step(turn)
            if turn.reply is not None:
                return turn.reply
        self.branch_for(turn.intent)(turn)
        return turn.reply

    def branch_for(self, intent: str | None):
        """Which final step answers this intent. Anything that is not weather or price is a knowledge-base question."""
        return {"spray_timing": self.step_spray, "outlook": self.step_outlook, "price": self.step_price}.get(intent, self.step_advice)

    # ---------------------------------------------------------------- the steps (each may finish the turn by setting turn.reply)
    def step_intake(self, t: Turn) -> None:
        t.trace = []
        self.state.touch_inbound(t.user_id)  # remember when they last wrote (WhatsApp's 24-hour messaging window)
        if t.text and profile_tool.wants_deletion(t.text):
            self.state.delete_user(t.user_id)
            t.reply = Reply("Done. I deleted your profile, location and message history.", trace=["deleted user data"])
            return
        if t.location:
            self.state.update_user(t.user_id, lat=t.location[0], lon=t.location[1], state=None, district=None)  # re-derive place later
            t.reply = Reply("Thank you, I saved your location. You can now ask if it is a good day to spray, "
                            "or ask for this week's weather outlook for your crop.", trace=["saved location"])
            return
        t.user = self.state.get_user(t.user_id)
        t.crop = detect_crop(t.text or "") or t.user.crop
        if t.crop and t.crop != t.user.crop:
            self.state.update_user(t.user_id, crop=t.crop)

    def step_photo(self, t: Turn) -> None:
        if t.image is None:
            return
        if self.classifier is None:
            t.reply = Reply("Photo diagnosis is not switched on yet. Please describe the problem in words.", trace=["no classifier"])
            return
        label, prob = self.classifier.predict(t.image)
        t.trace.append(f"classifier: {label} (confidence {prob:.2f})")
        if label is None:  # classifier abstained
            t.reply = Reply(ASK_BETTER_PHOTO, abstained=True, trace=t.trace)
            return
        query = LABEL_TO_QUERY.get(label)
        if query is None:
            t.reply = Reply("The leaf looks healthy to me. If you still see a problem, send another photo or describe it.", trace=t.trace)
            return
        hits, sim = self._rag(query, t.trace, crop=label.split("__")[0])
        ans = self.answerer.answer(query, hits, context=f"The photo looks like: {label.replace('__', ' ').replace('_', ' ')} (confidence {prob:.0%}).")
        text, notes = self._checked(ans, label.split("__")[0])
        self.state.add_history(t.user_id, "user", "[photo]")
        self.state.add_history(t.user_id, "bot", text)
        t.reply = Reply(text, ans.sources, trace=t.trace + notes)

    def step_profile(self, t: Turn) -> None:
        """Place names, soil, planting date and alert commands: things the farmer tells us about themselves."""
        user_id = t.user_id
        text = (t.text or "").strip()
        t.text = text
        if not text:
            t.reply = Reply("Please send a question or a photo of the leaf.", trace=["empty"])
            return

        # ---- a place typed as words ("I live in Nashik, Maharashtra"): same effect as sharing a location pin
        place = profile_tool.parse_place(text, awaiting=user_id in self.awaiting_place)
        if place:
            self.awaiting_place.discard(user_id)
            pos = self.geocode_fn(place[0], place[1], self.state)
            if pos is None:
                self.awaiting_place.add(user_id)
                t.reply = Reply(PLACE_NOT_FOUND, trace=[f"place not found: {place[0]}"])
                return
            self.state.update_user(user_id, lat=pos[0], lon=pos[1], state=None, district=None)
            shown = place[0] + (f", {place[1]}" if place[1] else "")
            t.reply = Reply(f"Thank you, I set your location to {shown}. If that is the wrong place, tell me again with the "
                            "state. You can now ask if it is a good day to spray, or ask for the weather outlook for your crop.",
                            trace=[f"saved place: {shown}"])
            return

        # ---- things the farmer tells us about themselves: soil, planting date, alert preference
        notes = []
        soil = profile_tool.parse_soil(text)
        if soil:
            self.state.update_user(user_id, soil=soil)
            notes.append(f"soil: {soil}")
        planted = profile_tool.parse_planting_date(text)
        if planted:
            self.state.update_user(user_id, planted_on=planted)
            notes.append(f"planted on {planted}")
        alerts_on = profile_tool.parse_alert_command(text)
        if alerts_on is not None:
            if alerts_on and (t.user.lat is None or not t.crop):
                t.reply = Reply("To send alerts I need your location (tell me your village or town and state) and your crop (tomato or potato). "
                                "Then say 'alerts on' again.", trace=["alerts need location and crop"])
                return
            self.state.update_user(user_id, alerts=alerts_on)
            msg = ("Alerts are ON. I will message you only when the forecast is high-risk for your crop, at most once a day. "
                   "Say 'alerts off' to stop." if alerts_on else "Alerts are OFF.")
            t.reply = Reply(msg, trace=["alerts " + ("on" if alerts_on else "off")])
            return
        if notes and len(text) < 70 and "?" not in text:
            t.reply = Reply("Noted (" + ", ".join(notes) + "). You can now ask me for the weather outlook for your crop.",
                            trace=["profile updated: " + ", ".join(notes)])
            return
        t.user = self.state.get_user(user_id)

    def step_route(self, t: Turn) -> None:
        t.text = mask(t.text)  # phone numbers and ID numbers never reach the history or the language model
        warning = banned.warning_for(t.text)  # "can I spray endosulfan?" gets a clear no, whatever else it asks
        if warning:
            self.state.add_history(t.user_id, "user", t.text)
            self.state.add_history(t.user_id, "bot", warning)
            t.reply = Reply(warning, trace=t.trace + ["asked about a product that is not allowed"])
            return
        t.intent = self.detect_intent(t.text)
        t.trace.append(f"intent: {t.intent}; crop: {t.crop}")
        self.state.add_history(t.user_id, "user", t.text)
        # ---- not about our crops at all: say what we CAN do instead of guessing
        if t.intent == "other":
            t.reply = Reply(SCOPE_TEXT, abstained=True, trace=t.trace + ["off-topic or small talk"])

    def step_spray(self, t: Turn) -> None:
        """Spray timing: weather tool."""
        user, trace = t.user, t.trace
        if user.lat is None:
            self.awaiting_place.add(t.user_id)
            t.reply = Reply(ASK_LOCATION, trace=trace)
            return
        try:
            advice = weather_tool.spray_advice(self.weather_fn(user.lat, user.lon))
        except Exception as exc:
            t.reply = Reply("I could not reach the weather service right now. Please try again later.", trace=trace + [f"weather error: {type(exc).__name__}"])
            return
        trace.append(f"weather: ok_to_spray={advice.ok_to_spray}")
        self.state.add_history(t.user_id, "bot", advice.reason)
        t.reply = Reply(advice.reason, [{"title": "Open-Meteo forecast", "url": "https://open-meteo.com", "doc_id": "open-meteo"}], trace=trace)

    def step_outlook(self, t: Turn) -> None:
        """Outlook: weather-based disease risk, soil and season fit, which crop suits the weather."""
        user, crop, text, trace = t.user, t.crop, t.text, t.trace
        if user.lat is None:
            self.awaiting_place.add(t.user_id)
            t.reply = Reply(ASK_LOCATION, trace=trace)
            return
        try:
            forecast = self.weather_fn(user.lat, user.lon)
        except Exception as exc:
            t.reply = Reply("I could not reach the weather service right now.", trace=trace + [f"weather error: {type(exc).__name__}"])
            return
        choosing = re.search(r"which crop|what (?:can|should) i (?:grow|plant)|tomato or potato|grow now|plant (?:potato|tomato)|आलू लगाना|लगाना ठीक|టమాటా వేయాలా", text.lower())
        if choosing or not crop:
            body = suit_tool.compare_crops(user.soil, forecast)
            if crop:
                body += "\n\n" + suit_tool.outlook(crop, user.soil, forecast)
        else:
            stage = profile_tool.crop_stage(crop, user.planted_on)
            head = f"Your {crop} is at: {stage}.\n" if stage else ""
            body = head + risk_tool.summarize(crop, risk_tool.assess(crop, forecast)) + "\n\n" + suit_tool.outlook(crop, user.soil, forecast)
        self.state.add_history(t.user_id, "bot", body)
        sources = [{"title": "Open-Meteo forecast", "url": "https://open-meteo.com", "doc_id": "open-meteo"},
                   {"title": "TNAU Agritech Portal", "url": "https://agritech.tnau.ac.in", "doc_id": "tnau"}]
        t.reply = Reply(body, sources, trace=trace + ["outlook from forecast"])

    def step_price(self, t: Turn) -> None:
        """Price: mandi tool (nearby markets when we know where the farmer is)."""
        user, crop, trace = t.user, t.crop, t.trace
        if not crop:
            t.reply = Reply("Which crop? Tomato or potato?", trace=trace)
            return
        try:
            if user.lat is not None and self.price_fn is price_tool.fetch_prices:
                msg, err = markets_tool.markets_for(user, crop, self.state)
                if err == "no_key":
                    msg = price_tool.describe_prices(None, crop)
            else:
                msg = price_tool.describe_prices(self.price_fn(crop.title(), user.state), crop)
        except Exception as exc:
            t.reply = Reply("I could not reach the market-price service right now.", trace=trace + [f"price error: {type(exc).__name__}"])
            return
        t.reply = Reply(msg, [{"title": "Agmarknet via data.gov.in", "url": "https://data.gov.in", "doc_id": "agmarknet"}], trace=trace)

    def step_advice(self, t: Turn) -> None:
        """Advice: retrieval (RAG), the "do I know this?" gate, then the answerer and its dose guard."""
        text, crop, trace = t.text, t.crop, t.trace
        # a Hindi/Telugu question may not name the crop in English, so we add it for the retriever
        query = text if (not crop or crop in text.lower()) else f"{crop} {text}"
        hits, sim = self._rag(query, trace, gate_text=text, crop=search_crop(text, crop))
        if self.gate is not None:
            vec = self.embedder.embed_queries([text])[0]
            p = self.gate.score(vec)
            trace.append(f"topic gate: p(answerable)={p:.2f}")
            if not self.gate.answerable(vec, text):
                t.reply = Reply(ABSTAIN_TEXT, abstained=True, trace=trace)
                return
        elif sim < self.abstain_threshold:
            t.reply = Reply(ABSTAIN_TEXT, abstained=True, trace=trace)
            return
        ans = self.answerer.answer(text + self.question_suffix, hits)
        reply, notes = self._checked(ans, search_crop(text, crop))
        self.state.add_history(t.user_id, "bot", reply)
        t.reply = Reply(reply, ans.sources, trace=trace + notes)


def _load_threshold(path: Path | None) -> float:
    """The "I don't know" cut-off is MEASURED, not guessed: scripts/calibrate_abstain.py writes it."""
    path = path or Path(__file__).resolve().parents[1] / "data" / "eval" / "calibration.json"
    if path.exists():
        return float(json.loads(path.read_text())["abstain_threshold"])
    return 0.80  # conservative default until calibrated
