"""The village-centre conversation as a LangGraph graph.

    who ──► read ──► soil | water | sell | care | photo | chat ──► speak
     └──────────────── (picking a name, buttons) ───────────────────┘

who    which farmer is at the computer (no model involved)
read   a button, a bare answer to our question, or Gemini reading the message with the chat history
...    one step per kind of help; each writes its reply in English
speak  safety is already done on the English; now rewrite it in the farmer's language and add the buttons

Advice questions are handed to the same `Agent` as before (retrieval, topic gate, dose guard, banned-product check).
"""
import re
import time
from dataclasses import dataclass, field
from datetime import date
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .. import banned
from ..agent import ASK_BETTER_PHOTO, ASK_LOCATION, LABEL_TO_QUERY, Agent, Reply
from ..profile import parse_alert_command, parse_place, parse_soil, wants_deletion
from ..redact import mask
from ..telegram_channel import PIN_BUTTON, format_reply
from ..tools import agmarknet, mandi_directory
from ..tools import markets as markets_tool
from ..tools import moisture as moisture_tool
from . import selling, soil, words
from .brain import Brain, Understanding, digits, numbers_in, read_by_rules
from .store import Farmers

READINGS_HELP = ("🧪 Type the numbers from your test kit. For example:\nph 6.8 moisture 30 humidity 60 temp 28\n"
                 "You can add N P K and your soil (red, black, sandy, loamy, clay).")
SELL_PRICE_HELP = ("Type a market you can reach, today's price there and how far it is. For example:\n"
                   "Madanapalle 1800 per quintal 40 km")
OFF_TOPIC = ("I can help with tomato and potato: which one to plant, watering, sick plants (send a leaf photo) and "
             "selling. Tap a button below 👇")
READING_KEYS = ("ph", "moisture_pct", "humidity_pct", "temperature_c", "nitrogen", "phosphorus", "potassium")
KIT_FRESH_SECONDS = 36 * 3600
NEAR_MANDI = re.compile(r"\b(mandis?|markets?|apmc)\b.*\b(near|nearby|nearest|around|close|closest)\b|"
                        r"\b(near|nearby|nearest|closest)\b.*\b(mandis?|markets?|apmc)\b", re.I)


@dataclass
class KioskReply(Reply):
    buttons: list = field(default_factory=list)
    sticker: str | None = None  # which picture of Chitti the squirrel goes with it
    photo: bytes | None = None  # a picture to send first (the government site's captcha)


class S(TypedDict, total=False):
    chat: str
    text: str
    image: bytes | None
    location: tuple | None
    farmer: str | None
    data: dict
    u: Understanding
    route: str
    english: str
    sources: list
    abstained: bool
    buttons: list | None
    sticker: str
    photo: bytes | None
    trace: list
    reply: KioskReply


class KioskAgent:
    def __init__(self, agent: Agent, brain: Brain | None = None, moisture=None,
                 window_fn=moisture_tool.fetch_window, place_fn=markets_tool.reverse_place, today_fn=date.today):
        self.agent = agent
        self.state, self.classifier, self.answerer = agent.state, agent.classifier, agent.answerer
        self.brain = brain or Brain()
        agent.question_suffix = "\n(Write the reply in English.)"  # translated afterwards, in one place
        self.moisture = moisture if moisture is not None else moisture_tool.MoistureModel.load()
        self.window_fn, self.place_fn, self.today_fn = window_fn, place_fn, today_fn
        self.farmers = Farmers(agent.state.db)
        self._fixed: dict[tuple, str] = {}  # translations of sentences we have already done
        self._mood: dict[str, str] = {}     # last sticker sent to each chat, so we do not repeat it
        self.graph = self._build()

    # ------------------------------------------------------------------ the graph
    def _build(self):
        g = StateGraph(S)
        for name in ("who", "read", "soil", "water", "sell", "care", "photo", "chat", "speak"):
            g.add_node(name, getattr(self, f"node_{name}"))
        g.add_edge(START, "who")
        g.add_conditional_edges("who", lambda s: "speak" if s.get("english") else "read", ["speak", "read"])
        g.add_conditional_edges("read", lambda s: s["route"], ["soil", "water", "sell", "care", "photo", "chat", "speak"])
        for name in ("soil", "water", "sell", "care", "photo", "chat"):
            g.add_edge(name, "speak")
        g.add_edge("speak", END)
        return g.compile()

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()

    def handle(self, user_id: str, text: str | None = None, image: bytes | None = None,
               location: tuple[float, float] | None = None) -> KioskReply:
        return self.graph.invoke({"chat": user_id, "text": (text or "").strip(), "image": image, "location": location,
                                  "trace": []})["reply"]

    # ------------------------------------------------------------------ who is at the computer
    def _picker(self, chat: str, lead: str) -> dict:
        self.farmers.set_session(chat, None, "picking")
        names = list(self.farmers.names(chat))[:8]
        rows = [names[i:i + 2] for i in range(0, len(names), 2)] + [[words.NEW_FARMER]]
        return {"english": lead, "buttons": rows, "farmer": None, "data": {}}

    def node_who(self, s: S) -> dict:
        chat, text = s["chat"], s["text"]
        farmer, stage = self.farmers.session(chat)
        action = words.ACTION_OF.get(text)
        if action == "finish":
            self.farmers.set_session(chat, None)
            return {"english": "🙏 Bye bye! Your details are closed. Tap ▶️ Start for the next visit.",
                    "buttons": [[words.START]], "sticker": "bye", "farmer": farmer}  # farmer: say bye in their language
        if farmer is None:
            if stage is None:  # no visit is open
                if text.lower() in words.START_WORDS:
                    out = self._picker(chat, "🌾 Namaste! Namaskaram! Vanakkam!\nI am Chitti, your little farm helper.\n"
                                             "👤 Who is using the computer now? Tap your name or New farmer.")
                    return {**out, "sticker": "hello"}
                return {"english": "👋 Tap ▶️ Start to begin your visit.", "buttons": [[words.START]]}
            known = self.farmers.names(chat)
            if stage == "naming" and text and text != words.NEW_FARMER and not s.get("image"):
                name = text[:40]
                self.farmers.set_session(chat, known.get(name) or self.farmers.create(chat, name), "language")
                return {"english": f"Hello {name}! 👋 Which language do you like?",
                        "buttons": [list(words.LANGUAGE_BUTTONS)[i:i + 3] for i in (0, 3)]}
            if text in known:
                self.farmers.set_session(chat, known[text])
                data = self.farmers.get(known[text])
                return {"english": f"Welcome back, {text}! 👋 What do you need today?", "farmer": known[text], "data": data}
            if text == words.NEW_FARMER:
                self.farmers.set_session(chat, None, "naming")
                return {"english": "✍️ Type your name.", "buttons": []}
            return self._picker(chat, "👤 Tap your name or New farmer.")

        data = self.farmers.get(farmer)
        if stage == "language":
            if text in words.LANGUAGE_BUTTONS:
                data["language"], data["romanised"] = words.LANGUAGE_BUTTONS[text]
                self.farmers.save(farmer, data)
                self.farmers.set_session(chat, farmer, "village")
                return {"english": "📍 Where is your field? Tap the button to share the exact spot from your phone, or type the "
                                   "village and state, for example:\nMadanapalle, Andhra Pradesh",
                        "farmer": farmer, "data": data, "buttons": [[PIN_BUTTON]]}
            stage = None  # they just started talking: carry on
        self.farmers.set_session(chat, farmer, stage)
        out = {"farmer": farmer, "data": data}
        if s.get("location"):
            self.state.update_user(farmer, lat=s["location"][0], lon=s["location"][1], state=None, district=None)
            self.farmers.set_session(chat, farmer)
            return {**out, "english": "📍 Saved your location. What do you need?"}
        if stage == "village" and text and not action:
            saved = self._save_village(farmer, data, text)
            if saved:
                self.farmers.set_session(chat, farmer)
                return {**out, "english": saved}
        return out

    def _save_village(self, farmer: str, data: dict, text: str) -> str | None:
        """Reply if `text` was a place we could find, an apology if it looked like a place, None if it was something else."""
        place = parse_place(text, awaiting=True)
        if place is None and len(text.split()) <= 6 and not numbers_in(text) and "?" not in text:
            u, _ = self.brain.understand(f"My village is {text}", [], self._lang(data))  # a name typed in Telugu or Tamil
            place = (u.village, None) if u.village else None
        if place is None:
            return None
        pos = self.agent.geocode_fn(place[0], place[1], self.state)
        if pos is None:
            return "🤔 I could not find that place. Type the nearest bigger town and the state."
        self.state.update_user(farmer, lat=pos[0], lon=pos[1], state=place[1], district=None)
        return f"📍 Saved: {place[0]}{', ' + place[1] if place[1] else ''}. What do you need? 👇"

    @staticmethod
    def _lang(data: dict) -> tuple[str, bool]:
        return data.get("language", "en"), data.get("romanised", False)

    # ------------------------------------------------------------------ what did they ask
    def node_read(self, s: S) -> dict:
        farmer, data, text = s["farmer"], s["data"], s["text"]
        trace = s["trace"]
        if s.get("image"):
            return {"route": "photo"}
        action = words.ACTION_OF.get(text)
        language, romanised = self._lang(data)
        if action:  # a tapped button: no model needed
            data.pop("pending", None)
            if action == "sick":
                self.farmers.save(farmer, data)
                return {"route": "speak", "english": "📷 Send a clear photo of one sick leaf. Or tell me what you see."}
            if action == "sell":
                data["sell"] = {}
            self.farmers.save(farmer, data)
            return {"route": {"soil_check": "soil", "watering": "water", "sell": "sell"}[action],
                    "u": Understanding(language=language, romanised=romanised, intent=action, english="")}

        crop_tap = {"🍅 Tomato": "tomato", "🥔 Potato": "potato"}.get(text)
        pending = data.get("pending")
        if pending == "captcha" and data.get("captcha") and text and (re.fullmatch(r"[A-Za-z0-9]{4,8}", text.strip()) or text.strip().lower() in ("skip", "cancel")):
            return self._captcha_answer(s, text)  # the letters from the picture we sent
        bare = re.fullmatch(r"\s*(?:rs\.?\s*)?\d+(?:\.\d+)?\s*(kg|kgs|quintal|quintals|tonne|tonnes|ton|tons)?\s*", digits(text), re.I)
        if crop_tap or (bare and pending in ("quantity", "cost")):  # the answer to what we just asked
            u = Understanding(language=language, romanised=romanised, intent="sell", english=text, crop=crop_tap)
            if bare:
                value = float(re.search(r"\d+(?:\.\d+)?", digits(text)).group())
                unit = (bare.group(1) or "kg").lower()
                if pending == "quantity":
                    u.quantity = value
                    u.quantity_unit = "quintal" if unit.startswith("quin") else "tonne" if unit.startswith("ton") else "kg"
                else:
                    u.cost_per_km = value
            route = data.get("asking", "sell")
            trace.append(f"direct answer for: {pending}")
            return {"route": route, "u": u}

        if not text:
            return {"route": "speak", "english": "Type your question, send a leaf photo, or tap a button 👇"}
        if pending == "offer" and selling.parse_offer(digits(text)):  # a plainly typed market line: no model needed
            return {"route": "sell", "u": Understanding(language=language, romanised=romanised, intent="sell", english=text)}
        if NEAR_MANDI.search(text):  # "mandis near me": answered from the shipped list, no model, no price service
            return {"route": "speak", "english": self._near_mandis(farmer)}
        safe_text = mask(text)  # phone and ID numbers never reach the model
        u, reader = self.brain.understand(safe_text, self.state.recent_history(farmer, 6), (language, romanised))
        trace.append(f"read by {reader}: intent={u.intent} language={u.language}{' (English letters)' if u.romanised else ''}")
        trace.append(f"in English: {u.english}")
        data["language"], data["romanised"] = u.language, u.romanised
        self.farmers.save(farmer, data)
        if wants_deletion(safe_text) or wants_deletion(u.english):
            self.state.delete_user(farmer)
            self.farmers.forget(farmer)
            return {"route": "speak", "english": "🗑️ Done. I deleted your name, village and messages.", "buttons": [[words.NEW_FARMER]]}
        warning = banned.warning_for(safe_text) or banned.warning_for(u.english)
        if warning:
            self.state.add_history(farmer, "user", u.english)
            self.state.add_history(farmer, "bot", warning)
            trace.append("asked about a product that is not allowed")
            return {"route": "speak", "english": "⛔ " + warning, "data": data}

        if parse_alert_command(safe_text) is not None or parse_alert_command(u.english) is not None:
            return {"route": "speak", "english": "🔔 I cannot send alerts from the shared computer. Visit and ask me for the weather any time."}
        updates = {}
        if u.crop:
            updates["crop"] = u.crop
        if u.soil_type or parse_soil(safe_text):
            updates["soil"] = u.soil_type or parse_soil(safe_text)
        if u.days_since_planting is not None:
            updates["planted_on"] = date.fromordinal(self.today_fn().toordinal() - int(u.days_since_planting)).isoformat()
        if updates:
            self.state.update_user(farmer, **updates)
        if u.village:
            saved = self._save_village(farmer, data, f"my village is {u.village}")
            if saved and u.intent in ("greeting", "off_topic"):
                return {"route": "speak", "english": saved}
        route = {"soil_check": "soil", "watering": "water", "sell": "sell", "crop_question": "care",
                 "greeting": "chat", "off_topic": "chat"}.get(u.intent, "care")
        if pending == "readings" and any(getattr(u, k) is not None for k in READING_KEYS):
            route = "soil"
        if pending == "offer" and u.price is not None:
            route = "sell"
        if u.intent in ("finish", "change_farmer"):
            return {"route": "speak", "english": "Tap ⏹️ End below to close your visit."}
        return {"route": route, "u": u, "data": data}

    # ------------------------------------------------------------------ helpers
    def _remember(self, farmer: str, question: str, reply: str):
        if question:
            self.state.add_history(farmer, "user", question)
        self.state.add_history(farmer, "bot", reply[:600])

    def _forecast(self, profile, trace) -> list:
        if profile.lat is None:
            return []
        try:
            return self.agent.weather_fn(profile.lat, profile.lon)
        except Exception as exc:
            trace.append(f"weather error: {type(exc).__name__}")
            return []

    def _weather_line(self, farmer: str, trace: list) -> str:
        forecast = self._forecast(self.state.get_user(farmer), trace)[:3]
        if not forecast:
            return ""
        wind = [d.wind for d in self._window(farmer, trace)[0][3:6]]
        rain = sum(d.rain_mm for d in forecast)
        line = f"🌦️ Next 3 days: {rain:.0f} mm rain" + (f", wind up to {max(wind):.0f} km/h." if wind else ".")
        if any(d.rain_mm >= 2 or d.rain_chance >= 60 for d in forecast[:2]):
            line += " Rain is likely soon: do not spray now, it will wash off."
        return line

    def _window(self, farmer: str, trace: list):
        profile = self.state.get_user(farmer)
        if profile.lat is None:
            return [], None
        try:
            return self.window_fn(profile.lat, profile.lon)
        except Exception as exc:
            trace.append(f"soil weather error: {type(exc).__name__}")
            return [], None

    def _kit(self, data: dict) -> dict:
        kit = data.get("readings") or {}
        return kit if time.time() - kit.get("at", 0) < KIT_FRESH_SECONDS else {}

    def _moisture(self, farmer: str, data: dict, trace: list):
        if self.moisture is None:
            return None
        days, now = self._window(farmer, trace)
        kit = self._kit(data)
        out = self.moisture.predict(days, now, kit.get("moisture_pct"), kit.get("humidity_pct"), kit.get("temperature_c"))
        if out:
            trace.append(f"soil model: {out.today:.3f} -> {out.in_3_days:.3f} ({'kit' if out.from_kit else 'area estimate'})")
        return out

    def _near_mandis(self, farmer: str) -> str:
        profile = self.state.get_user(farmer)
        if profile.lat is None:
            return "📍 Tell me where your field is first (share the exact spot, or type the village and state), then ask again."
        near = mandi_directory.nearest(profile.lat, profile.lon, k=6)
        if not near:
            return "I could not find a government mandi within 150 km of that spot. Try a bigger town nearby."
        return ("🏪 Government mandis near you (straight-line distance, from the town's position):\n"
                f"{mandi_directory.describe(near)}\nTap 💰 Sell to compare them. I do not know today's prices there: ask at the mandi.")

    def _ask_village(self, chat: str, farmer: str) -> str:
        self.farmers.set_session(chat, farmer, "village")
        return ("📍 First tell me where your field is. Share the exact spot with the button, or type the village and state, "
                "for example:\nMadanapalle, Andhra Pradesh")

    # ------------------------------------------------------------------ soil kit and crop choice
    def node_soil(self, s: S) -> dict:
        farmer, data, u, trace = s["farmer"], s["data"], s["u"], s["trace"]
        given = {k: getattr(u, k) for k in READING_KEYS if getattr(u, k) is not None}
        if given:
            data["readings"] = {**self._kit(data), **given, "at": time.time()}
        kit = self._kit(data)
        profile = self.state.get_user(farmer)
        if not kit and not (u.soil_type or u.english):
            data["pending"] = "readings"
            self.farmers.save(farmer, data)
            return {"english": READINGS_HELP}
        data["pending"] = None if "ph" in kit else "readings"
        self.farmers.save(farmer, data)
        ph = kit.get("ph")
        if ph is not None and not 3 <= ph <= 10:
            return {"english": f"🤔 pH {ph:g} does not look right for soil (usually 3 to 10). Please test again and type it."}
        forecast = self._forecast(profile, trace)
        text, best, sources = soil.advise(ph, profile.soil, forecast, self.today_fn().month)
        trace.append(f"soil check: pH={ph} soil={profile.soil} best={best}")
        extra = []
        if given:  # say what was read, so a wrong reading is seen at once
            names = {"ph": "pH {:g}", "moisture_pct": "moisture {:g}%", "humidity_pct": "humidity {:g}%", "temperature_c": "temperature {:g} C"}
            heard = [names[k].format(v) for k, v in given.items() if k in names]
            if heard:
                extra.append("\n🧾 I read: " + ", ".join(heard) + " (if this is wrong, type the numbers again like: ph 6.8 moisture 30 humidity 60)")
        mf = self._moisture(farmer, data, trace)
        if mf:
            where = "your reading" if mf.from_kit else "estimate for your area"
            extra.append(f"\n💧 Soil moisture ({where}) {mf.today * 100:.0f}% → about {mf.in_3_days * 100:.0f}% in 3 days "
                         "if you do not water.")
        npk = [f"{label} {kit[k]:g}" for label, k in (("N", "nitrogen"), ("P", "phosphorus"), ("K", "potassium")) if k in kit]
        if npk:
            extra.append(f"\n📝 Noted {', '.join(npk)}. Kits use different units, so show these to the Krishi Vigyan Kendra "
                         "for the fertiliser amount.")
        if ph is None:
            extra.append("\n🧪 Test the pH and type it, it matters most.")
        if profile.lat is None:
            extra.append("\n" + self._ask_village(s["chat"], farmer))
        text += "".join(extra)
        if best and not profile.crop:
            self.state.update_user(farmer, crop=best)
        self._remember(farmer, u.english or "soil check", text)
        return {"english": text, "sources": sources, "sticker": "soil"}

    # ------------------------------------------------------------------ water
    def node_water(self, s: S) -> dict:
        farmer, data, u, trace = s["farmer"], s["data"], s["u"], s["trace"]
        profile = self.state.get_user(farmer)
        if profile.lat is None:
            return {"english": self._ask_village(s["chat"], farmer)}
        mf = self._moisture(farmer, data, trace)
        lines = ["💧 Watering"]
        if mf:
            where = "your reading" if mf.from_kit else "estimate for your area"
            lines.append(f"Soil moisture now ({where}): {mf.today * 100:.0f}%")
            lines.append(f"In 3 days without watering: about {mf.in_3_days * 100:.0f}% (usually within {mf.usual_error * 100:.0f} points)")
            lines.append(f"🌧️ Rain in the next 3 days: {mf.rain_next_3d:.0f} mm. 🌬️ Wind up to {mf.wind_max:.0f} km/h.")
            if mf.in_3_days > mf.today + 0.01 or (mf.rain_days and mf.level == "wet"):
                lines.append("👉 Rain should wet the soil. You can wait; feel the soil again before watering.")
            elif mf.level == "dry":
                lines.append("👉 The soil is heading to the dry side. Water soon, and check it by hand.")
            else:
                lines.append("👉 No hurry. Keep your usual weekly watering and check a handful of soil first.")
            lines.append("(This is what the weather does to the top soil. If you watered recently, trust your hand test.)")
            if not mf.from_kit:
                lines.append("🧪 For a better answer, type your kit's reading, for example: moisture 25")
        else:
            line = self._weather_line(farmer, trace)
            lines.append(line or "I could not reach the weather service. Feel the soil: water if it is dry a finger deep.")
        crop = u.crop or profile.crop
        for name in [crop] if crop else list(soil.CROPS):
            lines.append(f"{soil.CROPS[name]['emoji']} {soil.CROPS[name]['water']}")
        text = "\n".join(lines)
        self._remember(farmer, u.english or "when should I water?", text)
        sources = [{"title": "Open-Meteo forecast", "url": "https://open-meteo.com", "doc_id": "open-meteo"}]
        return {"english": text, "sources": sources + ([soil.CROPS[crop]["source"]] if crop else []), "sticker": "water"}

    # ------------------------------------------------------------------ questions answered from the documents
    def node_care(self, s: S) -> dict:
        farmer, u, trace = s["farmer"], s["u"], s["trace"]
        reply = self.agent.handle(farmer, text=u.english)  # retrieval, topic gate, dose guard, banned products
        trace += reply.trace
        if reply.text == ASK_LOCATION:
            return {"english": self._ask_village(s["chat"], farmer)}
        text = reply.text
        weather = "" if reply.abstained else self._weather_line(farmer, trace)
        if weather and "Rain is likely on" not in text:
            text += "\n\n" + weather
        return {"english": text, "sources": reply.sources, "abstained": reply.abstained, "sticker": "doctor"}

    # ------------------------------------------------------------------ leaf photo: two opinions
    def node_photo(self, s: S) -> dict:
        farmer, trace, image = s["farmer"], s["trace"], s["image"]
        mine, prob = (None, 0.0)
        if self.classifier is not None:
            mine, prob = self.classifier.predict(image)
        view = self.brain.look_at_leaf(image)
        second = view.label if view and view.label != "unsure" else None
        trace.append(f"leaf model: {mine} ({prob:.2f}); second look: {view.label if view else 'unavailable'}")
        name = lambda label: label.replace("__", " ").replace("_", " ")

        if second == "not_a_tomato_or_potato_leaf":
            return {"english": "🤔 This does not look like a tomato or potato leaf. Send a close photo of one sick leaf.", "abstained": True}
        if mine and second and mine != second:
            text = (f"🤔 My two checks disagree ({name(mine)} or {name(second)}), so I will not guess. Send a closer photo "
                    "in daylight, or show the leaf at the Krishi Vigyan Kendra.")
            return {"english": text, "abstained": True}
        label = mine or second
        if label is None:
            return {"english": "📷 " + ASK_BETTER_PHOTO, "abstained": True}
        if mine and second:
            lead = f"🔍 This looks like {name(label)}. Both checks agree."
        elif mine:
            lead = f"🔍 This looks like {name(label)} (my model is {prob:.0%} sure)."
        else:
            lead = f"🔍 My own model is not sure. A second look suggests {name(label)}: treat this as a possibility."
        crop = label.split("__")[0]
        self.state.update_user(farmer, crop=crop)
        query = LABEL_TO_QUERY.get(label)
        if query is None:
            text = lead + "\nThe leaf looks healthy. If you still see a problem, send another photo or describe it."
            self._remember(farmer, "[leaf photo]", text)
            return {"english": text}
        hits, _ = self.agent._rag(query, trace, crop=crop)
        ans = self.agent.answerer.answer(query + self.agent.question_suffix, hits, context=f"The photo looks like: {name(label)}.")
        advice, notes = self.agent._checked(ans, crop)
        trace += notes
        weather = self._weather_line(farmer, trace)
        text = "\n\n".join(p for p in (lead, advice, weather) if p)
        self._remember(farmer, f"[leaf photo: {name(label)}]", text)
        return {"english": text, "sources": ans.sources, "sticker": "doctor"}

    # ------------------------------------------------------------------ selling
    def node_sell(self, s: S) -> dict:
        farmer, data, u, trace = s["farmer"], s["data"], s["u"], s["trace"]
        profile = self.state.get_user(farmer)
        sell = data.setdefault("sell", {})
        data["asking"] = "sell"

        def ask(pending: str, question: str, buttons=None) -> dict:
            data["pending"] = pending
            self.farmers.save(farmer, data)
            out = {"english": question}
            if buttons is not None:
                out["buttons"] = buttons
            return out

        if u.crop:
            sell["crop"] = u.crop
        if u.quantity is not None:
            sell["quantity_kg"] = u.quantity * selling.KG_IN[u.quantity_unit or "kg"]
        if u.cost_per_km is not None:
            sell["cost_per_km"] = u.cost_per_km
        typed = self._typed_offer(s["text"], u, profile, trace)
        if typed:
            sell.setdefault("offers", [])
            sell["offers"] = [o for o in sell["offers"] if o["market"] != typed["market"]] + [typed]

        if "crop" not in sell:
            return ask("crop", "🧺 What do you want to sell?", [words.CROP_BUTTONS])
        if "quantity_kg" not in sell:
            return ask("quantity", "⚖️ How much do you have? For example: 500 kg or 5 quintal")
        if "cost_per_km" not in sell:
            return ask("cost", "🚚 What does transport cost you per km, in rupees? For example: 15")
        if profile.lat is None and not sell.get("offers"):
            return {"english": self._ask_village(s["chat"], farmer)}

        offers = [selling.Offer(**o) for o in sell.get("offers", [])]
        source = []
        if not offers:
            found = self._mandi_offers(sell["crop"], profile, trace)
            if found is None:  # nothing recent saved for this state: a person must solve one captcha for everyone
                asked = self._ask_captcha(farmer, data, profile, trace, "🔐 To get today's government mandi prices I need you to type the letters "
                                          "in this picture (the government site asks this). One answer is enough for every farmer in your state today.")
                if asked:
                    return asked
                found = []
            offers = found
            source = [{"title": "Agmarknet 2.0, the government's mandi price service (agmarknet.gov.in)", "url": "https://agmarknet.gov.in",
                       "doc_id": "agmarknet"}]
        if not offers:
            near = mandi_directory.nearest(profile.lat, profile.lon, k=5) if profile.lat is not None else []
            if near:
                trace.append(f"no prices; listed {len(near)} nearby mandis")
                return ask("offer", "📡 I cannot get today's government mandi prices right now, and I will not guess a price.\n"
                           f"🏪 Mandis near you (straight-line distance):\n{mandi_directory.describe(near)}\n"
                           f"Ask at one of them, then type its price. For example:\n{near[0]['short']} 1800 per quintal")
            return ask("offer", "📡 I cannot get today's government mandi prices right now, and I will not guess a price.\n"
                       + SELL_PRICE_HELP)
        results = selling.compare(offers, sell["quantity_kg"], sell["cost_per_km"])
        text = selling.describe(sell["crop"], results, sell["quantity_kg"], sell["cost_per_km"])
        text += "\n➕ To compare another market, type it with its price and distance."
        data["pending"] = "offer"
        self.farmers.save(farmer, data)
        trace.append(f"selling: {len(offers)} markets compared")
        self._remember(farmer, u.english or "sell", text)
        return {"english": text, "sources": source, "sticker": "money"}

    def _typed_offer(self, text: str, u: Understanding, profile, trace) -> dict | None:
        """A market and price the farmer told us. Distance: what they said, else worked out from the market's name."""
        price, unit, market, km = u.price, u.price_unit, u.market_name, u.market_km
        line = selling.parse_offer(digits(text))
        if line:
            market, price = market or line[0], price if price is not None else line[1]
            unit, km = unit or line[2], km if km is not None else line[3]
        if price is None or not market:
            return None
        if km is None and profile.lat is not None:
            known = mandi_directory.find(market, profile.lat, profile.lon)
            if known and known["km"] is not None:
                market, km = known["short"], known["km"]
        if km is None and profile.lat is not None:
            pos = self.agent.geocode_fn(market, profile.state, self.state)
            if pos:
                km = markets_tool.haversine_km(profile.lat, profile.lon, *pos)
        if km is None:
            trace.append(f"no distance for {market}")
            return None
        per_kg = unit == "kg" or (unit is None and price < 200)  # shown back per quintal, so a wrong reading is visible
        return {"market": market.strip().title(), "km": round(float(km), 1), "price_per_quintal": price * 100 if per_kg else price,
                "when": "you told me"}

    def _mandi_offers(self, crop: str, profile, trace) -> list[selling.Offer] | None:
        """Offers from the saved state report. None = nothing recent is saved (a captcha is needed); [] = saved but no usable market."""
        try:
            state = profile.state or self.place_fn(profile.lat, profile.lon)[0]
            records = agmarknet.fresh_records(state, crop, self.today_fn()) if state else []
        except Exception as exc:
            trace.append(f"price cache error: {type(exc).__name__}")
            return []
        if records is None:
            trace.append("no recent saved prices for this state")
            return None
        offers = []
        for r in records:
            pos = mandi_directory.position_of(r.market)
            if pos:
                km = markets_tool.haversine_km(profile.lat, profile.lon, *pos)
                if km <= 150:
                    offers.append(selling.Offer(mandi_directory.short_name(r.market), round(km, 1), r.modal_price, r.date))
        trace.append(f"saved prices: {len(records)} markets, {len(offers)} placed within 150 km")
        return sorted(offers, key=lambda o: o.km)[:6]

    def _ask_captcha(self, farmer: str, data: dict, profile, trace, lead: str, tries: int = 0) -> dict | None:
        """A captcha picture for the farmer to read. None if the service cannot give one (then the typed route is used)."""
        try:
            state = profile.state or self.place_fn(profile.lat, profile.lon)[0]
            sid = agmarknet.state_id(state) if state else None
            if sid is None:
                return None
            key, png = agmarknet.new_captcha()
        except Exception as exc:
            trace.append(f"captcha not available: {type(exc).__name__}")
            return None
        data["captcha"] = {"key": key, "state": state, "sid": sid, "tries": tries}
        data["pending"] = "captcha"
        self.farmers.save(farmer, data)
        trace.append("asked the farmer for a captcha")
        return {"english": lead + "\nType the letters and numbers exactly as you see them (capital and small letters matter). "
                                  "Or type skip.",
                "photo": png}

    def _captcha_answer(self, s: S, text: str) -> dict:
        """The farmer's answer to a captcha: get the state's report, save it, and carry on with the sale."""
        farmer, data, trace = s["farmer"], s["data"], s["trace"]
        cap = data["captcha"]
        language, romanised = self._lang(data)
        profile = self.state.get_user(farmer)
        if text.strip().lower() in ("skip", "cancel"):
            data.pop("captcha", None)
            data["pending"] = "offer"
            self.farmers.save(farmer, data)
            near = mandi_directory.nearest(profile.lat, profile.lon, k=5) if profile.lat is not None else []
            tail = (f"🏪 Mandis near you:\n{mandi_directory.describe(near)}\n" if near else "") + SELL_PRICE_HELP
            return {"route": "speak", "english": "👍 No problem. " + tail}
        try:
            day = agmarknet.request_day(self.today_fn())
            raw = agmarknet.fetch_report(cap["sid"], day, text, cap["key"])
            agmarknet.save(cap["state"], day, agmarknet.parse(raw))
            trace.append(f"saved the {cap['state']} report for {day}")
        except agmarknet.CaptchaWrong:
            if cap["tries"] + 1 >= 3:
                data.pop("captcha", None)
                data["pending"] = "offer"
                self.farmers.save(farmer, data)
                return {"route": "speak", "english": "🤔 That did not match three times, so I will stop. " + SELL_PRICE_HELP}
            again = self._ask_captcha(farmer, data, profile, trace, "🤔 That did not match. Here is a new picture.", cap["tries"] + 1)
            return {"route": "speak", **(again or {"english": SELL_PRICE_HELP})}
        except (agmarknet.NoData, agmarknet.ServiceDown) as exc:
            data.pop("captcha", None)
            data["pending"] = "offer"
            self.farmers.save(farmer, data)
            trace.append(f"price report not available: {type(exc).__name__}")
            return {"route": "speak", "english": "📡 The government site had no price report for your state right now, and I will not guess a price.\n" + SELL_PRICE_HELP}
        data.pop("captcha", None)
        data["pending"] = None
        self.farmers.save(farmer, data)
        return {"route": "sell", "u": Understanding(language=language, romanised=romanised, intent="sell", english=text)}

    # ------------------------------------------------------------------ small talk and the way out
    def node_chat(self, s: S) -> dict:
        if s["u"].intent == "off_topic":
            return {"english": OFF_TOPIC, "abstained": True}
        name = s["data"].get("name", "")
        return {"english": f"Hello {name}! 👋 What do you need today? Tap a button or just type.", "sticker": "hello"}

    def node_speak(self, s: S) -> dict:
        farmer, trace = s.get("farmer"), s["trace"]
        data = self.farmers.get(farmer) if farmer else {}
        language, romanised = self._lang(data)
        english = format_reply(s.get("english") or OFF_TOPIC, [])  # no [1] marks, one step per line
        text = english
        if language != "en":
            key = (english, language, romanised)
            text = self._fixed.get(key) or self.brain.translate(english, language, romanised)
            if text is None:
                trace.append(f"translation refused ({self.brain.problem}): sent in English")
                text = english
            else:
                if len(self._fixed) > 500:
                    self._fixed.clear()
                self._fixed[key] = text
        buttons = s.get("buttons")
        if buttons is None:
            buttons = words.menu(language, romanised) if farmer else []
        mood = s.get("sticker")
        if mood and self._mood.get(s["chat"]) == mood:
            mood = None  # the same picture twice in a row is clutter
        elif mood:
            self._mood[s["chat"]] = mood
        return {"reply": KioskReply("🐿️ " + text, s.get("sources") or [], bool(s.get("abstained")), trace,
                                    buttons=buttons, sticker=mood, photo=s.get("photo"))}
