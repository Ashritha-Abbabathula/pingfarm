"""The village-centre bot. Gemini, the weather and prices are stand-ins; retrieval and the safety checks are real."""
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pingfarm.kiosk import soil, words  # noqa: E402
from pingfarm.kiosk.brain import Brain, Understanding, keep_typed_numbers, read_by_rules, right_script, same_facts  # noqa: E402
from pingfarm.kiosk.selling import Offer, compare, parse_offer  # noqa: E402
from pingfarm.tools.moisture import Day, MoistureModel, features  # noqa: E402
from pingfarm.tools.weather import DayForecast  # noqa: E402

needs_corpus = pytest.mark.skipif(not (ROOT / "data" / "raw").exists(), reason="run scripts/fetch_corpus.py first")
TODAY = date(2026, 11, 10)


# ------------------------------------------------------------------ the checks that do not trust the model
def test_numbers_the_farmer_never_typed_are_thrown_out():
    u = Understanding(language="te", romanised=True, intent="soil_check", english="pH is 6.5", ph=6.5, nitrogen=40)
    assert keep_typed_numbers(u, "naa mannu ph 6.5 undi") == ["nitrogen"]
    assert u.ph == 6.5 and u.nitrogen is None


def test_native_digits_and_weeks_count_as_typed():
    u = Understanding(language="te", romanised=False, intent="sell", english="", quantity=500, days_since_planting=21)
    assert keep_typed_numbers(u, "౫౦౦ కిలోలు, 3 వారాల క్రితం నాటాను") == []


def test_translation_must_keep_ticks_and_the_right_script():
    assert not same_facts("✅ pH 6.8\n❌ too warm", "✅ pH 6.8\n✅ too warm")
    assert right_script("neellu pettandi", "te", True) and not right_script("నీళ్లు pettandi", "te", True)
    assert right_script("தண்ணீர் விடுங்கள்", "ta", False) and not right_script("पानी दें", "ta", False)


def test_a_quantity_is_not_mistaken_for_a_market_price():
    assert parse_offer("naa daggara 5 quintal tomato undi") is None
    assert parse_offer("Madanapalle 1800 per quintal 40 km") == ("Madanapalle", 1800.0, "quintal", 40.0)


def test_translation_must_keep_numbers_and_products():
    english = "Spray Mancozeb 2 g per litre."
    assert same_facts(english, "Mancozeb 2 g ఒక లీటరు నీటికి పిచికారీ చేయండి.")
    assert not same_facts(english, "Mancozeb 20 g ఒక లీటరు నీటికి పిచికారీ చేయండి.")   # changed number
    assert not same_facts(english, "Zineb 2 g ఒక లీటరు నీటికి పిచికారీ చేయండి.")       # changed product
    assert not same_facts(english, "మందు పిచికారీ చేయండి.")                            # lost both


@pytest.mark.parametrize("text,language,romanised", [
    ("naa tomato mokka ki neellu enta pettali", "te", True),
    ("en thakkali chediku evvalavu thanni", "ta", True),
    ("టమాటాకు నీళ్లు ఎప్పుడు పెట్టాలి", "te", False),
    ("தக்காளி விலை என்ன", "ta", False),
    ("When should I water my tomato plants?", "en", False),
])
def test_rules_read_language_when_gemini_is_off(text, language, romanised):
    u = read_by_rules(text)
    assert (u.language, u.romanised) == (language, romanised)


def test_rules_read_a_kit_line():
    u = read_by_rules("ph 6.8 moisture 30 humidity 60 temp 28 N 40 P 20 K 30")
    assert (u.intent, u.ph, u.moisture_pct, u.humidity_pct, u.temperature_c, u.potassium) == ("soil_check", 6.8, 30, 60, 28, 30)


def test_without_gemini_nothing_is_invented():
    brain = Brain(llms=[])
    assert brain.translate("Water on Monday.", "te", False) is None
    assert brain.look_at_leaf(b"x") is None
    assert brain.understand("hello", [], ("en", False))[1] == "rules"


# ------------------------------------------------------------------ soil and selling arithmetic
def week(t_min, t_max):
    return [DayForecast(f"d{i}", 0, 0, t_min, t_max) for i in range(7)]


def test_soil_advice_follows_the_published_ranges():
    text, best, sources = soil.advise(6.8, "loamy", week(18, 28), 11)
    assert best == "tomato" and "pH 6.8" in text and sources
    assert soil.advise(5.1, None, week(14, 24), 10)[1] == "potato"
    assert soil.advise(9.0, None, week(30, 42), 3)[1] is None  # nothing fits: say so
    assert soil.advise(None, None, [], 12)[1] is None           # the month alone chooses nothing


def test_transport_can_make_the_dearer_market_the_worse_one():
    near, far = Offer("Near", 10, 1500, "today"), Offer("Far", 200, 1700, "today")
    results = compare([far, near], quantity_kg=500, cost_per_km=15)
    assert [r.offer.market for r in results] == ["Near", "Far"]
    assert results[0].left == 1500 * 5 - 2 * 10 * 15


# ------------------------------------------------------------------ the soil moisture model
def days(rain=0.0):
    return [Day((TODAY + timedelta(i - 3)).isoformat(), rain, 26, 60, 12, 4) for i in range(8)]


@pytest.mark.skipif(not (ROOT / "models" / "soil_moisture.joblib").exists(), reason="run scripts/train_soil_model.py first")
def test_trained_model_dries_without_rain_and_wets_with_it():
    model = MoistureModel.load()
    dry, wet = model.predict(days(0), 0.25), model.predict(days(25), 0.25)
    assert dry.in_3_days < 0.25 < wet.in_3_days
    assert model.predict(days(0), 0.25, kit_moisture_pct=40).today == 0.40  # the farmer's reading wins
    assert model.predict(days(0), None) is None                            # no reading at all: no number
    assert len(features(days(0), 3, 0.2)) == 12


# ------------------------------------------------------------------ whole conversations
@pytest.fixture(scope="module")
def parts():
    from pingfarm.generation import ExtractiveAnswerer
    from pingfarm.rag.chunking import chunk_all
    from pingfarm.rag.documents import load_documents
    from pingfarm.rag.embed import Embedder
    from pingfarm.rag.search import Retriever

    emb = Embedder()
    return emb, Retriever(chunk_all(load_documents(), "fixed", header=True, size=200, overlap=40), emb), ExtractiveAnswerer()


class FakeLeaf:
    def __init__(self, label, prob=0.9):
        self.label, self.prob = label, prob

    def predict(self, image):
        return self.label, self.prob


class FakeBrain(Brain):
    """Rules read the message; "translation" just marks the text so we can see it was asked for."""

    def __init__(self, leaf=None):
        super().__init__(llms=[])
        self.leaf = leaf

    def translate(self, english, language, romanised):
        return f"[{language}{'-abc' if romanised else ''}] {english}"

    def look_at_leaf(self, image):
        from pingfarm.kiosk.brain import LeafView

        return LeafView(label=self.leaf, seen="spots") if self.leaf else None


@pytest.fixture(autouse=True)
def no_real_price_service(tmp_path, monkeypatch):
    """Tests never touch the government site or the real saved prices: an empty cache, and no captcha unless a test brings one."""
    from pingfarm.tools import agmarknet

    monkeypatch.setattr(agmarknet, "CACHE_DIR", tmp_path / "price_cache")
    monkeypatch.setattr(agmarknet, "state_id", lambda name, client=None: 2)

    def unavailable(client=None):
        raise agmarknet.ServiceDown("test")
    monkeypatch.setattr(agmarknet, "new_captcha", unavailable)


def make_kiosk(parts, classifier=None, leaf=None, price_fn=None):
    from pingfarm.agent import Agent
    from pingfarm.kiosk import KioskAgent
    from pingfarm.state import State

    emb, retr, ans = parts

    def no_prices(crop, state):
        raise TimeoutError

    agent = Agent(retr, ans, emb, State(), classifier=classifier, abstain_threshold=0.79,
                  weather_fn=lambda lat, lon: week(20, 28), price_fn=price_fn or no_prices,
                  geocode_fn=lambda name, state, cache: (13.5 + len(name) / 100, 78.5))
    return KioskAgent(agent, brain=FakeBrain(leaf), window_fn=lambda lat, lon: (days(0), 0.2),
                      place_fn=lambda lat, lon: ("Andhra Pradesh", None), today_fn=lambda: TODAY)


def sign_in(kiosk, name="Lakshmi", language="English", chat="pc"):
    kiosk.handle(chat, "hello")
    kiosk.handle(chat, words.NEW_FARMER)
    kiosk.handle(chat, name)
    kiosk.handle(chat, language)
    return kiosk.handle(chat, "Madanapalle, Andhra Pradesh")


@needs_corpus
def test_sign_in_shows_buttons_and_a_sticker(parts):
    k = make_kiosk(parts)
    assert k.handle("pc", "my plant is sick").buttons == [[words.START]]  # a visit begins with Start
    first = k.handle("pc", words.START)
    assert "Chitti" in first.text and first.sticker == "hello" and first.buttons == [[words.NEW_FARMER]]
    done = sign_in(k)
    assert "Madanapalle" in done.text and done.buttons == words.menu("en", False)


@needs_corpus
def test_farmers_on_one_computer_stay_separate(parts):
    k = make_kiosk(parts)
    sign_in(k, "Lakshmi")
    k.handle("pc", "ph 6.8 moisture 30")
    bye = k.handle("pc", "⏹️ End")
    assert bye.sticker == "bye" and bye.buttons == [[words.START]]
    assert ["Lakshmi"] == k.handle("pc", words.START).buttons[0]
    sign_in(k, "Murugan", "தமிழ்")
    assert k.farmers.get("pc:1")["readings"]["ph"] == 6.8
    assert "readings" not in k.farmers.get("pc:2")
    assert k.handle("pc", "💧 தண்ணீர்").text.startswith("🐿️ [ta] ")


@needs_corpus
def test_kit_readings_give_a_crop_and_a_moisture_outlook(parts):
    k = make_kiosk(parts)
    sign_in(k)
    r = k.handle("pc", "ph 6.8 moisture 30 humidity 60 temp 28 N 40")
    assert "Tomato fits better" in r.text and r.sticker == "soil" and "N 40" in r.text
    if k.moisture is not None:
        assert "(your reading) 30%" in r.text


@needs_corpus
def test_water_button_reports_rain_wind_and_the_schedule(parts):
    k = make_kiosk(parts)
    sign_in(k)
    r = k.handle("pc", "💧 Water")
    assert "week" in r.text and r.sticker == "water" and "km/h" in r.text


@needs_corpus
def test_selling_asks_then_uses_typed_prices_when_the_service_is_down(parts):
    k = make_kiosk(parts)
    sign_in(k)
    assert "What do you want to sell" in k.handle("pc", "💰 Sell").text
    assert "How much" in k.handle("pc", "🍅 Tomato").text
    assert "transport" in k.handle("pc", "5 quintal").text
    no_price = k.handle("pc", "15")
    assert "will not guess a price" in no_price.text
    one = k.handle("pc", "Madanapalle 1500 per quintal 10 km")
    assert "= Rs 7200" in one.text
    two = k.handle("pc", "Kolar 1700 per quintal 200 km")
    assert two.text.index("Madanapalle") < two.text.index("Kolar")


MARKETS = [{"id": 1, "name": "Madanapalli APMC", "state": "Andhra Pradesh", "district": "Annamayya", "lat": 13.5558, "lon": 78.5014},
           {"id": 2, "name": "Punganur APMC", "state": "Andhra Pradesh", "district": "Chittoor", "lat": 13.3667, "lon": 78.5700}]


def save_report(day=date(2026, 11, 9)):
    from pingfarm.tools import agmarknet

    agmarknet.save("Andhra Pradesh", day, [
        {"market": "Madanapalli APMC", "commodity": "Tomato", "variety": "Local", "modal": 1900.0, "min": 1500.0, "max": 2100.0, "arrivals": 90.0, "arrivals_unit": "Metric Tonnes"},
        {"market": "Punganur APMC", "commodity": "Tomato", "variety": "Hybrid", "modal": 1600.0, "min": 1200.0, "max": 1900.0, "arrivals": 9.0, "arrivals_unit": "Metric Tonnes"}])


def start_sale(k):
    for step in ("💰 Sell", "🍅 Tomato", "500 kg", "15"):
        r = k.handle("pc", step)
    return r


@needs_corpus
def test_selling_uses_the_saved_government_prices_with_their_date(parts, monkeypatch):
    from pingfarm.tools import mandi_directory

    monkeypatch.setattr(mandi_directory, "load", lambda: MARKETS)
    save_report()
    k = make_kiosk(parts)
    sign_in(k)
    r = start_sale(k)
    assert "Rs 1900 per quintal" in r.text and "09/11/2026" in r.text and "Madanapalli" in r.text
    assert "will not guess" not in r.text


@needs_corpus
def test_with_no_saved_prices_the_farmer_gets_a_captcha_and_the_answer_unlocks_the_prices(parts, monkeypatch):
    from pingfarm.tools import agmarknet, mandi_directory

    monkeypatch.setattr(mandi_directory, "load", lambda: MARKETS)
    monkeypatch.setattr(agmarknet, "new_captcha", lambda client=None: ("key-1", b"PNGDATA"))
    seen = {}

    def fake_fetch(sid, day, answer, key, client=None):
        seen.update(sid=sid, answer=answer, key=key)
        if answer != "AbC123":
            raise agmarknet.CaptchaWrong()
        return {"commodityGroups": [{"commodities": [{"commodityName": "Tomato", "markets": [
            {"marketCenter": "Madanapalli APMC", "data": [{"variety": "Local", "modalPrice": 1900.0, "minimumPrice": 1500.0, "maximumPrice": 2100.0,
                                                          "arrivals": 90.0, "unitOfArrivals": "Metric Tonnes", "unitOfPrice": "Rs./Quintal"}]}]}]}]}
    monkeypatch.setattr(agmarknet, "fetch_report", fake_fetch)
    k = make_kiosk(parts)
    sign_in(k)
    asked = start_sale(k)
    assert asked.photo == b"PNGDATA" and "letters" in asked.text
    wrong = k.handle("pc", "zzzz11")
    assert wrong.photo == b"PNGDATA" and "did not match" in wrong.text
    done = k.handle("pc", "AbC123")
    assert seen == {"sid": 2, "answer": "AbC123", "key": "key-1"}
    assert "Rs 1900 per quintal" in done.text and "Madanapalli" in done.text and done.photo is None
    again = k.handle("pc", "💰 Sell")  # saved for everyone today: no second captcha
    assert again.photo is None


@needs_corpus
def test_skipping_the_captcha_falls_back_to_typed_prices_and_the_nearby_list(parts, monkeypatch):
    from pingfarm.tools import agmarknet, mandi_directory

    monkeypatch.setattr(mandi_directory, "load", lambda: MARKETS)
    monkeypatch.setattr(agmarknet, "new_captcha", lambda client=None: ("key-1", b"PNGDATA"))
    k = make_kiosk(parts)
    sign_in(k)
    assert start_sale(k).photo == b"PNGDATA"
    r = k.handle("pc", "skip")
    assert "Mandis near you" in r.text and "Punganur" in r.text and r.photo is None


@needs_corpus
def test_questions_go_to_the_documents_with_the_weather_added(parts):
    k = make_kiosk(parts)
    sign_in(k)
    r = k.handle("pc", "How do I control leaf curl virus in tomato?")
    assert r.sources and "Next 3 days" in r.text and not r.abstained


@needs_corpus
def test_banned_product_is_refused(parts):
    k = make_kiosk(parts)
    sign_in(k)
    assert "Do not use" in k.handle("pc", "can I spray endosulfan on tomato").text


@needs_corpus
@pytest.mark.parametrize("mine,second,expect", [
    ("tomato__early_blight", "tomato__early_blight", "Both checks agree"),
    ("tomato__early_blight", "tomato__late_blight", "disagree"),
    (None, "potato__late_blight", "possibility"),
    (None, None, "could not tell"),
])
def test_photo_needs_the_two_checks_not_to_disagree(parts, mine, second, expect):
    k = make_kiosk(parts, classifier=FakeLeaf(mine), leaf=second)
    sign_in(k)
    assert expect in k.handle("pc", image=b"jpeg").text


@needs_corpus
def test_no_promise_of_alerts_on_a_shared_computer(parts):
    k = make_kiosk(parts)
    sign_in(k)
    assert "cannot send alerts" in k.handle("pc", "alerts on").text


@needs_corpus
def test_delete_my_data(parts):
    k = make_kiosk(parts)
    sign_in(k)
    assert "deleted" in k.handle("pc", "delete my data").text
    assert k.farmers.names("pc") == {}


@needs_corpus
def test_telegram_gets_the_sticker_then_the_buttons(parts):
    from pingfarm.app import _handle
    from pingfarm.telegram_channel import TelegramClient
    from pingfarm.whatsapp import Incoming

    tg = TelegramClient(token="x", dry_run=True)
    _handle(make_kiosk(parts), tg, Incoming(msg_id="1", sender="pc", kind="text", text="hello"))
    assert tg.stickers == ["hello"] and tg.keyboards == [[[words.NEW_FARMER]]]


def test_bare_numbers_are_read_in_the_order_of_the_example():
    from pingfarm.kiosk.brain import bare_readings

    assert bare_readings("6.8,30,60,28 loamy") == {"ph": 6.8, "moisture_pct": 30, "humidity_pct": 60, "temperature_c": 28}
    assert bare_readings("6.8 30 60 28 5 6 7")["potassium"] == 7
    assert read_by_rules("6.8,30,60,28 loamy").ph == 6.8


@pytest.mark.parametrize("text", ["15", "500, 15, 40", "6.8, 30", "ph 6.8", "I have 6, 30 and 60", "9.5 120 60 28", "1 2 3 4 5 6 7 8"])
def test_bare_numbers_are_not_guessed_when_unclear_or_impossible(text):
    from pingfarm.kiosk.brain import bare_readings

    assert bare_readings(text) == {}


@needs_corpus
def test_when_prices_are_down_the_nearest_mandis_are_listed_and_a_typed_price_gets_its_distance(parts, monkeypatch):
    from pingfarm.tools import mandi_directory

    rows = [{"id": 1, "name": "Madanapalle APMC", "state": "Andhra Pradesh", "district": "Annamayya", "lat": 13.5558, "lon": 78.5014},
            {"id": 2, "name": "Punganur APMC", "state": "Andhra Pradesh", "district": "Chittoor", "lat": 13.3667, "lon": 78.5700},
            {"id": 3, "name": "Pachora APMC", "state": "Maharashtra", "district": "Jalgaon", "lat": 20.6678, "lon": 75.3505}]
    monkeypatch.setattr(mandi_directory, "load", lambda: rows)
    k = make_kiosk(parts)
    sign_in(k)
    for step in ("💰 Sell", "🍅 Tomato", "500 kg", "15"):
        r = k.handle("pc", step)
    assert "will not guess a price" in r.text and "Madanapalle (Annamayya), about" in r.text and "Punganur" in r.text
    assert "Pachora" not in r.text                                      # far away: not "near"
    priced = k.handle("pc", "Punganur 1700 per quintal")                 # no distance typed: taken from the directory
    assert "Punganur" in priced.text and "Rs 1700" in priced.text


@needs_corpus
def test_asking_for_mandis_near_me_lists_them_without_prices(parts, monkeypatch):
    from pingfarm.tools import mandi_directory

    rows = [{"id": 1, "name": "Madanapalle APMC", "state": "Andhra Pradesh", "district": "Annamayya", "lat": 13.5558, "lon": 78.5014}]
    monkeypatch.setattr(mandi_directory, "load", lambda: rows)
    k = make_kiosk(parts)
    sign_in(k)
    r = k.handle("pc", "which mandis are near me?")
    assert "Madanapalle (Annamayya), about" in r.text and "do not know today's prices" in r.text
