"""Which crop fits this soil and this weather? Plain checks against published growing conditions, shown to the farmer.

Not machine learning on purpose: there is no real record linking test-kit readings to how well tomato or potato then
did, so a trained "crop picker" would only be inventing. (The part that IS learned is soil moisture, tools/moisture.py.)

To add a crop: add one entry to CROPS with its source pages in the knowledge base.
"""
from dataclasses import dataclass

from ..tools.suitability import SOIL_NOTES
from ..tools.weather import DayForecast

CROPS = {
    "tomato": {
        "emoji": "🍅",
        "ph": (6.5, 7.5),                 # TNAU tomato soil page
        "temp": (18, 27),                 # Vikaspedia (Hindi) tomato page: best average temperature
        "months": (5, 6, 11, 12),         # TNAU: sowing May-June and November-December
        "season": "sow in May-June or November-December",
        "water": "Water on the 3rd day after planting, then about once a week.",
        "source": {"title": "TNAU: tomato soil and season", "url": "https://agritech.tnau.ac.in", "doc_id": "tnau_tomato_soil"},
    },
    "potato": {
        "emoji": "🥔",
        "ph": (4.8, 5.4),                 # TNAU potato page
        "temp": (10, 25),                 # TNAU says "cool weather" without a number; the 25 C limit is our own reading of it
        "months": (10, 11),               # TNAU: plains planting October-November (hills differ)
        "season": "plant in October-November on the plains",
        "water": "Water 10 days after planting, then once a week.",
        "source": {"title": "TNAU: potato cultivation", "url": "https://agritech.tnau.ac.in", "doc_id": "tnau_potato_cultivation"},
    },
}
MONTHS = "January February March April May June July August September October November December".split()


@dataclass
class Check:
    ok: bool | None      # None: we could not check this
    line: str


def check_crop(name: str, ph: float | None, avg_temp: float | None, month: int) -> dict[str, Check]:
    crop = CROPS[name]
    low, high = crop["ph"]
    if ph is None:
        ph_check = Check(None, f"pH not given (it likes {low}-{high})")
    else:
        ph_check = Check(low <= ph <= high, f"pH {ph:g} (it likes {low}-{high})")
    t_low, t_high = crop["temp"]
    if avg_temp is None:
        temp_check = Check(None, f"weather unknown (it likes about {t_low}-{t_high} C)")
    else:
        temp_check = Check(t_low <= avg_temp <= t_high, f"next days average {avg_temp:.0f} C (it likes about {t_low}-{t_high} C)")
    season_check = Check(month in crop["months"], f"it is {MONTHS[month - 1]}; {crop['season']}")
    return {"ph": ph_check, "temperature": temp_check, "season": season_check}


def advise(ph: float | None, soil_type: str | None, forecast: list[DayForecast], month: int) -> tuple[str, str | None, list[dict]]:
    """(text for the farmer, the crop that fits best or None, sources)."""
    avg_temp = sum((d.t_max + d.t_min) / 2 for d in forecast) / len(forecast) if forecast else None
    results = {name: check_crop(name, ph, avg_temp, month) for name in CROPS}
    lines = ["🌱 Your soil and this week's weather:"]
    for name, checks in results.items():
        lines.append(f"\n{CROPS[name]['emoji']} {name.title()}")
        lines += [f"{'✅' if c.ok else '❔' if c.ok is None else '❌'} {c.line}" for c in checks.values()]

    score = {name: sum(1 for c in checks.values() if c.ok) for name, checks in results.items()}
    ranked = sorted(score, key=score.get, reverse=True)
    best, second = ranked[0], ranked[1]
    if ph is None and avg_temp is None:  # the month alone is not enough to choose a crop
        best = None
        lines.append("\n👉 I cannot choose yet. Tell me your pH reading and your village.")
    elif score[best] == 0:
        best = None
        lines.append("\n👉 Neither fits well now. I would not plant either today.")
    elif score[best] == score[second]:
        best = None
        lines.append("\n👉 Both fit about equally. Choose by water, seed cost and market price.")
    else:
        lines.append(f"\n👉 {best.title()} fits better right now.")
        failed = [k for k, c in results[best].items() if c.ok is False]
        if "ph" in failed:
            lines.append("⚠️ But your pH is outside its range. Show your reading to the Krishi Vigyan Kendra before planting.")
        if "temperature" in failed:
            lines.append("⚠️ But the temperature is not in its comfortable range this week.")
        if "season" in failed:
            lines.append("⚠️ But this is not the usual planting month.")
    if soil_type in SOIL_NOTES:
        lines.append(f"\n🟫 {SOIL_NOTES[soil_type][1]}")
    return "\n".join(lines), best, [CROPS[n]["source"] for n in CROPS]
