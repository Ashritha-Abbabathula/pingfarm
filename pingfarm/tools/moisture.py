"""Soil moisture three days from now, from a small model trained on real soil and weather records.

What it learns:  how much the top 7 cm of soil gains or loses over three days, given today's moisture and the weather.
Trained on:      Open-Meteo's historical archive for farming places in India (scripts/train_soil_model.py).
Honest limits:   the archive is a weather re-analysis (a physics model fed with observations), not sensors in a field,
                 and it knows nothing about irrigation. So the answer is "what the weather alone will do to your soil".

The same `features()` function is used to train and to predict, so the two can never drift apart.
"""
from dataclasses import dataclass
from datetime import date
from math import cos, pi, sin
from pathlib import Path

import httpx

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "soil_moisture.joblib"
DAYS_AHEAD = 3
DAILY_VARS = "precipitation_sum,temperature_2m_mean,relative_humidity_2m_mean,wind_speed_10m_max,et0_fao_evapotranspiration"
FORECAST = "https://api.open-meteo.com/v1/forecast"

FEATURES = ["moisture_today", "humidity_today", "temp_today", "rain_past_3d", "rain_day_1", "rain_next_3d",
            "temp_next_3d", "humidity_next_3d", "wind_next_3d", "evaporation_next_3d", "season_sin", "season_cos"]


@dataclass
class Day:
    date: str
    rain: float         # mm
    temp: float         # mean, C
    humidity: float     # mean relative humidity, %
    wind: float         # max, km/h
    evaporation: float  # FAO reference evapotranspiration, mm
    moisture: float | None = None  # top 7 cm, m3 of water per m3 of soil


def features(days: list[Day], i: int, moisture: float, humidity: float | None = None, temp: float | None = None) -> list[float]:
    """Row for day i: needs days i-3..i-1 (rain already fallen) and i+1..i+3 (forecast)."""
    today, past, ahead = days[i], days[i - 3:i], days[i + 1:i + 1 + DAYS_AHEAD]
    angle = 2 * pi * date.fromisoformat(today.date).timetuple().tm_yday / 365.25
    n = len(ahead)
    return [moisture,
            today.humidity if humidity is None else humidity,
            today.temp if temp is None else temp,
            sum(d.rain for d in past), ahead[0].rain, sum(d.rain for d in ahead),
            sum(d.temp for d in ahead) / n, sum(d.humidity for d in ahead) / n, max(d.wind for d in ahead),
            sum(d.evaporation for d in ahead), sin(angle), cos(angle)]


def parse_days(daily: dict, moisture: list | None = None) -> list[Day]:
    out = []
    for i, d in enumerate(daily["time"]):
        values = [daily[v][i] for v in DAILY_VARS.split(",")]
        if any(v is None for v in values):
            continue  # skip an incomplete day rather than guess
        out.append(Day(d, *map(float, values), moisture=None if moisture is None else moisture[i]))
    return out


def fetch_window(lat: float, lon: float, client: httpx.Client | None = None) -> tuple[list[Day], float | None]:
    """(days from 3 days ago to a few days ahead, the service's estimate of today's soil moisture)."""
    own = client is None
    client = client or httpx.Client(timeout=20)
    base = {"latitude": lat, "longitude": lon, "past_days": 3, "forecast_days": 5, "timezone": "auto"}
    try:
        daily = client.get(FORECAST, params={**base, "daily": DAILY_VARS}).raise_for_status().json()["daily"]
        try:
            hourly = client.get(FORECAST, params={**base, "hourly": "soil_moisture_0_to_7cm", "models": "ecmwf_ifs025"}
                                ).raise_for_status().json()["hourly"]
        except Exception:
            hourly = None
    finally:
        if own:
            client.close()
    days = parse_days(daily)
    now = None
    if hourly and len(days) > 3:
        values = [v for t, v in zip(hourly["time"], hourly["soil_moisture_0_to_7cm"]) if t.startswith(days[3].date) and v is not None]
        now = sum(values) / len(values) if values else None
    return days, now


@dataclass
class MoistureForecast:
    today: float                 # m3/m3
    in_3_days: float             # m3/m3
    usual_error: float           # mean absolute error on data the model never saw
    level: str                   # "dry" | "middle" | "wet", compared with the records the model learned from
    rain_next_3d: float          # mm
    wind_max: float              # km/h
    rain_days: list[str]
    from_kit: bool               # was today's moisture measured by the farmer?


class MoistureModel:
    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.mae = float(bundle["mae"])
        self.dry_below, self.wet_above = bundle["tertiles"]

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "MoistureModel | None":
        if not Path(path).exists():
            return None
        import joblib

        return cls(joblib.load(path))

    def predict(self, days: list[Day], moisture_now: float | None, kit_moisture_pct: float | None = None,
                humidity: float | None = None, temp: float | None = None) -> MoistureForecast | None:
        """`days` starts 3 days ago, so days[3] is today. The farmer's own reading wins over the service's estimate."""
        from_kit = kit_moisture_pct is not None and 0 < kit_moisture_pct <= 60  # wetter than 60% is not a soil reading
        moisture = kit_moisture_pct / 100 if from_kit else moisture_now
        if moisture is None or len(days) < 4 + DAYS_AHEAD:
            return None
        change = float(self.model.predict([features(days, 3, moisture, humidity, temp)])[0])
        after = min(max(moisture + change, 0.0), 0.6)
        ahead = days[4:4 + DAYS_AHEAD]
        level = "dry" if after < self.dry_below else "wet" if after > self.wet_above else "middle"
        return MoistureForecast(moisture, after, self.mae, level, sum(d.rain for d in ahead), max(d.wind for d in ahead),
                                [d.date for d in ahead if d.rain >= 2.0], from_kit)
