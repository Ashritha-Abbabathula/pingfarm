"""Check the soil moisture model against REAL probes in a tomato field.

    python scripts/check_soil_model_on_sensors.py

Data: Belli et al., "IoT-based Dataset of a Tomato Cultivation Under Different Irrigation Regimes" (Parma, Italy,
summer 2023), Mendeley Data, doi 10.17632/35wh56287y.2, CC BY 4.0. Put the unzipped CSV files anywhere under
data/soil/mendeley_parma/. Rain and wind for those days come from the same free Open-Meteo archive.

Two questions, 3 days ahead:
  1. the model the bot uses (trained on Indian archive records, knows nothing of irrigation): how close is it to probes?
  2. a model trained on the probes themselves, which is also told how much water was applied: does it do better?
Both are compared with the laziest method there is: "it will stay as it is today". Writes results/soil_sensor_check.json
"""
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pingfarm.tools.moisture import DAILY_VARS, DAYS_AHEAD, MoistureModel, features, parse_days  # noqa: E402

FOLDER = ROOT / "data" / "soil" / "mendeley_parma"
LAT, LON = 44.80787, 10.27467


def read(name: str) -> pd.DataFrame:
    path = next(FOLDER.rglob(name))
    df = pd.read_csv(path)
    for column in ("ts_generation", "humidity", "temperature", "current_volume", "line"):
        if column in df:
            df[column] = pd.to_numeric(df[column], errors="coerce")  # a few cells say NULL or repeat the header
    df = df.dropna(subset=["ts_generation"])
    df["date"] = pd.to_datetime(df["ts_generation"], unit="ms", utc=True).dt.tz_convert("Europe/Rome").dt.strftime("%Y-%m-%d")
    return df


def weather(start: str, end: str):
    cache = FOLDER / "parma_weather.json"
    if not cache.exists():
        r = httpx.get("https://archive-api.open-meteo.com/v1/archive", timeout=60,
                      params={"latitude": LAT, "longitude": LON, "start_date": start, "end_date": end,
                              "timezone": "Europe/Rome", "daily": DAILY_VARS})
        r.raise_for_status()
        cache.write_text(json.dumps(r.json()["daily"]))
    return parse_days(json.loads(cache.read_text()))


def main():
    soil, air, meter = read("stuard_soil_data.csv"), read("stuard_environmental_data.csv"), read("stuard_water_meter_data.csv")
    moisture = soil.groupby(["line", "date"])["humidity"].mean() / 100          # probe at 20 cm, % -> fraction
    air_day = air.groupby("date")[["humidity", "temperature"]].mean()
    # the meter is a running total: what was applied in a day is how far it moved (a reset would show as negative)
    total = meter.sort_values("ts_generation").groupby(["line", "date"])["current_volume"].max()
    water = total.groupby(level="line").diff().clip(lower=0)
    days = weather(min(moisture.index.get_level_values("date")), max(moisture.index.get_level_values("date")))
    index = {d.date: i for i, d in enumerate(days)}
    model = MoistureModel.load()

    rows = []
    for (line, day), now in moisture.items():
        i = index.get(day)
        if i is None or i < 3 or i + DAYS_AHEAD >= len(days) or day not in air_day.index:
            continue
        later = moisture.get((line, days[i + DAYS_AHEAD].date))
        if later is None:
            continue
        ahead = [days[i + k].date for k in range(1, DAYS_AHEAD + 1)]
        applied = [water.get((line, d), np.nan) for d in ahead]
        if np.isnan(applied).any():
            continue
        x = features(days, i, float(now), float(air_day.loc[day, "humidity"]), float(air_day.loc[day, "temperature"]))
        rows.append((line, day, float(now), float(later - now), x, float(sum(applied))))
    if not rows:
        raise SystemExit("no complete 3-day windows in the sensor files")

    line = np.array([r[0] for r in rows])
    date = np.array([r[1] for r in rows])
    y = np.array([r[3] for r in rows])
    X = np.array([r[4] for r in rows])
    with_water = np.column_stack([X, [r[5] for r in rows]])
    cut = sorted(set(date))[int(len(set(date)) * 0.65)]  # first two thirds of the season to learn, the rest to test
    train, test = date < cut, date >= cut

    def mae(pred, true):
        return round(float(np.mean(np.abs(pred - true))), 4)

    report = {"source": "doi 10.17632/35wh56287y.2 (CC BY 4.0), 1 field, 3 irrigation lines, summer 2023",
              "three_day_windows": len(rows), "days_covered": len(set(date)),
              "bot_model_on_all_probe_windows": {"mae_model": mae(model.model.predict(X), y) if model else None,
                                                "mae_no_change": mae(np.zeros_like(y), y)},
              "trained_on_probes_tested_on_later_weeks": {"train_windows": int(train.sum()), "test_windows": int(test.sum())}}
    block = report["trained_on_probes_tested_on_later_weeks"]
    for name, data in (("mae_without_water_amount", X), ("mae_with_water_amount", with_water)):
        mean, std = data[train].mean(0), data[train].std(0) + 1e-9
        fit = Ridge(alpha=3.0).fit((data[train] - mean) / std, y[train])
        block[name] = mae(fit.predict((data[test] - mean) / std), y[test])
    block["mae_no_change"] = mae(np.zeros(int(test.sum())), y[test])
    block["mae_bot_model"] = mae(model.model.predict(X[test]), y[test]) if model else None
    report["lines"] = sorted(int(v) for v in set(line))
    (ROOT / "results" / "soil_sensor_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
