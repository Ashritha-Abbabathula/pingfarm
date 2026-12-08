"""Train the soil moisture model and measure it honestly.

    python scripts/train_soil_model.py

Gets daily records (free, no key) from Open-Meteo's archive for farming places in India, saves them in data/soil/ so
the next run does not ask again, trains, and writes:
    models/soil_moisture.joblib     the model the bot loads
    results/soil_model.json         how good it is, next to two simple methods it has to beat

Two tests, both on data the model never saw:  later years (2024-2025), and whole places left out of training.
Weather data by Open-Meteo.com (CC BY 4.0).
"""
import json
import sys
import time
from pathlib import Path

import httpx
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pingfarm.tools.moisture import DAILY_VARS, DAYS_AHEAD, FEATURES, MODEL_PATH, features, parse_days  # noqa: E402

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
START, END, TEST_FROM = "2018-01-01", "2025-12-31", "2024-01-01"
PLACES = {  # public town coordinates in tomato / potato areas
    "Madanapalle": (13.55, 78.50), "Anantapur": (14.68, 77.60), "Warangal": (17.98, 79.60), "Siddipet": (18.10, 78.85),
    "Guntur": (16.30, 80.44), "Krishnagiri": (12.52, 78.21), "Coimbatore": (11.02, 76.96), "Dindigul": (10.37, 77.98),
    "Kolar": (13.14, 78.13), "Nashik": (20.00, 73.79), "Pune": (18.52, 73.86), "Agra": (27.18, 78.01),
    "Hooghly": (22.90, 88.39), "Jalandhar": (31.33, 75.58), "Indore": (22.72, 75.86),
}
HELD_OUT = ["Siddipet", "Dindigul", "Indore"]  # never used for training


def get_place(name: str, lat: float, lon: float, folder: Path) -> dict:
    path = folder / f"{name.lower()}.json"
    if path.exists():
        return json.loads(path.read_text())
    params = {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END, "timezone": "auto",
              "daily": "soil_moisture_0_to_7cm_mean," + DAILY_VARS}
    for attempt in range(4):
        r = httpx.get(ARCHIVE, params=params, timeout=90)
        if r.status_code != 429:
            break
        print(f"  {name}: the service asks us to wait", flush=True)
        time.sleep(65)
    r.raise_for_status()
    data = r.json()["daily"]
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    time.sleep(3)  # be gentle with a free service
    return data


def rows_for(data: dict):
    days = parse_days(data, data["soil_moisture_0_to_7cm_mean"])
    X, y, when = [], [], []
    for i in range(3, len(days) - DAYS_AHEAD):
        now, later = days[i].moisture, days[i + DAYS_AHEAD].moisture
        if now is None or later is None:
            continue
        X.append(features(days, i, now))
        y.append(later - now)
        when.append(days[i].date)
    return np.array(X), np.array(y), np.array(when)


def mae(pred, true) -> float:
    return float(np.mean(np.abs(pred - true)))


def main():
    folder = ROOT / "data" / "soil"
    train_X, train_y, later_X, later_y, new_X, new_y, levels = [], [], [], [], [], [], []
    for name, (lat, lon) in PLACES.items():
        X, y, when = rows_for(get_place(name, lat, lon, folder))
        print(f"{name:12s} {len(y)} days", flush=True)
        if name in HELD_OUT:
            new_X.append(X), new_y.append(y)
            continue
        past = when < TEST_FROM
        train_X.append(X[past]), train_y.append(y[past]), later_X.append(X[~past]), later_y.append(y[~past])
        levels.append(X[past, 0])
    train_X, train_y = np.vstack(train_X), np.concatenate(train_y)
    tests = {"later_years_2024_2025": (np.vstack(later_X), np.concatenate(later_y)),
             "places_never_seen": (np.vstack(new_X), np.concatenate(new_y))}

    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
                                          random_state=0).fit(train_X, train_y)
    linear = LinearRegression().fit(train_X, train_y)

    report = {"target": "change in top-7cm soil moisture over 3 days (m3/m3)", "train_rows": int(len(train_y)),
              "places_trained": len(PLACES) - len(HELD_OUT), "places_held_out": HELD_OUT, "features": FEATURES,
              "note": "labels are Open-Meteo re-analysis, not field sensors; weather after 'today' is the real weather, "
                      "so errors with a forecast will be larger", "tests": {}}
    for label, (X, y) in tests.items():
        pred = model.predict(X)
        now, after = X[:, 0], X[:, 0] + y
        dry = float(np.quantile(np.concatenate(levels), 1 / 3))
        report["tests"][label] = {
            "rows": int(len(y)),
            "mae_model": round(mae(pred, y), 4),
            "mae_linear_regression": round(mae(linear.predict(X), y), 4),
            "mae_no_change": round(mae(np.zeros_like(y), y), 4),
            "within_0.03_model": round(float(np.mean(np.abs(pred - y) <= 0.03)), 3),
            "dry_in_3_days_right_model": round(float(np.mean((now + pred < dry) == (after < dry))), 3),
            "dry_in_3_days_right_no_change": round(float(np.mean((now < dry) == (after < dry))), 3),
        }
    every = np.concatenate(levels)
    tertiles = (float(np.quantile(every, 1 / 3)), float(np.quantile(every, 2 / 3)))
    report["dry_below"], report["wet_above"] = round(tertiles[0], 3), round(tertiles[1], 3)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "mae": report["tests"]["places_never_seen"]["mae_model"], "tertiles": tertiles},
                MODEL_PATH, compress=3)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "soil_model.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"model file: {MODEL_PATH.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
