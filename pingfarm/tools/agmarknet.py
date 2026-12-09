"""Government mandi prices from Agmarknet 2.0 (agmarknet.gov.in), the ministry's own service, with a captcha a person solves.

How it works, and why it is built this way (found by trying it, 10 December 2026):
  * Every price request needs a captcha: the server gives an image and a key, a person types the letters, and the
    letters plus the key go back with the request. A solved captcha is for ONE request.
  * One request can be "all prices in one state on one day". That report is public data about markets, not about a
    farmer, so it is saved on disk and every farmer in that state uses it until it is old. The captcha is therefore
    needed about once a state a day, not once a farmer.
  * The service answers in under a second. (The older data.gov.in route timed out in every test.)
  * Prices are per quintal (100 kg). The report names a market exactly as the market list (data/mandis.json) does, so a
    market's position is found by its name.

This module only talks to Agmarknet and keeps the cache. It never invents a price: no cached report means "ask".
"""
import base64
import json
import re
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import httpx

from .prices import PriceRecord

BASE = "https://api.agmarknet.gov.in/v1"
UA = {"User-Agent": "PingFarm student project (github.com/Ashritha-Abbabathula/pingfarm)"}
CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "price_cache"
CROPS = ("Tomato", "Potato")
STATE_ALIASES = {"keralam": "kerala", "orissa": "odisha", "uttaranchal": "uttarakhand", "pondicherry": "puducherry"}


class CaptchaWrong(Exception):
    """The letters did not match (or the image expired)."""


class NoData(Exception):
    """The service answered, but has no report for that state and day."""


class ServiceDown(Exception):
    """The service did not answer properly."""


def _slug(name: str) -> str:
    return re.sub(r"[^a-z]+", "_", name.lower()).strip("_")


def _norm(name: str) -> str:
    n = re.sub(r"[^a-z]", "", (name or "").lower())
    return STATE_ALIASES.get(n, n)


def request_day(today: date) -> date:
    """Yesterday: today's report may still be filling in."""
    return today - timedelta(days=1)


# ------------------------------------------------------------------ the service
def state_id(name: str, client: httpx.Client | None = None) -> int | None:
    """Agmarknet's number for a state name ('Keralam' and 'Kerala' both work). The state list is saved for a week."""
    path = CACHE_DIR / "states.json"  # looked up at call time so tests can point it elsewhere
    table = None
    if path.exists() and time.time() - path.stat().st_mtime < 7 * 86400:
        table = json.loads(path.read_text(encoding="utf-8"))
    if table is None:
        own = client is None
        client = client or httpx.Client(timeout=20, headers=UA)
        try:
            rows = client.get(f"{BASE}/daily-price-arrival/filters").raise_for_status().json()["data"]["state_data"]
        except Exception as e:
            raise ServiceDown(type(e).__name__) from e
        finally:
            if own:
                client.close()
        table = {_norm(r["state_name"]): r["state_id"] for r in rows if r["state_id"] < 100000}
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(table), encoding="utf-8")
    return table.get(_norm(name))


def new_captcha(client: httpx.Client | None = None) -> tuple[str, bytes]:
    """(key, PNG bytes). The image is good for about five minutes."""
    own = client is None
    client = client or httpx.Client(timeout=20, headers=UA)
    try:
        j = client.post(f"{BASE}/captcha/generator").raise_for_status().json()
        return j["captcha_key"], base64.b64decode(j["captcha_image"].split(",")[-1])
    except Exception as e:
        raise ServiceDown(type(e).__name__) from e
    finally:
        if own:
            client.close()


def fetch_report(sid: int, day: date, answer: str, key: str, client: httpx.Client | None = None) -> dict:
    """One state, one day, every commodity and market. Raises CaptchaWrong, NoData or ServiceDown."""
    own = client is None
    client = client or httpx.Client(timeout=30, headers=UA)
    try:
        r = client.get(f"{BASE}/prices-and-arrivals/commodity-market/daily-report-state",
                       params={"date": day.isoformat(), "state": sid, "includeExcel": "false", "captcha": answer.strip(), "captcha_key": key})
    except Exception as e:
        raise ServiceDown(type(e).__name__) from e
    finally:
        if own:
            client.close()
    text = r.text.lower()
    if r.status_code == 400 and "captcha" in text:
        raise CaptchaWrong()
    if r.status_code == 404 or "no data" in text:
        raise NoData()
    if r.status_code != 200:
        raise ServiceDown(f"HTTP {r.status_code}")
    try:
        j = r.json()
    except ValueError as e:
        raise ServiceDown("not JSON") from e
    if not j.get("success"):
        raise NoData()
    return j


# ------------------------------------------------------------------ reading and keeping the report
def parse(raw: dict, crops=CROPS) -> list[dict]:
    """Only the crops this bot is about, one row per market and variety, prices per quintal."""
    out = []
    for group in raw.get("commodityGroups", []):
        for c in group.get("commodities", []):
            if c.get("commodityName") not in crops:
                continue
            for m in c.get("markets", []):
                for d in m.get("data", []):
                    if (d.get("unitOfPrice") or "").lower().replace(" ", "") not in ("rs./quintal", "rs/quintal"):
                        continue  # never mix units
                    out.append({"market": m["marketCenter"].strip(), "commodity": c["commodityName"], "variety": d.get("variety"),
                                "modal": d["modalPrice"], "min": d["minimumPrice"], "max": d["maximumPrice"],
                                "arrivals": d.get("arrivals"), "arrivals_unit": d.get("unitOfArrivals")})
    return out


def save(state: str, day: date, records: list[dict], directory: Path | None = None) -> None:
    directory = directory or CACHE_DIR
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{_slug(state)}.json").write_text(
        json.dumps({"day": day.isoformat(), "saved": datetime.now().isoformat(timespec="seconds"), "records": records}), encoding="utf-8")


def load(state: str, directory: Path | None = None) -> tuple[date, list[dict]] | None:
    directory = directory or CACHE_DIR
    path = directory / f"{_slug(state)}.json"
    if not path.exists():
        return None
    j = json.loads(path.read_text(encoding="utf-8"))
    return date.fromisoformat(j["day"]), j["records"]


def fresh_records(state: str, crop: str, today: date, max_age_days: int = 4, directory: Path | None = None) -> list[PriceRecord] | None:
    """The crop's saved prices for a state, or None when there is nothing recent (then a captcha is needed). One row per market."""
    hit = load(state, directory)
    if hit is None or (today - hit[0]).days > max_age_days:
        return None
    day, rows = hit
    best: dict[str, dict] = {}
    for r in rows:
        if r["commodity"].lower() == crop.lower() and (r["market"] not in best or (r["arrivals"] or 0) > (best[r["market"]]["arrivals"] or 0)):
            best[r["market"]] = r  # several varieties: the one with the most arrivals tells the most
    shown = day.strftime("%d/%m/%Y")
    return [PriceRecord(r["market"], "", state, r["commodity"], shown, r["modal"], r["min"], r["max"]) for r in best.values()]
