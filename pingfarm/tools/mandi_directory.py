"""The mandis near a farmer, from a list that ships with the bot (data/mandis.json). No network needed.

What this is and is not (say it plainly):
  * It is the government's own list of markets (Agmarknet 2.0), each placed on the map by its TOWN name. So a distance
    is "about" and in a straight line, not by road.
  * It says WHERE the mandis are. It says nothing about prices: those come from the farmer or, when it works, the
    price service. A mandi with no map position is never shown as "near".
"""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent.parent / "data" / "mandis.json"


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def short_name(name: str) -> str:
    """'Madanapalle APMC (Annamayya)' -> 'Madanapalle'."""
    n = re.sub(r"\(.*?\)", " ", name)
    n = re.sub(r"\b(APMC|Market|Mandi|Yard|Krishi|Upaj|Samiti)\b", " ", n, flags=re.I)
    return re.sub(r"\s+", " ", n).strip(" -.,/")


@lru_cache(maxsize=1)
def load(path: Path = PATH) -> list[dict]:
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [r for r in rows if r.get("lat") is not None]


def nearest(lat: float, lon: float, k: int = 5, max_km: float = 150, rows: list[dict] | None = None) -> list[dict]:
    """The k closest placed mandis within max_km, nearest first, one per town name."""
    rows = load() if rows is None else rows
    out, seen = [], set()
    for r in sorted(rows, key=lambda r: _haversine_km(lat, lon, r["lat"], r["lon"])):
        km = _haversine_km(lat, lon, r["lat"], r["lon"])
        if km > max_km:
            break
        key = (short_name(r["name"]).lower(), r["district"])
        if key in seen:
            continue
        seen.add(key)
        out.append({**r, "short": short_name(r["name"]), "km": round(km)})
        if len(out) == k:
            break
    return out


def find(name: str, lat: float | None = None, lon: float | None = None, rows: list[dict] | None = None) -> dict | None:
    """A mandi by the name a farmer types. If several share it, the one nearest the farmer."""
    want = re.sub(r"[^a-z]", "", name.lower())
    if not want:
        return None
    rows = load() if rows is None else rows
    hits = [r for r in rows if re.sub(r"[^a-z]", "", short_name(r["name"]).lower()) == want]
    if not hits:
        return None
    if lat is not None and lon is not None:
        hits.sort(key=lambda r: _haversine_km(lat, lon, r["lat"], r["lon"]))
    best = hits[0]
    km = round(_haversine_km(lat, lon, best["lat"], best["lon"])) if lat is not None and lon is not None else None
    return {**best, "short": short_name(best["name"]), "km": km}


def describe(rows: list[dict]) -> str:
    return "\n".join(f"• {r['short']} ({r['district']}), about {r['km']} km" for r in rows)


def _by_exact_name() -> dict[str, dict]:
    return {r["name"].strip(): r for r in load()}


def position_of(market_name: str) -> tuple[float, float] | None:
    """Where a market is, by the exact name Agmarknet's price report uses for it. None if we could not place it."""
    r = _by_exact_name().get(market_name.strip())
    return (r["lat"], r["lon"]) if r else None
