"""Second pass for data/mandis.json: place the markets the first geocoder could not, using OpenStreetMap's search.

Run after build_mandi_directory.py. It asks Nominatim (one request a second, as its rules require) for
"<town>, <district>, <state>, India", accepts only a result that lies inside the right state, and writes the file back
every 100 markets so it can be stopped and resumed. About 25 minutes for 1,500 markets.
"""
import json
import math
import re
import sys
import time
from pathlib import Path

import httpx

PATH = Path(__file__).resolve().parent.parent / "data" / "mandis.json"
URL = "https://nominatim.openstreetmap.org/search"
UA = {"User-Agent": "PingFarm student project (github.com/Ashritha-Abbabathula/pingfarm)"}
PRIORITY = ("Andhra Pradesh", "Telangana", "Tamil Nadu", "Karnataka")  # re-checked even when the first geocoder placed them
ALIASES = {"keralam": "kerala", "odisha": "orissa", "uttarakhand": "uttaranchal", "puducherry": "pondicherry"}


def town(name: str) -> str:
    n = re.sub(r"\(.*?\)|H/Q|\bSub[- ]?yard of\b.*", " ", name, flags=re.I)
    n = re.sub(r"\b(APMC|AMC|Market|Mandi|Yard|Krishi|Upaj|Samiti|Main|Regulated)\b", " ", n, flags=re.I)
    return re.sub(r"\s+", " ", n).strip(" -.,/")


def norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", (s or "").lower())


def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def drop_outliers(rows: list[dict], max_km: float = 80) -> int:
    """A market far from the middle of its own district was probably matched to a same-named village elsewhere: unplace it."""
    by: dict[tuple, list[dict]] = {}
    for r in rows:
        if r.get("lat") is not None:
            by.setdefault((r["state"], r["district"]), []).append(r)
    dropped = 0
    for group in by.values():
        if len(group) < 3:
            continue
        mid_lat = sorted(r["lat"] for r in group)[len(group) // 2]
        mid_lon = sorted(r["lon"] for r in group)[len(group) // 2]
        for r in group:
            if _haversine_km(mid_lat, mid_lon, r["lat"], r["lon"]) > max_km and not r.get("tried_osm"):
                r["lat"] = r["lon"] = None
                r["matched"] = None
                dropped += 1
    return dropped


def main() -> None:
    rows = json.loads(PATH.read_text(encoding="utf-8"))
    print(f"unplaced {drop_outliers(rows)} markets that sit far from the rest of their district", flush=True)
    todo = [r for r in rows if not r.get("tried_osm") and (r.get("lat") is None or r["state"] in PRIORITY)]
    todo.sort(key=lambda r: PRIORITY.index(r["state"]) if r["state"] in PRIORITY else len(PRIORITY))  # the home states first
    print(f"{len(todo)} markets to look up", flush=True)
    client = httpx.Client(timeout=25, headers=UA)
    got = 0
    for i, r in enumerate(todo, 1):
        want = {norm(r["state"]), norm(ALIASES.get(r["state"].lower(), r["state"]))}
        pick = None
        for q in dict.fromkeys([f"{town(r['name'])}, {r['district']}, {r['state']}, India", f"{town(r['name'])}, {r['state']}, India"]):
            try:
                res = client.get(URL, params={"q": q, "format": "json", "countrycodes": "in", "limit": 3, "addressdetails": 1}).json()
            except Exception:
                time.sleep(3)
                continue
            time.sleep(1.1)
            pick = next((x for x in res if norm(x.get("address", {}).get("state")) in want), None)
            if pick:
                break
        r["tried_osm"] = True
        if pick:
            r["lat"], r["lon"], r["matched"] = round(float(pick["lat"]), 4), round(float(pick["lon"]), 4), "osm:" + pick["display_name"][:60]
            got += 1
        if i % 100 == 0:
            PATH.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            print(f"{i}/{len(todo)} tried, {got} placed", flush=True)
    PATH.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    placed = sum(1 for r in rows if r.get("lat") is not None)
    print(f"done: {got} newly placed; {placed} of {len(rows)} placed in all ({placed / len(rows):.0%})")


if __name__ == "__main__":
    sys.exit(main())
