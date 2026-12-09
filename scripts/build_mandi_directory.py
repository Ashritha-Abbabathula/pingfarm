"""Build data/mandis.json: every government mandi (Agmarknet 2.0 list) with a map position, once, offline.

Why: finding "the mandis near me" must not need the network at run time (the price service is slow and the geocoder
is rate limited). Run this once; it takes about 15 minutes and can be resumed (it keeps a partial file).

Positions come from the free Open-Meteo geocoder, looked up by the town name inside the market's state and, when it
helps, its district. A position is the TOWN, not the yard itself, so distances are "about". Markets the geocoder cannot
place are kept without a position and are never shown as "near".
"""
import json
import re
import sys
import time
from pathlib import Path

import httpx

OUT = Path(__file__).resolve().parent.parent / "data" / "mandis.json"
FILTERS = "https://api.agmarknet.gov.in/v1/daily-price-arrival/filters"
GEOCODE = "https://geocoding-api.open-meteo.com/v1/search"
UA = {"User-Agent": "PingFarm student project (github.com/Ashritha-Abbabathula/pingfarm)"}
STATE_ALIASES = {"keralam": "kerala", "odisha": "orissa", "uttarakhand": "uttaranchal", "puducherry": "pondicherry"}


def clean(name: str) -> str:
    n = re.sub(r"\(.*?\)", " ", name)
    n = re.sub(r"\b(APMC|Market|Mandi|Yard|Krishi|Upaj|Samiti|Sub|Main|Regulated|Agricultural|Produce)\b", " ", n, flags=re.I)
    return re.sub(r"\s+", " ", n).strip(" -.,/")


def norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", (s or "").lower())


def main() -> None:
    f = httpx.get(FILTERS, headers=UA, timeout=60).json()["data"]
    states = {s["state_id"]: s["state_name"] for s in f["state_data"] if s["state_id"] < 100000}
    dists = {d["id"]: d["district_name"] for d in f["district_data"]}
    done = {m["id"]: m for m in json.loads(OUT.read_text(encoding="utf-8"))} if OUT.exists() else {}
    client = httpx.Client(timeout=20, headers=UA)
    rows = [m for m in f["market_data"] if m["state_id"] in states]
    t0, placed = time.time(), 0
    for i, m in enumerate(rows, 1):
        if m["id"] in done:
            continue
        st, dist, nm = states[m["state_id"]], dists.get(m["district_id"], ""), clean(m["mkt_name"])
        pick = None
        for query in dict.fromkeys([nm, f"{nm} {dist}".strip(), nm.split()[0] if nm else ""]):
            if not query:
                continue
            try:
                res = client.get(GEOCODE, params={"name": query, "count": 10, "country": "IN", "language": "en"}).json().get("results") or []
            except Exception:
                time.sleep(2)
                continue
            want = {norm(st), norm(STATE_ALIASES.get(st.lower(), st))}
            inside = [r for r in res if norm(r.get("admin1")) in want or any(w and w in norm(r.get("admin1")) for w in want)]
            same_dist = [r for r in inside if norm(dist) and norm(dist)[:6] in norm(r.get("admin2"))]
            pick = (same_dist or inside or [None])[0]
            time.sleep(0.12)
            if pick:
                break
        done[m["id"]] = {"id": m["id"], "name": m["mkt_name"].strip(), "state": st, "district": dist,
                         "lat": round(pick["latitude"], 4) if pick else None, "lon": round(pick["longitude"], 4) if pick else None,
                         "matched": pick["name"] if pick else None}
        placed += bool(pick)
        if i % 200 == 0:
            OUT.parent.mkdir(exist_ok=True)
            OUT.write_text(json.dumps(list(done.values()), ensure_ascii=False), encoding="utf-8")
            print(f"{i}/{len(rows)} markets, {placed} placed this run, {time.time() - t0:.0f}s", flush=True)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(list(done.values()), ensure_ascii=False), encoding="utf-8")
    ok = sum(1 for m in done.values() if m["lat"] is not None)
    print(f"done: {len(done)} markets, {ok} placed ({ok / len(done):.0%})")


if __name__ == "__main__":
    sys.exit(main())
