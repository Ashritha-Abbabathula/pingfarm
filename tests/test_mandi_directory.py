"""Mandis near a farmer: the list is the government's, positions are by town, no network is used."""
from pingfarm.tools import mandi_directory as md

ROWS = [
    {"id": 1, "name": "Madanapalle APMC", "state": "Andhra Pradesh", "district": "Annamayya", "lat": 13.5558, "lon": 78.5014},
    {"id": 2, "name": "Punganur APMC", "state": "Andhra Pradesh", "district": "Chittoor", "lat": 13.3667, "lon": 78.5700},
    {"id": 3, "name": "Chittoor APMC", "state": "Andhra Pradesh", "district": "Chittoor", "lat": 13.2172, "lon": 79.1003},
    {"id": 4, "name": "Pachora (Bhadgaon) APMC", "state": "Maharashtra", "district": "Jalgaon", "lat": 20.6678, "lon": 75.3505},
    {"id": 5, "name": "Madanapalle Yard", "state": "Andhra Pradesh", "district": "Annamayya", "lat": 13.5558, "lon": 78.5014},
]


def test_short_name_drops_the_market_words():
    assert md.short_name("Madanapalle APMC") == "Madanapalle"
    assert md.short_name("Pachora (Bhadgaon) APMC") == "Pachora"


def test_nearest_is_ordered_and_limited_by_distance():
    out = md.nearest(13.60, 78.45, k=5, max_km=150, rows=ROWS)
    assert [r["short"] for r in out] == ["Madanapalle", "Punganur", "Chittoor"]  # Pachora is ~1000 km away
    assert out[0]["km"] < out[1]["km"] < out[2]["km"]


def test_the_same_town_listed_twice_is_shown_once():
    out = md.nearest(13.5558, 78.5014, k=5, rows=ROWS)
    assert [r["short"] for r in out].count("Madanapalle") == 1


def test_find_by_typed_name_picks_the_nearest_and_gives_a_distance():
    hit = md.find("madanapalle", 13.3667, 78.5700, rows=ROWS)
    assert hit["short"] == "Madanapalle" and 15 <= hit["km"] <= 30


def test_find_unknown_name_is_none_not_a_guess():
    assert md.find("Nowhereville", 13.0, 78.0, rows=ROWS) is None


def test_missing_directory_file_gives_an_empty_list(tmp_path):
    assert md.load.__wrapped__(tmp_path / "none.json") == []
