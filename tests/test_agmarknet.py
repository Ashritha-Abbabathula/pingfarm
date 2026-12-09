"""Agmarknet 2.0 prices: reading the state report, saving it, and what happens when the site says no. No real network."""
from datetime import date

import httpx
import pytest

from pingfarm.tools import agmarknet as ag

REPORT = {"success": True, "commodityGroups": [
    {"CommodityGroup": "Vegetables", "commodities": [
        {"commodityName": "Tomato", "markets": [
            {"marketCenter": "Madanapalli APMC ", "data": [
                {"variety": "Local", "modalPrice": 1900.0, "minimumPrice": 1500.0, "maximumPrice": 2100.0, "arrivals": 90.0,
                 "unitOfArrivals": "Metric Tonnes", "unitOfPrice": "Rs./Quintal"},
                {"variety": "Hybrid", "modalPrice": 1700.0, "minimumPrice": 1400.0, "maximumPrice": 1900.0, "arrivals": 5.0,
                 "unitOfArrivals": "Metric Tonnes", "unitOfPrice": "Rs./Quintal"}]},
            {"marketCenter": "Odd Unit APMC", "data": [
                {"variety": "Local", "modalPrice": 50.0, "minimumPrice": 40.0, "maximumPrice": 60.0, "arrivals": 1.0,
                 "unitOfArrivals": "Metric Tonnes", "unitOfPrice": "Rs./Kg"}]}]},
        {"commodityName": "Onion", "markets": [{"marketCenter": "Kurnool APMC", "data": [
            {"variety": "Local", "modalPrice": 900.0, "minimumPrice": 800.0, "maximumPrice": 1000.0, "arrivals": 3.0,
             "unitOfArrivals": "Metric Tonnes", "unitOfPrice": "Rs./Quintal"}]}]}]}]}


def client_for(status: int, body):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body) if not isinstance(body, str) else httpx.Response(status, text=body)
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_parse_keeps_only_the_two_crops_and_only_rupees_per_quintal():
    rows = ag.parse(REPORT)
    assert {r["commodity"] for r in rows} == {"Tomato"}                      # onion dropped
    assert [r["market"] for r in rows] == ["Madanapalli APMC", "Madanapalli APMC"]  # the per-kg row is never mixed in; names trimmed


def test_fresh_records_picks_the_variety_with_the_most_arrivals_and_shows_the_report_date(tmp_path):
    ag.save("Andhra Pradesh", date(2026, 12, 8), ag.parse(REPORT), tmp_path)
    got = ag.fresh_records("Andhra Pradesh", "tomato", date(2026, 12, 10), directory=tmp_path)
    assert len(got) == 1 and got[0].modal_price == 1900.0 and got[0].date == "08/12/2026" and got[0].market == "Madanapalli APMC"


def test_old_reports_are_not_used_so_a_new_captcha_is_asked(tmp_path):
    ag.save("Andhra Pradesh", date(2026, 12, 1), ag.parse(REPORT), tmp_path)
    assert ag.fresh_records("Andhra Pradesh", "Tomato", date(2026, 12, 10), directory=tmp_path) is None
    assert ag.fresh_records("Kerala", "Tomato", date(2026, 12, 10), directory=tmp_path) is None  # nothing saved for this state


def test_state_names_match_however_the_government_spells_them(tmp_path, monkeypatch):
    monkeypatch.setattr(ag, "CACHE_DIR", tmp_path)
    body = {"data": {"state_data": [{"state_id": 100000, "state_name": "All States/UTs"}, {"state_id": 2, "state_name": "Andhra Pradesh"},
                                    {"state_id": 17, "state_name": "Keralam"}]}}
    c = client_for(200, body)
    assert ag.state_id("andhra pradesh", c) == 2
    assert ag.state_id("Kerala") == 17 and ag.state_id("Keralam") == 17      # second call reads the saved list
    assert ag.state_id("Atlantis") is None


@pytest.mark.parametrize("status,body,error", [
    (400, {"detail": "Invalid CAPTCHA. Please try again.", "code": "TOKEN_OR_CAPTCHA_REQUIRED"}, ag.CaptchaWrong),
    (404, {"status": False, "message": "No data available"}, ag.NoData),
    (500, "oops", ag.ServiceDown),
])
def test_report_errors_are_told_apart(status, body, error):
    with pytest.raises(error):
        ag.fetch_report(2, date(2026, 12, 8), "abc123", "key", client_for(status, body))


def test_a_good_answer_returns_the_report():
    assert ag.fetch_report(2, date(2026, 12, 8), "abc123", "key", client_for(200, REPORT))["success"] is True


def test_the_report_is_asked_for_yesterday():
    assert ag.request_day(date(2026, 12, 10)) == date(2026, 12, 9)
