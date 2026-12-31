"""Daily ship fuel price (VLSFO) from the USDA's open data, no key needed.

current() returns the newest published price, looked up at most once a day and kept in
.cache/fuel_price.json. If the site can't be reached it returns the last price it
fetched, and None if there is none: the fixed price in data/cost_assumptions.json
then applies. The data can be some weeks behind, so every price carries its date.

LIVE_FUEL_PRICE=off always uses the fixed price (tests and evaluations do this).
"""
import datetime as dt
import json
import os
import pathlib
import threading
import time

import requests

URL = "https://agtransport.usda.gov/resource/4v3x-mj86.json"
VLSFO = "vlsfo_fuel_oil_imo_2020_grade_0_5"
CACHE_FILE = pathlib.Path(__file__).resolve().parent.parent / ".cache" / "fuel_price.json"
MAX_AGE_S = 24 * 3600
RETRY_AFTER_S = 3600  # after a failed lookup, so an outage doesn't slow down every question
PLAUSIBLE_USD_PER_T = (200, 3000)

_lock = threading.Lock()  # the agent runs tools in parallel
_last_failure = 0.0


def _checked(day: str, usd_per_t) -> dict:
    """The price as {"usd_per_t", "date"}; raises ValueError if it can't be right."""
    price = float(usd_per_t)
    if not PLAUSIBLE_USD_PER_T[0] <= price <= PLAUSIBLE_USD_PER_T[1]:
        raise ValueError(f"implausible fuel price {price}")
    return {"usd_per_t": price, "date": dt.date.fromisoformat(day[:10]).isoformat()}


def _fetch() -> dict:
    r = requests.get(URL, params={"$select": f"day,{VLSFO}", "$where": f"{VLSFO} IS NOT NULL",
                                  "$order": "day DESC", "$limit": 1}, timeout=5)
    r.raise_for_status()
    row = r.json()[0]
    return _checked(row["day"], row[VLSFO])


def _read_cache() -> tuple[dict | None, float]:
    """(price, age in seconds) of the saved price; (None, 0) if missing or damaged."""
    try:
        saved = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        return _checked(saved["date"], saved["usd_per_t"]), time.time() - CACHE_FILE.stat().st_mtime
    except (OSError, ValueError, KeyError, TypeError):
        return None, 0.0


def current() -> dict | None:
    """Newest known price as {"usd_per_t", "date"}, or None to use the fixed price."""
    global _last_failure
    if os.environ.get("LIVE_FUEL_PRICE", "").lower() == "off":
        return None
    with _lock:
        saved, age = _read_cache()
        if (saved and age < MAX_AGE_S) or time.time() - _last_failure < RETRY_AFTER_S:
            return saved
        try:
            price = _fetch()
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
            _last_failure = time.time()
            return saved
        try:
            CACHE_FILE.parent.mkdir(exist_ok=True)
            tmp = CACHE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(price), encoding="utf-8")
            tmp.replace(CACHE_FILE)
        except OSError:  # not saved: the price is still good for this question
            pass
        return price


def source(price: dict) -> str:
    return (f"VLSFO, average of 20 major ports, {price['date']} "
            "(USDA Daily Bunker Fuel Prices, data from Ship & Bunker)")
