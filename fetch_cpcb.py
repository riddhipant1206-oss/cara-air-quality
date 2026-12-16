"""fetch_cpcb.py - pulls recent PM2.5, PM10 and NO2 readings of a Delhi CPCB station through the OpenAQ API
and saves them as a CSV that CARA can read.

Set first (Windows cmd):  set "OPENAQ_API_KEY=your_key_here"
Run:   python fetch_cpcb.py --list                 (shows stations near the point, pick one id)
       python fetch_cpcb.py --location 12345       (fetches last 48 hours of that station into cpcb_live.csv)
Then:  set "CARA_DATA=cpcb_live.csv"  and restart the app.

IMPORTANT: change COLUMNS below to the exact column names of your current sensor CSV, so CARA reads the file
without any other code change.
"""
import argparse
import csv
import datetime as dt
import json
import os
import urllib.parse
import urllib.request

BASE = "https://api.openaq.org/v3"
LAT, LON, RADIUS_M = 28.5890, 77.1850, 25000      # approx. Maitreyi College, Chanakyapuri (25 km search radius)
COLUMNS = {"time": "timestamp", "pm25": "pm2.5", "pm10": "pm10", "no2": "no2"}   # <- match your CSV header
WANTED = {"pm25": "pm25", "pm10": "pm10", "no2": "no2"}                          # OpenAQ parameter names
HOURS = 48
BAD_VALUES = {0, 999, 9999}


def get(path, **params):
    key = os.getenv("OPENAQ_API_KEY", "").strip()
    if not key:
        raise SystemExit("Set OPENAQ_API_KEY first.")
    url = f"{BASE}{path}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"X-API-Key": key, "Accept": "application/json",
                                               "User-Agent": "cara-air-quality/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def list_stations():
    out = get("/locations", coordinates=f"{LAT},{LON}", radius=RADIUS_M, limit=100)
    for loc in out.get("results", []):
        names = sorted({s["parameter"]["name"] for s in loc.get("sensors", [])})
        print(loc["id"], "|", loc.get("name"), "|", ",".join(names))


def fetch(location_id):
    loc = get(f"/locations/{location_id}")["results"][0]
    sensors = {}
    for s in loc["sensors"]:
        name = s["parameter"]["name"]
        for key, wanted in WANTED.items():
            if name == wanted:
                sensors[key] = (s["id"], s["parameter"].get("units"))
    if not sensors:
        raise SystemExit("This station has none of PM2.5, PM10 or NO2. Pick another one with --list.")
    end = dt.datetime.now(dt.timezone.utc)
    start = end - dt.timedelta(hours=HOURS)
    rows = {}
    for key, (sid, units) in sensors.items():
        if units and "g/m" not in units:
            print(f"Skipping {key}: unit is {units}, CPCB AQI needs ug/m3.")
            continue
        res = get(f"/sensors/{sid}/measurements", datetime_from=start.isoformat(), datetime_to=end.isoformat(),
                  limit=1000).get("results", [])
        for m in res:
            v = m.get("value")
            if v is None or v < 0 or v in BAD_VALUES:        # drop negatives, zeros and 999-type error codes
                continue
            t_utc = dt.datetime.fromisoformat(m["period"]["datetimeFrom"]["utc"].replace("Z", "+00:00"))
            t = (t_utc + dt.timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M:%S")   # plain IST, no timezone tag
            rows.setdefault(t, {})[key] = v
    return rows


def save(rows, path="cpcb_live.csv"):
    cols = [COLUMNS["time"], COLUMNS["pm25"], COLUMNS["pm10"], COLUMNS["no2"]]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for t in sorted(rows):
            r = rows[t]
            w.writerow([t, r.get("pm25", ""), r.get("pm10", ""), r.get("no2", "")])
    print(f"Saved {len(rows)} rows to {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--location", type=int)
    a = ap.parse_args()
    if a.list:
        list_stations()
    elif a.location:
        save(fetch(a.location))
    else:
        ap.print_help()
