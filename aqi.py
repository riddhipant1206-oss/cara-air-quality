"""CPCB National AQI (NAQI) - deterministic, kept OUTSIDE the LLM so every number is traceable.

AQI = max sub-index; valid only with >= 3 pollutants incl. >= 1 PM (CPCB rule).
Pollutants used: PM2.5, PM10, NO2 (same as the SMART-AQI hardware).
Bands are contiguous: a value equal to a band's upper bound belongs to that band.
NOTE: the upper end of the top ("Severe") band is an implementation choice - align with your Arduino code.
"""
import math

# (conc_lo, conc_hi, aqi_lo, aqi_hi) in ug/m3
BREAKPOINTS = {
    "pm25": [(0, 30, 0, 50), (30, 60, 51, 100), (60, 90, 101, 200), (90, 120, 201, 300),
             (120, 250, 301, 400), (250, 380, 401, 500)],
    "pm10": [(0, 50, 0, 50), (50, 100, 51, 100), (100, 250, 101, 200), (250, 350, 201, 300),
             (350, 430, 301, 400), (430, 510, 401, 500)],
    "no2": [(0, 40, 0, 50), (40, 80, 51, 100), (80, 180, 101, 200), (180, 280, 201, 300),
            (280, 400, 301, 400), (400, 510, 401, 500)],
}
CATEGORIES = [(50, "Good"), (100, "Satisfactory"), (200, "Moderately Polluted"),
              (300, "Poor"), (400, "Very Poor"), (500, "Severe")]
PRETTY = {"pm25": "PM2.5", "pm10": "PM10", "no2": "NO2"}


def _ok(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x)) and x >= 0


def sub_index(pollutant: str, conc):
    if not _ok(conc):
        return None
    for clo, chi, ilo, ihi in BREAKPOINTS[pollutant]:
        if conc <= chi:
            return round(ilo + (ihi - ilo) * (conc - clo) / (chi - clo))
    return 500


def category(aqi):
    if aqi is None:
        return None
    for upper, name in CATEGORIES:
        if aqi <= upper:
            return name
    return "Severe"


def compute_aqi(conc: dict) -> dict:
    subs = {p: sub_index(p, conc.get(p)) for p in BREAKPOINTS}
    valid_subs = {p: v for p, v in subs.items() if v is not None}
    has_pm = any(p in valid_subs for p in ("pm25", "pm10"))
    valid = len(valid_subs) >= 3 and has_pm
    if not valid:
        return {"valid": False, "aqi": None, "category": None, "dominant": None, "sub_indices": subs}
    dom = max(valid_subs, key=valid_subs.get)
    aqi = valid_subs[dom]
    return {"valid": True, "aqi": int(aqi), "category": category(aqi),
            "dominant": PRETTY[dom], "sub_indices": subs}
