"""Data layer: loads IoT readings (30-min rows: timestamp, [location], pm25, pm10, no2) and answers window queries.
Timestamps are treated as naive local time (IST)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .aqi import compute_aqi

POLLUTANTS = ["pm25", "pm10", "no2"]


def hour_label(h: int) -> str:
    return f"{h % 12 or 12} {'AM' if h < 12 else 'PM'}"


def load_readings(cfg, now=None) -> pd.DataFrame:
    if not cfg.data_source:
        return synthetic(cfg, now or cfg.now().floor("30min"))
    raw = pd.read_csv(cfg.data_source)
    cols = cfg.columns
    df = pd.DataFrame({"timestamp": pd.to_datetime(raw[cols["timestamp"]], errors="coerce")})
    df["location"] = raw[cols["location"]] if cols["location"] in raw.columns else cfg.default_location
    for p in POLLUTANTS:
        df[p] = pd.to_numeric(raw[cols[p]], errors="coerce") if cols[p] in raw.columns else np.nan
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if getattr(cfg, "demo_shift", False) and not df.empty:
        # Demo mode: slide the dummy CSV forward by WHOLE days so it reaches "now" while keeping its time-of-day pattern.
        target = (now or cfg.now()).floor("30min")
        days = int(np.ceil((target - df["timestamp"].max()) / pd.Timedelta(days=1)))
        df["timestamp"] = df["timestamp"] + pd.Timedelta(days=days)
    return df


def synthetic(cfg, end, days: int = 14, seed: int = 7) -> pd.DataFrame:
    """Synthetic DEMO data only (diurnal peaks + day-to-day variation). Not real measurements."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=end, periods=days * 48, freq="30min")
    hour = idx.hour.values + idx.minute.values / 60
    day_no = (idx.normalize() - idx[0].normalize()).days.values
    offsets = rng.normal(0, 18, size=day_no.max() + 1)[day_no]
    frames = []
    for k, loc in enumerate(cfg.locations):
        base = 55 + 30 * np.exp(-((hour - 9) ** 2) / 8) + 40 * np.exp(-((hour - 20) ** 2) / 10)
        pm25 = np.clip(base + offsets + 8 * k + rng.normal(0, 6, len(idx)), 8, 400)
        pm10 = np.clip(pm25 * 1.7 + rng.normal(0, 10, len(idx)), 15, 600)
        no2 = np.clip(25 + 0.25 * pm25 + 15 * np.exp(-((hour - 18) ** 2) / 12) + rng.normal(0, 4, len(idx)), 5, 300)
        frames.append(pd.DataFrame({"timestamp": idx, "location": loc, "pm25": pm25.round(1),
                                    "pm10": pm10.round(1), "no2": no2.round(1)}))
    return pd.concat(frames).sort_values("timestamp").reset_index(drop=True)


class AirDataStore:
    def __init__(self, df: pd.DataFrame, cfg):
        self.df, self.cfg = df, cfg
        gaps = df["timestamp"].drop_duplicates().sort_values().diff().dropna()
        self.interval_min = max(1.0, float(gaps.median().total_seconds() / 60)) if len(gaps) else 30.0

    def _loc(self, location):
        return self.df[self.df["location"] == location]

    def window(self, location, start, end):
        """Rows with start < timestamp <= end."""
        d = self._loc(location)
        return d[(d["timestamp"] > start) & (d["timestamp"] <= end)]

    def expected(self, start, end) -> float:
        return (end - start).total_seconds() / 60 / self.interval_min

    def mean_aqi(self, location, start, end, need_coverage=True):
        """AQI computed on the mean concentrations of a window."""
        w = self.window(location, start, end)
        complete = w[w["no2"].notna() & (w["pm25"].notna() | w["pm10"].notna())]   # rows usable for a CPCB-valid AQI
        cov = len(complete) / max(self.expected(start, end), 1e-9)
        means = {p: (float(w[p].mean()) if w[p].notna().any() else None) for p in POLLUTANTS}
        res = compute_aqi(means)
        if need_coverage and cov < self.cfg.min_coverage:
            res = {**res, "valid": False, "aqi": None, "category": None, "dominant": None}
        return {**res, "means": {k: (round(v, 1) if v is not None else None) for k, v in means.items()},
                "coverage": round(cov, 2), "n": int(len(w))}

    def latest(self, location, now):
        d = self._loc(location)
        d = d[d["timestamp"] <= now]
        if d.empty:
            return None
        r = d.iloc[-1]
        return {"timestamp": r["timestamp"], "age_min": (now - r["timestamp"]).total_seconds() / 60,
                **{p: (None if pd.isna(r[p]) else float(r[p])) for p in POLLUTANTS}}

    def hourly_series(self, location, end, hours):
        """Indicative hourly AQI (oldest -> newest); 1-hour mean concentrations, coverage not enforced beyond 1 reading."""
        out = []
        for h in range(hours, 0, -1):
            e = end - pd.Timedelta(hours=h - 1)
            s = e - pd.Timedelta(hours=1)
            r = self.mean_aqi(location, s, e, need_coverage=False)
            out.append({"end": e, "aqi": r["aqi"] if r["n"] >= 1 else None})
        return out
