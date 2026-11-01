"""Tool layer. Every tool returns {"ok","tool","data","warnings"}; failures raise ToolError.
All numbers come from data/aqi code, never from the LLM."""
from __future__ import annotations
import pandas as pd
from .aqi import category
from .data_layer import hour_label


class ToolError(Exception):
    def __init__(self, code, message=""):
        super().__init__(message or code)
        self.code = code


def _r(tool, data, warnings=None):
    return {"ok": True, "tool": tool, "data": data, "warnings": warnings or []}


class Tools:
    def __init__(self, store, retriever, cfg, clock=None, forecast_provider=None, report_provider=None):
        self.store, self.rag, self.cfg = store, retriever, cfg
        self.clock = clock or cfg.now
        self.forecast_provider, self.report_provider = forecast_provider, report_provider  # hooks for Track I / Track III
        self.faults = {}  # fault injection for evaluation: {tool: {"fail_times": n}}

    # ---- dispatcher -------------------------------------------------
    def call(self, name, **args):
        f = self.faults.get(name)
        if f and f.get("fail_times", 0) > 0:
            f["fail_times"] -= 1
            raise ToolError("injected_fault", f"{name} failed (injected)")
        return getattr(self, name)(**args)

    # ---- data tools -------------------------------------------------
    def get_current_aqi(self, location):
        now = self.clock()
        last = self.store.latest(location, now)
        if last is None:
            raise ToolError("no_recent_data", f"no readings found for {location}")
        warns = []
        stale = last["age_min"] > self.cfg.stale_after_min
        very_stale = last["age_min"] > 24 * 60      # still answered, but clearly labelled as old data
        if stale:
            age = int(last["age_min"])
            warns.append(f"latest reading is {age} minutes old" if age <= 24 * 60 else f"latest reading is {age // 1440} days old")
        ref = last["timestamp"]  # compute on the data actually available
        hour = self.store.mean_aqi(location, ref - pd.Timedelta(hours=1), ref, need_coverage=False)
        day = self.store.mean_aqi(location, ref - pd.Timedelta(hours=24), ref)
        if not hour["valid"]:
            warns.append("official AQI cannot be computed for the last hour (needs PM2.5 or PM10, plus NO2)")
        if not day["valid"]:
            warns.append("not enough readings for a reliable 24-hour average")
        return _r("get_current_aqi", {
            "location": location, "as_of": str(ref), "as_of_text": f"{ref.day} {ref.strftime('%b %Y')}, {ref.strftime('%I:%M %p').lstrip('0')}",
            "age_min": int(last["age_min"]), "stale": stale, "very_stale": very_stale,
            "aqi_now": hour["aqi"], "category_now": hour["category"], "dominant_now": hour["dominant"],
            "aqi_24h": day["aqi"], "category_24h": day["category"], "dominant_24h": day["dominant"],
            "pm25": last["pm25"], "pm10": last["pm10"], "no2": last["no2"]}, warns)

    def get_trend(self, location):
        ref = self.store.latest(location, self.clock())
        if ref is None:
            raise ToolError("no_recent_data")
        s = self.store.hourly_series(location, ref["timestamp"], 6)
        prior = [x["aqi"] for x in s[:3] if x["aqi"] is not None]
        recent = [x["aqi"] for x in s[3:] if x["aqi"] is not None]
        if len(prior) < 2 or len(recent) < 2:
            return _r("get_trend", {"location": location, "direction": "unknown"},
                      ["not enough recent readings to judge the trend"])
        p, r = sum(prior) / len(prior), sum(recent) / len(recent)
        chg = (r - p) / max(p, 1)
        direction = "rising" if chg > 0.10 else "falling" if chg < -0.10 else "stable"
        return _r("get_trend", {"location": location, "direction": direction,
                                "change_pct": int(round(abs(chg) * 100))})

    def _day(self, location, day, until=None):
        start = pd.Timestamp(day).normalize()
        end = until or (start + pd.Timedelta(days=1))
        r = self.store.mean_aqi(location, start, end)
        series = [x for x in self.store.hourly_series(location, end, int((end - start).total_seconds() // 3600)) if x["aqi"] is not None]
        peak = max(series, key=lambda x: x["aqi"]) if series else None
        return {"day": start.day_name(), "aqi": r["aqi"], "category": r["category"], "dominant": r["dominant"],
                "peak_aqi": peak["aqi"] if peak else None,
                "peak_hour": hour_label((peak["end"] - pd.Timedelta(minutes=1)).hour) if peak else None,
                "coverage": r["coverage"]}

    def get_history(self, location, window):
        now = self.clock()
        warns = []
        if window == "yesterday":
            d = self._day(location, now.normalize() - pd.Timedelta(days=1))
            data = {"window": window, **d}
        elif window == "today":
            if now.hour < 2:
                raise ToolError("too_early", "too little of today has passed")
            d = self._day(location, now.normalize(), until=now.floor("h"))
            data = {"window": window, **d}
        elif window == "last_24h":
            s = [x for x in self.store.hourly_series(location, now.floor("h"), 24) if x["aqi"] is not None]
            if len(s) < 12:
                raise ToolError("insufficient_data", "fewer than 12 hourly values in the last 24 hours")
            vals = [x["aqi"] for x in s]
            pk = max(s, key=lambda x: x["aqi"])
            r24 = self.store.mean_aqi(location, now.floor("h") - pd.Timedelta(hours=24), now.floor("h"))
            data = {"window": window, "aqi": r24["aqi"], "category": r24["category"], "dominant": r24["dominant"],
                    "min_aqi": min(vals), "max_aqi": max(vals),
                    "peak_hour": hour_label((pk["end"] - pd.Timedelta(minutes=1)).hour)}
        elif window == "last_7d":
            days = [self._day(location, now.normalize() - pd.Timedelta(days=i)) for i in range(7, 0, -1)]
            ok = [d for d in days if d["aqi"] is not None]
            if len(ok) < 4:
                raise ToolError("insufficient_data", "fewer than 4 valid days in the last 7")
            if len(ok) < 7:
                warns.append(f"{7 - len(ok)} day(s) had too little data and were skipped")
            best, worst = min(ok, key=lambda d: d["aqi"]), max(ok, key=lambda d: d["aqi"])
            avg = int(round(sum(d["aqi"] for d in ok) / len(ok)))
            data = {"window": window, "avg_aqi": avg, "avg_category": category(avg),
                    "best_day": best["day"], "best_aqi": best["aqi"],
                    "worst_day": worst["day"], "worst_aqi": worst["aqi"], "days_used": len(ok)}
        else:
            raise ToolError("bad_window", window)
        if window in ("yesterday", "today") and data["aqi"] is None:
            raise ToolError("insufficient_data", f"not enough valid readings for {window}")
        data["location"] = location
        return _r("get_history", data, warns)

    def compare_aqi(self, a, b):
        """a, b: results of get_current_aqi / get_history, plus a 'label' added by the planner."""
        def val(x):
            d = x["data"]
            return d.get("aqi_now") if "aqi_now" in d else d.get("aqi", d.get("avg_aqi"))
        va, vb = val(a), val(b)
        if va is None or vb is None:
            raise ToolError("insufficient_data", "one side of the comparison has no valid AQI")
        diff = va - vb
        return _r("compare_aqi", {"a_label": a["label"], "b_label": b["label"], "a_aqi": va, "b_aqi": vb,
                                  "a_category": category(va), "b_category": category(vb),
                                  "diff": abs(diff), "higher": a["label"] if diff > 0 else b["label"] if diff < 0 else None},
                  a.get("warnings", []) + b.get("warnings", []))

    # ---- knowledge tools -----------------------------------------------
    def get_advisory(self, category_name, group, activity):
        hits = self.rag.search(f"{category_name} {group} {activity}", k=1, doc_type="advisories", category=category_name)
        if not hits:
            raise ToolError("kb_miss", f"no advisory for {category_name}")
        return _r("get_advisory", {"category": category_name, "group": group, "activity": activity,
                                   "chunk": hits[0]["text"], "source": hits[0]["source"], "title": hits[0]["title"]})

    def retrieve_knowledge(self, query):
        hits = self.rag.search(query, k=2)
        hits = [h for h in hits if h["doc_type"] != "advisories" or h["score"] > 0.25]
        if not hits:
            raise ToolError("kb_miss", "nothing relevant in the knowledge base")
        return _r("retrieve_knowledge", {"query": query, "passages": [
            {"title": h["title"], "text": h["text"], "source": h["source"], "score": h["score"]} for h in hits]})

    # ---- hooks for the other tracks ---------------------------------------
    def get_forecast(self, location, horizon="24h"):
        if self.forecast_provider is None:
            raise ToolError("not_connected", "forecast model (Track I) is not connected")
        return _r("get_forecast", self.forecast_provider(location, horizon))

    def get_report(self, location, period="last_7d"):
        if self.report_provider is None:
            raise ToolError("not_connected", "report generator (Track III) is not connected")
        return _r("get_report", self.report_provider(location, period))
