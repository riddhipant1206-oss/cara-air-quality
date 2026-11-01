"""Response generation: deterministic template composer (safe fallback / no-LLM mode) + LLM composer + numeric grounding check."""
from __future__ import annotations
import json
import re

GROUP_PHRASE = {"respiratory": "people with asthma or other lung conditions", "heart": "people with heart conditions",
                "child": "children", "elderly": "older adults", "pregnant": "pregnant people",
                "sensitive": "sensitive groups", "general": "most people"}
SEVERE_FOOTER = "At this level, please follow official guidance from your institution and local authorities."
SYSTEM = ("You are CARA, a campus air-quality assistant for students and staff. Answer in plain, friendly language in at most "
          "4 sentences. Use ONLY the facts provided: never invent numbers, places or times. If the facts say data is stale, "
          "missing or unavailable, say so. For health tips give general guidance and say it is not medical advice.")


def _n(x):
    return "n/a" if x is None else (f"{x:.1f}".rstrip("0").rstrip(".") if isinstance(x, float) else str(x))


def _by_tool(state, tool, intent=None):
    return [(s, state["results"].get(s["id"])) for s in state["plan"]
            if s["tool"] == tool and (intent is None or s["intent"] == intent)]


def _fail_text(r, naive):
    if naive:
        return "Sorry, something went wrong."
    return {"no_recent_data": "I don't have any recent sensor readings for that location.",
            "insufficient_data": "There isn't enough sensor data for that period.",
            "not_connected": "That feature isn't connected yet."}.get(r.get("error"), "I couldn't fetch that data right now. Please try again in a few minutes.")


def _current(state, naive, only_ok_steps=None):
    out = []
    for s, r in _by_tool(state, "get_current_aqi"):
        if s["intent"] not in ("current_aqi", "forecast") or (only_ok_steps and s["id"] not in only_ok_steps):
            continue
        if r is None or not r["ok"]:
            out.append(_fail_text(r or {}, naive)); continue
        d, loc = r["data"], r["data"]["location"]
        if d["aqi_now"] is None and not naive:
            out.append(f"I can't compute an official AQI for {loc} right now because the sensor data is incomplete. "
                       f"Latest raw readings (ug/m3): PM2.5 {_n(d['pm25'])}, PM10 {_n(d['pm10'])}, NO2 {_n(d['no2'])}.")
            continue
        if d.get("very_stale") and not naive:
            out.append(f"I don't have fresh data for {loc}: the latest reading I have is from {d['as_of_text']}. "
                       f"The AQI then was {d['aqi_now']} ({d['category_now']}).")
            continue
        t = f"At {loc}, the AQI over the last hour is {d['aqi_now']} ({d['category_now']})"
        t += f", mainly from {d['dominant_now']}." if d["dominant_now"] else "."
        if d["aqi_24h"] is not None:
            t += f" The 24-hour average is {d['aqi_24h']} ({d['category_24h']})."
        slot_p = state["slots"].get("pollutant")
        if slot_p and d.get(slot_p) is not None:
            t += f" {({'pm25': 'PM2.5', 'pm10': 'PM10', 'no2': 'NO2'})[slot_p]} is {_n(d[slot_p])} ug/m3."
        for s2, r2 in _by_tool(state, "get_trend"):
            if r2 and r2["ok"] and s2["args"]["location"] == loc:
                tr = r2["data"]
                if tr["direction"] in ("rising", "falling"):
                    t += f" It has been {tr['direction']}, about {tr['change_pct']}% {'higher' if tr['direction'] == 'rising' else 'lower'} than the previous three hours."
                elif tr["direction"] == "stable":
                    t += " It has been stable."
        out.append(t)
    return " ".join(out)


def _history(state, naive):
    out = []
    for s, r in _by_tool(state, "get_history", "history"):
        if r is None or not r["ok"]:
            out.append(_fail_text(r or {}, naive)); continue
        d, loc = r["data"], r["data"]["location"]
        w = d["window"]
        if w in ("yesterday", "today"):
            lab = "Yesterday" if w == "yesterday" else "So far today"
            out.append(f"{lab} at {loc}, the average AQI was {d['aqi']} ({d['category']}), mainly from {d['dominant']}. "
                       f"It peaked around {d['peak_hour']} (AQI {d['peak_aqi']}).")
        elif w == "last_24h":
            out.append(f"Over the last 24 hours at {loc} the average AQI was {d['aqi']} ({d['category']}), ranging from "
                       f"{d['min_aqi']} to {d['max_aqi']}, with the worst around {d['peak_hour']}.")
        else:
            out.append(f"Over the last 7 days at {loc} the average AQI was {d['avg_aqi']} ({d['avg_category']}). "
                       f"The best day was {d['best_day']} (AQI {d['best_aqi']}) and the worst was {d['worst_day']} (AQI {d['worst_aqi']}).")
    return " ".join(out)


def _health(state, naive):
    cur = [(s, r) for s, r in _by_tool(state, "get_current_aqi", "health_advice")]
    adv = {s["args"].get("location", ""): r for s, r in _by_tool(state, "get_advisory")}
    out = []
    for s, r in cur:
        if r is None or not r["ok"]:
            out.append(_fail_text(r or {}, naive)); continue
        d = r["data"]
        if d.get("very_stale") and not naive:
            out.append(f"I can't give advice because the latest reading I have is old (from {d['as_of_text']}). "
                       "Please check official air quality sources and the sensor's data logging.")
            continue
        if d["aqi_now"] is None:      # never advise on a stale/averaged value while the live AQI cannot be computed
            if naive:
                out.append(f"The AQI is {d['aqi_now']} ({d['category_now']}).")
            else:
                out.append("I can't give reliable advice right now because the AQI can't be computed from the current sensor data. "
                           "If you have breathing problems, stay cautious and check official sources.")
            continue
        aqi, cat = d["aqi_now"], d["category_now"]
        t = f"The AQI at {d['location']} is {aqi} ({cat})."
        a = next((x for k, x in adv.items() if x and x["ok"] and x["data"]["category"] == cat), None)
        if a:
            lines = {m.group(1).lower(): m.group(2) for m in re.finditer(r"- ([\w ]+): (.+)", a["data"]["chunk"])}
            grp = state["slots"].get("group") or "general"
            act = state["slots"].get("activity") or "outdoors"
            key = "general public" if grp == "general" else "sensitive groups"
            if key in lines:
                t += (f" For {GROUP_PHRASE.get(grp, 'sensitive groups')}: {lines[key]}" if grp != "general"
                      else f" {lines[key][0].upper()}{lines[key][1:]}")
            if act in ("exercise", "event") and "exercise" in lines:
                t += f" For exercise or outdoor events: {lines['exercise']}"
            t += " This is general guidance, not medical advice."
        out.append(t)
    return " ".join(out)


def _compare(state, naive):
    for s, r in _by_tool(state, "compare_aqi"):
        if r is None or not r["ok"]:
            return _fail_text(r or {}, naive)
        d = r["data"]
        t = f"{d['a_label']}: AQI {d['a_aqi']} ({d['a_category']}). {d['b_label']}: AQI {d['b_aqi']} ({d['b_category']}). "
        t += f"{d['higher']} is higher by {d['diff']} points." if d["higher"] else "They are about the same."
        return t
    return ""


def _explain(state, naive):
    for s, r in _by_tool(state, "retrieve_knowledge"):
        if r is None or not r["ok"]:
            return "I couldn't find that in my knowledge base." if not naive else "Sorry, something went wrong."
        txt = r["data"]["passages"][0]["text"]
        if len(txt) > 450:
            txt = txt[:450].rsplit(". ", 1)[0] + "."
        return txt
    return ""


def _fallback_parts(state, naive):
    out = []
    fb = state.get("fallbacks", [])
    if "forecast" in fb:
        out.append("I can't give a forecast yet because the prediction model (AERIA-Predict) isn't connected to this assistant. "
                   "Here is what I can tell you from current data. " + _current(state, naive, only_ok_steps=state.get("fallback_ids")))
    if "report" in fb:
        out.append("Automated reports (AERIA-Insight) aren't connected yet, so here is a quick 7-day summary instead. " + _history(state, naive))
    return out


def compose_template(state, cfg, naive=False):
    parts = []
    for it in state["intents"]:
        if it == "current_aqi": parts.append(_current(state, naive))
        elif it == "history": parts.append(_history(state, naive))
        elif it == "health_advice": parts.append(_health(state, naive))
        elif it == "compare": parts.append(_compare(state, naive))
        elif it == "explain": parts.append(_explain(state, naive))
        elif it in ("forecast", "report"):
            ok = [r for s, r in _by_tool(state, "get_forecast" if it == "forecast" else "get_report") if r and r["ok"]]
            if ok:
                parts.append(str(ok[0]["data"].get("text", ok[0]["data"])))
            elif naive:
                parts.append("Sorry, something went wrong.")
    parts += _fallback_parts(state, naive)
    text = " ".join(p for p in parts if p).strip() or "Sorry, I couldn't put an answer together."
    notes = [] if naive else list(dict.fromkeys(state.get("notes", [])))
    if notes:
        text += " Note: " + "; ".join(notes) + "."
    for u in ([] if naive else state.get("unresolved", [])):
        if u not in text:
            text += f" ({u})"
    return text


def _facts(state):
    scrub = {k: ({kk: vv for kk, vv in v.items() if kk != "as_of"} if isinstance(v, dict) else v) for k, v in state["results"].items()}
    for r in scrub.values():
        if isinstance(r, dict) and isinstance(r.get("data"), dict):
            r["data"] = {k: v for k, v in r["data"].items() if k != "as_of"}
    return {"results": scrub, "notes": state.get("notes", []), "fallbacks": state.get("fallbacks", [])}


def compose_llm(llm, state, cfg):
    user = f"Question: {state['text']}\nFacts (JSON): {json.dumps(_facts(state), default=str)}"
    return llm.complete(SYSTEM, user).strip()


def ungrounded_numbers(answer, state):
    clean = re.sub(r"PM\s?2\.5|PM\s?10|NO2", "", answer, flags=re.I)
    clean = re.sub(r"\b24[- ]?(hours?|h)\b|\b7[- ]?(days?|d)\b", "", clean, flags=re.I)
    facts_txt = json.dumps(_facts(state), default=str) + " " + state["text"]
    allowed = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", facts_txt)]
    return [x for x in re.findall(r"\d+(?:\.\d+)?", clean) if not any(abs(float(x) - a) <= 0.51 for a in allowed)]
