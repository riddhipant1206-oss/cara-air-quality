"""Dialogue manager: context carry-over, defaults, slot checks, clarification (autonomy vs control)."""
from __future__ import annotations

EXAMPLES = ("You can ask things like: \"What's the AQI right now?\", \"Is it safe to run outside?\", "
            "\"How was yesterday?\" or \"Compare today with yesterday\".")


def decide(nlu, session, user_pref, cfg):
    """Returns {"action": plan|clarify|direct, "message", "options", "intents", "slots", "reason"}."""
    sp = nlu.special
    if sp == "greeting":
        return _direct("Hi! I'm CARA, the campus air-quality assistant. " + EXAMPLES)
    if sp == "thanks":
        return _direct("You're welcome! Ask me anything else about the air on campus.")
    if sp == "out_of_scope":
        return _direct("I can only help with air quality on campus (AQI, trends, health tips). " + EXAMPLES, "out_of_scope")
    if sp == "profile_update":
        return _direct("Noted for this chat - I'll keep that in mind when giving health tips. Ask me about the air whenever you like.", "profile")
    if sp == "forget":
        return _direct("Done - I've cleared your saved preferences and this chat's memory.", "forget")
    if sp == "unclear" or nlu.confidence < 0.5:
        if cfg.enable_clarify:
            return _clarify("I'm not sure what you'd like to know about the air. Do you want the current AQI, a past trend, or health advice?",
                            ["Current AQI", "Past trend", "Health advice"], "low_confidence")
        nlu.intents = ["current_aqi"]

    intents, slots = list(nlu.intents), {
        "location": nlu.location, "locations": nlu.locations, "times": nlu.times,
        "pollutant": nlu.pollutant, "group": nlu.group, "activity": nlu.activity}
    if nlu.followup:  # inherit what we were talking about
        intents = [i for i in session.last_intents if i != "explain"] or ["current_aqi"]   # carry data questions, not definitions
        prev = session.last_slots
        for k in ("location", "locations", "times", "pollutant", "group", "activity"):
            if not slots[k]:
                slots[k] = prev.get(k)
        if "current_aqi" in intents and set(slots["times"] or []) & {"yesterday", "last_24h", "last_7d"}:
            intents = ["history"]
        if "history" in intents and "now" in (slots["times"] or []):
            intents = ["current_aqi"]
    if nlu.unknown_location and cfg.enable_clarify:
        names = ", ".join(cfg.locations)
        return _clarify(f"I only have sensors at: {names}. Which of these should I check?", list(cfg.locations), "unknown_location",
                        {"intents": intents or ["current_aqi"], "slots": slots})

    # defaults (explicit > session > saved preference > configured default)
    slots["group"] = slots["group"] or session.group or ("sensitive" if user_pref.get("sensitive") else None)
    if nlu.group:
        session.group = nlu.group
    slots["location"] = slots["location"] or session.last_slots.get("location") or user_pref.get("default_location") or cfg.default_location
    times = slots["times"] or []

    # required slots
    if "compare" in intents:
        locs, ts = slots["locations"] or [], list(dict.fromkeys(times))
        if len(locs) >= 2:
            comps = [(locs[0], ts[0] if ts else "now"), (locs[1], ts[1] if len(ts) > 1 else (ts[0] if ts else "now"))]
        elif len(ts) >= 2:
            comps = [(slots["location"], ts[0]), (slots["location"], ts[1])]
        elif len(ts) == 1 and ts[0] != "now":
            comps = [(slots["location"], "now"), (slots["location"], ts[0])]
        else:
            comps = None
        if comps is None:
            if cfg.enable_clarify:
                opts = [f"{a} vs {b}" for a, b in [("Now", "Yesterday"), ("Today", "Yesterday")]]
                if len(cfg.locations) > 1:
                    opts.append(" vs ".join(list(cfg.locations)[:2]))
                return _clarify("What would you like to compare - two places, or two time periods?", opts, "compare_missing",
                                {"intents": intents, "slots": slots})
            comps = [(slots["location"], "now"), (slots["location"], "yesterday")]
        slots["comparands"] = comps
    if "history" in intents and not [t for t in times if t != "now"]:
        if cfg.enable_clarify:
            return _clarify("Which period do you mean?", ["Today so far", "Yesterday", "Last 24 hours", "Last 7 days"],
                            "history_period_missing", {"intents": intents, "slots": slots})
        slots["times"] = ["last_24h"]
    if not intents:
        intents = ["current_aqi"]
    return {"action": "plan", "intents": intents, "slots": slots, "reason": None}


def _direct(msg, reason=None):
    return {"action": "direct", "message": msg, "options": [], "reason": reason}


def _clarify(msg, options, reason, pending=None):
    return {"action": "clarify", "message": msg, "options": options, "reason": reason, "pending": pending}
