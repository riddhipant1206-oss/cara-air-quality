"""Query understanding: rule-based parser (always available, also the fallback) + optional LLM parser with schema validation."""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, field

INTENT_ORDER = ["forecast", "report", "compare", "health_advice", "history", "current_aqi", "explain"]
TIMES = ["now", "today", "yesterday", "last_24h", "last_7d"]

TIME_PATTERNS = [
    ("last_7d", r"\b(last|past|previous) (7|seven) days\b|\b(this|last|past) week\b|\bweekly\b|\bover the week\b"),
    ("last_24h", r"\b(last|past) (24|twenty[- ]four) hours?\b|\blast night\b|\bovernight\b|\bpast day\b"),
    ("yesterday", r"\byesterday\b"),
    ("today", r"\btoday\b|\bthis (morning|afternoon|evening)\b|\bearlier\b"),
    ("now", r"\b(right )?now\b|\bcurrent(ly)?\b|\bat the moment\b|\bat present\b"),
]
GROUPS = [("respiratory", r"\basthma\w*|\bcopd\b|\blung\b|\brespiratory\b|\ballerg\w*"),
          ("heart", r"\bheart\b|\bcardiac\b"), ("child", r"\bchild\w*|\bkids?\b|\bbab(y|ies)\b|\btoddler\w*"),
          ("elderly", r"\belderly\b|\bseniors?\b|\bold (people|age)\b|\bgrand(parents|mother|father)\b"),
          ("pregnant", r"\bpregnan\w+")]
ACTIVITIES = [("exercise", r"\bjog\w*|\brun\b|\brunning\b|\bexercis\w+|\bworkout\b|\bsports?\b|\bfootball\b|\bcricket\b|\bcycling\b|\bpractice\b"),
              ("event", r"\bevents?\b|\bfest\b|\bfunction\b|\bassembly\b|\bsports day\b"),
              ("outdoors", r"\boutside\b|\boutdoors?\b|\bgo out\b|\bwalk\w*|\bplay\b")]
POLLUTANT_PAT = [("pm25", r"\bpm ?2\.?5\b"), ("pm10", r"\bpm ?10\b"), ("no2", r"\bno2\b|\bnitrogen dioxide\b")]

RX = {
    "forecast": r"\bforecast\b|\bpredict\w*|\btomorrow\b|\btonight\b|\bnext (few )?(hours?|days?)\b|\bwill (the )?(air|aqi|pollution)\b",
    "report": r"\breports?\b|\bsummar(y|ise|ize)\b|\bdownload\b",
    "compare": r"\bcompar\w+|\bversus\b|\bvs\.?\b|\b(better|worse|cleaner|more polluted|less polluted) than\b",
    "health": r"\bsafe\b|\bunsafe\b|\bshould (i|we)\b|\bcan (i|we)\b|\bis it (ok|okay|fine)\b|\bokay\b|\bmasks?\b|\bn95\b|\brespirator\b|\bgo(ing)? out\b|\bavoid\b|\boutside\b|\boutdoors?\b|\bhealth\b|\bwindows?\b|\bpurifier\b|\bbreath\w*|\bcough\w*",
    "history_kw": r"\btrend\b|\bhistor\w+|\bso far\b|\bpeak\b|\bworst\b|\bbest\b|\bhighest\b|\blowest\b|\baverage\b|\bearlier\b|\bimprov\w+|\bgetting (better|worse)\b",
    "current": r"\baqi\b|\bair quality\b|\bpollution\b|\bpollutants?\b|\bhow('s| is) the air\b|\bair like\b|\bsmog\b|\blevels?\b|\breadings?\b|\bpm ?2\.?5\b|\bpm ?10\b|\bno2\b",
    "explain": r"\bwhat('s| is| are| does)\b|\bmeaning\b|\bmean\b|\bstands? for\b|\bdifference between\b|\bexplain\b|\bdefine\b|\bwhy\b|\bcauses?\b|\bsources?\b|\bhow (is|are|do|does) .*(calculated|computed|measured)\b|\bwhich pollutants?\b|\btypes? of pollut\w+|\bhow (do|can|to) (i )?(protect|reduce)\b|\bdo(es)? (a )?masks? (help|work)\b|\bofficial\b|\bsensors?\b",
    "now_signal": r"\bnow\b|\bcurrent\w*\b|\btoday\b|\bright now\b|\blevels?\b|\breadings?\b|\bat the moment\b",
    "domain": r"\bair\b|\baqi\b|\bpollut\w*|\bpm ?\d|\bsmog\b|\bmask\b|\bbreath\w*|\bno2\b",
    "oos": r"\bweather\b|\btemperature\b|\brain\b|\bnews\b|\bminister\b|\bscore\b|\bmovie\b",
}


@dataclass
class NLU:
    intents: list = field(default_factory=list)
    location: str | None = None
    locations: list = field(default_factory=list)
    times: list = field(default_factory=list)
    pollutant: str | None = None
    group: str | None = None
    activity: str | None = None
    unknown_location: str | None = None
    followup: bool = False
    special: str | None = None      # greeting | thanks | forget | profile_update | out_of_scope | unclear
    remember: bool = False
    confidence: float = 0.9
    source: str = "rules"


def _find(patterns, t):
    hits = []
    for name, pat in patterns:
        m = re.search(pat, t)
        if m:
            hits.append((m.start(), name))
    return [n for _, n in sorted(hits)]


def parse_rules(text: str, cfg, has_context: bool = False) -> NLU:
    t = text.lower().strip()
    n = NLU()
    if re.search(r"\b(forget (me|my)|delete my (data|profile)|reset my (profile|data))\b", t):
        n.special = "forget"; return n
    if re.fullmatch(r"(hi|hello|hey|namaste|good (morning|afternoon|evening))[ !.]*", t):
        n.special = "greeting"; return n
    if re.search(r"\b(thanks|thank you|thx)\b", t) and len(t.split()) <= 5:
        n.special = "thanks"; return n

    # slots
    for loc, aliases in cfg.locations.items():
        pos = [m.start() for a in aliases + [loc.lower()] for m in re.finditer(rf"\b{re.escape(a)}\b", t)]
        if pos:
            n.locations.append((min(pos), loc))
    n.locations = [l for _, l in sorted(n.locations)]
    n.location = n.locations[0] if n.locations else None
    for m in re.finditer(r"\b(?:at|in|near|around)\s+((?:[A-Z][\w']*)(?:\s+[A-Z][\w']*)*)", text):
        cand = m.group(1).lower()
        known = [a for al in cfg.locations.values() for a in al] + [l.lower() for l in cfg.locations]
        if cand not in known and not any(cand.startswith(k) for k in known):
            n.unknown_location = m.group(1)
    n.times = _find(TIME_PATTERNS, t)
    n.pollutant = (_find(POLLUTANT_PAT, t) or [None])[0]
    n.group = (_find(GROUPS, t) or [None])[0]
    n.activity = (_find(ACTIVITIES, t) or [None])[0]
    n.remember = bool(re.search(r"\b(remember|save|always)\b", t))

    if re.search(RX["oos"], t) and not re.search(RX["domain"], t):
        n.special, n.confidence = "out_of_scope", 0.8
        return n

    # intents
    found = {
        "forecast": re.search(RX["forecast"], t), "report": re.search(RX["report"], t),
        "compare": re.search(RX["compare"], t), "health_advice": re.search(RX["health"], t),
        "history": re.search(RX["history_kw"], t) or any(x in ("yesterday", "last_24h", "last_7d") for x in n.times),
        "current_aqi": re.search(RX["current"], t),
        "explain": re.search(RX["explain"], t) and (not re.search(RX["now_signal"], t) or re.search(r"\bwhy\b", t)),
    }
    if re.search(r"\bwhy\b", t) and re.search(RX["current"], t):
        found["explain"] = True
    intents = [i for i in INTENT_ORDER if found.get(i)]
    if not re.search(r"\bcompar\w+|\bversus\b|\bvs\.?\b", t) and (
            ({"current_aqi", "history"} & set(intents)) and (len(set(n.times)) >= 2 or len(n.locations) >= 2)):
        intents.insert(0, "compare")
    if "compare" in intents:
        intents = [i for i in intents if i not in ("history", "current_aqi")]
    if "history" in intents and "now" not in n.times and "current_aqi" in intents:
        intents.remove("current_aqi")
    if "history" in intents and "now" in n.times and not (set(n.times) & {"today", "yesterday", "last_24h", "last_7d"}) \
            and not re.search(r"\btrend\b", t):      # "highest right now" is a live question, not a history one
        intents = [i for i in intents if i != "history"]
        if "current_aqi" not in intents:
            intents.append("current_aqi")
    why = bool(re.search(r"\bwhy\b", t))
    if "explain" in intents and not why:
        intents = [i for i in intents if i not in ("current_aqi", "history")]
    if "forecast" in intents:        # we can only answer forecasts via the forecast tool (or its fallback)
        intents = ["forecast"]
    elif "report" in intents:
        intents = ["report"]
    if "history" in intents and "explain" in intents and re.search(r"\bwhat (is|are)\b", t):
        intents.remove("history")
    n.intents = intents

    if not intents:
        if has_context and (n.times or n.locations or n.pollutant):
            n.followup, n.confidence = True, 0.6
        elif re.search(r"\bi (have|am|'m)\b", t) and n.group and not t.endswith("?"):
            n.special = "profile_update"
        elif re.search(RX["oos"], t) or not re.search(RX["domain"], t):
            n.special, n.confidence = "out_of_scope", 0.8
        else:
            n.special, n.confidence = "unclear", 0.3
    return n


NLU_PROMPT = """You are the language-understanding step of an air-quality assistant for a college campus.
Return ONLY JSON: {"intents": [...], "locations": [...], "times": [...], "pollutant": null, "group": null, "activity": null, "followup": false, "confidence": 0.0}
intents from: forecast, report, compare, health_advice, history, current_aqi, explain (may be empty).
times from: now, today, yesterday, last_24h, last_7d.  pollutant from: pm25, pm10, no2.
group from: respiratory, heart, child, elderly, pregnant.  activity from: exercise, event, outdoors.
Known locations: %s. Use [] if none. Do not invent values."""


def parse_llm(llm, text: str, cfg, has_context: bool):
    """LLM parse with validation. Returns (NLU, error|None). Caller falls back to rules on error."""
    base = parse_rules(text, cfg, has_context)
    if base.special in ("greeting", "thanks", "forget", "profile_update"):
        return base, None
    try:
        raw_text = llm.complete(NLU_PROMPT % list(cfg.locations), text, json_mode=True)
        start, end = raw_text.find("{"), raw_text.rfind("}")      # tolerate code fences or extra words around the JSON
        out = json.loads(raw_text[start:end + 1])
        intents = [i for i in out.get("intents", []) if i in INTENT_ORDER]
        times = [x for x in out.get("times", []) if x in TIMES]
        locs = [l for l in out.get("locations", []) if l in cfg.locations]
        conf = float(out.get("confidence", 0.7))
        assert isinstance(out.get("intents", []), list)
    except Exception as e:  # malformed JSON / schema violation -> recover with rules
        return base, f"llm_nlu_invalid: {e}"
    n = NLU(intents=[i for i in INTENT_ORDER if i in intents], locations=locs, location=locs[0] if locs else None,
            times=times, pollutant=out.get("pollutant") if out.get("pollutant") in ("pm25", "pm10", "no2") else None,
            group=out.get("group") if out.get("group") in [g for g, _ in GROUPS] else None,
            activity=out.get("activity") if out.get("activity") in [a for a, _ in ACTIVITIES] else None,
            followup=bool(out.get("followup")), confidence=conf, source="llm",
            unknown_location=base.unknown_location, remember=base.remember)
    if not n.intents and not n.followup:
        n.special = base.special or "unclear"
    return n, None
