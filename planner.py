"""Planner: task decomposition. Maps intents + slots to an ordered list of tool steps (plan templates, bounded and auditable).
Steps may reference earlier results with '$<step id>'."""
from __future__ import annotations


def make_plan(intents, slots):
    loc = slots["location"]
    times = [t for t in (slots.get("times") or []) if t != "now"]
    window = times[0] if times else "last_24h"
    steps, seen = [], set()

    def add(sid, tool, intent, **args):
        if sid not in seen:
            seen.add(sid)
            steps.append({"id": sid, "tool": tool, "args": args, "intent": intent})

    for it in intents:
        if it == "current_aqi":
            add(f"cur:{loc}", "get_current_aqi", it, location=loc)
            add(f"trend:{loc}", "get_trend", it, location=loc)
        elif it == "history":
            add(f"hist:{loc}:{window}", "get_history", it, location=loc, window=window)
        elif it == "health_advice":
            add(f"cur:{loc}", "get_current_aqi", it, location=loc)
            add(f"advice:{loc}", "get_advisory", it, category_name="$cur.category", group=slots.get("group") or "general",
                activity=slots.get("activity") or "outdoors", _from=f"cur:{loc}")
        elif it == "compare":
            ids = []
            for i, (l, t) in enumerate(slots["comparands"]):
                if t == "now":
                    sid = f"cmp{i}:cur:{l}"
                    add(sid, "get_current_aqi", it, location=l)
                else:
                    sid = f"cmp{i}:hist:{l}:{t}"
                    add(sid, "get_history", it, location=l, window=t)
                ids.append((sid, l, t))
            add("compare", "compare_aqi", it, a="$" + ids[0][0], b="$" + ids[1][0],
                _labels=[f"{l} ({t.replace('_', ' ')})" if len({x[1] for x in ids}) == 1 else l for _, l, t in ids])
        elif it == "explain":
            add("kb", "retrieve_knowledge", it, query=slots.get("query", ""))
        elif it == "forecast":
            add(f"fc:{loc}", "get_forecast", it, location=loc)
        elif it == "report":
            add(f"rep:{loc}", "get_report", it, location=loc)
    return steps
