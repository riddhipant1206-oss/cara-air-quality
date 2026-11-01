"""CARA orchestration. Nodes are plain functions state -> partial update, so the same topology runs on LangGraph
(if installed) or on the tiny built-in executor (used for offline tests).

understand -> decide -> [clarify/direct -> finalize] | plan -> execute -> recover -(retry/fallback)-> execute
           -> respond -> verify -(ungrounded)-> respond(template) -> oversight -> finalize
"""
from __future__ import annotations
import json
import os
import time
from typing import TypedDict

import pandas as pd

from . import dialogue, nlu as nlu_mod, planner, respond
from .config import Config
from .data_layer import AirDataStore, load_readings
from .llm import get_llm, LLMError
from .memory import Session, UserMemory
from .rag import Retriever
from .tools import Tools, ToolError

END = "__end__"
TRANSIENT = {"injected_fault", "unexpected", "timeout"}


class CaraState(TypedDict, total=False):
    text: str
    session: object
    nlu: object
    decision: dict
    intents: list
    slots: dict
    plan: list
    results: dict
    attempts: dict
    notes: list
    fallbacks: list
    fallback_ids: list
    unresolved: list
    loops: int
    replan: bool
    draft: str
    used_llm: bool
    force_template: bool
    verified: bool
    regen: int
    answer: str
    options: list
    flags: list
    trace: list
    reply: dict


class Cara:
    def __init__(self, cfg: Config | None = None, store=None, tools=None, llm="auto", clock=None):
        self.cfg = cfg or Config()
        clock = clock or self.cfg.now
        self.store = store or AirDataStore(load_readings(self.cfg, clock()), self.cfg)
        self.tools = tools or Tools(self.store, Retriever(self.cfg.kb_dir), self.cfg, clock)
        self.llm = get_llm(self.cfg) if llm == "auto" else llm
        self.users = UserMemory(self.cfg.user_memory_path)
        self.graph = self._build()

    # ---------------- public API ----------------
    def ask(self, text: str, session: Session | None = None) -> dict:
        session = session or Session()
        t0 = time.time()
        out = self.graph.invoke({"text": text, "session": session, "trace": [], "flags": [], "notes": [], "loops": 0,
                                 "fallbacks": [], "unresolved": [], "force_template": False, "regen": 0})
        r = out["reply"]
        r["latency_s"] = round(time.time() - t0, 3)
        return r

    # ---------------- nodes ----------------
    def n_understand(self, s):
        sess = s["session"]
        ctx = bool(sess.last_intents)
        if self.llm:
            n, err = nlu_mod.parse_llm(self.llm, s["text"], self.cfg, ctx)
            tr = [f"NLU(llm)->{n.intents}"] if not err else [f"E1 {err} -> rule-based NLU fallback"]
        else:
            n = nlu_mod.parse_rules(s["text"], self.cfg, ctx)
            tr = [f"NLU(rules)->{n.intents or n.special or 'followup'}"]
        return {"nlu": n, "trace": s["trace"] + tr}

    def n_decide(self, s):
        sess, n = s["session"], s["nlu"]
        pref = self.users.get(sess.user_id)
        d = dialogue.decide(n, sess, pref, self.cfg)
        if d["reason"] == "forget":
            self.users.forget(sess.user_id)
            sess.group = None; sess.last_intents = []; sess.last_slots = {}; sess.turns = []
        if n.remember and d["action"] == "plan":
            upd = {}
            if n.group: upd["sensitive"] = True            # coarse flag only - the condition itself is NOT stored
            if n.location: upd["default_location"] = n.location
            if upd: self.users.update(sess.user_id, **upd)
        upd = {"decision": d, "trace": s["trace"] + [f"decide->{d['action']}" + (f":{d['reason']}" if d.get("reason") else "")]}
        if d["action"] == "plan":
            d["slots"]["query"] = s["text"]
            upd.update(intents=d["intents"], slots=d["slots"])
        else:
            upd.update(answer=d["message"], options=d.get("options", []), intents=[], slots={})
        return upd

    def n_plan(self, s):
        steps = planner.make_plan(s["intents"], s["slots"])
        return {"plan": steps, "results": {}, "attempts": {},
                "trace": s["trace"] + ["plan->" + ",".join(x["tool"] for x in steps)]}

    def n_execute(self, s):
        results, attempts, tr = dict(s["results"]), dict(s["attempts"]), list(s["trace"])
        for st in s["plan"]:
            if st["id"] in results:
                continue
            attempts[st["id"]] = attempts.get(st["id"], 0) + 1
            try:
                args = dict(st["args"])
                if "_from" in args:
                    src = results[args.pop("_from")]
                    if not src["ok"]:
                        raise ToolError("dependency_failed")
                    d = src["data"]
                    args["category_name"] = d["category_now"] or d["category_24h"]
                    if args["category_name"] is None:
                        raise ToolError("insufficient_data", "no valid AQI category")
                if "_labels" in args:
                    labels = args.pop("_labels")
                    for key, lab in zip(("a", "b"), labels):
                        ref = results[args[key][1:]]
                        if not ref["ok"]:
                            raise ToolError("dependency_failed")
                        args[key] = {**ref, "label": lab}
                results[st["id"]] = self.tools.call(st["tool"], **args)
                tr.append(f"exec {st['tool']} ok")
            except ToolError as e:
                results[st["id"]] = {"ok": False, "tool": st["tool"], "error": e.code, "message": str(e)}
                tr.append(f"exec {st['tool']} ERROR {e.code}")
            except Exception as e:  # unexpected failure
                results[st["id"]] = {"ok": False, "tool": st["tool"], "error": "unexpected", "message": str(e)}
                tr.append(f"exec {st['tool']} ERROR unexpected")
        return {"results": results, "attempts": attempts, "trace": tr}

    def n_recover(self, s):
        if not self.cfg.enable_recovery:
            return {"replan": False}
        results, plan = dict(s["results"]), list(s["plan"])
        notes, fb, fb_ids, unresolved, tr = list(s["notes"]), list(s["fallbacks"]), list(s.get("fallback_ids", [])), list(s["unresolved"]), list(s["trace"])
        replan = False
        have = {x["id"] for x in plan}
        for st in list(plan):
            r = results.get(st["id"])
            if r is None:
                continue
            if r["ok"]:
                notes += [w for w in r["warnings"]]          # E4/E5: surface staleness / incompleteness honestly
                continue
            code, loc = r["error"], st["args"].get("location")
            if code in TRANSIENT and s["attempts"][st["id"]] <= self.cfg.max_retries:
                del results[st["id"]]; replan = True; tr.append(f"E3 retry {st['tool']}")
            elif st["tool"] in ("get_forecast", "get_report") and code in ("not_connected",) or (st["tool"] in ("get_forecast", "get_report") and code in TRANSIENT):
                kind = "forecast" if st["tool"] == "get_forecast" else "report"
                if kind not in fb:
                    fb.append(kind)
                    new = ([("cur:%s" % loc, "get_current_aqi", dict(location=loc)), ("trend:%s" % loc, "get_trend", dict(location=loc))]
                           if kind == "forecast" else [("hist:%s:last_7d" % loc, "get_history", dict(location=loc, window="last_7d"))])
                    for sid, tool, args in new:
                        if sid not in have:
                            plan.append({"id": sid, "tool": tool, "args": args, "intent": "history" if kind == "report" else "forecast"})
                            have.add(sid)
                        fb_ids.append(sid)
                    replan = True; tr.append(f"E3 fallback {kind}->data summary")
            elif st["tool"] == "get_history" and code in ("insufficient_data", "too_early") and st["args"]["window"] in ("today", "yesterday"):
                sid = f"hist:{loc}:last_24h"
                if sid not in have:
                    plan.append({"id": sid, "tool": "get_history", "args": dict(location=loc, window="last_24h"), "intent": "history"})
                    have.add(sid)
                    notes.append(f"there wasn't enough data for {st['args']['window']}, so this covers the last 24 hours instead")
                    replan = True; tr.append("E5 history fallback->last_24h")
                results.pop(st["id"], None); plan = [p for p in plan if p["id"] != st["id"]]
            else:
                msg = {"no_recent_data": "no recent readings are available", "insufficient_data": "there isn't enough sensor data"}.get(code, "a data source failed")
                if msg not in unresolved:
                    unresolved.append(msg)
        loops = s["loops"] + 1
        return {"results": results, "plan": plan, "notes": notes, "fallbacks": fb, "fallback_ids": fb_ids,
                "unresolved": unresolved, "replan": replan and loops < 3, "loops": loops, "trace": tr}

    def n_respond(self, s):
        naive = not self.cfg.enable_recovery
        tr = list(s["trace"])
        if self.llm and not s.get("force_template"):
            try:
                txt = respond.compose_llm(self.llm, s, self.cfg)
                return {"draft": txt, "used_llm": True, "trace": tr + ["respond(llm)"]}
            except LLMError as e:
                tr.append(f"E1 llm_response_failed -> template ({e})")
        return {"draft": respond.compose_template(s, self.cfg, naive), "used_llm": False, "trace": tr + ["respond(template)"]}

    def n_verify(self, s):
        if not self.cfg.enable_verify:
            return {"verified": True}
        bad = respond.ungrounded_numbers(s["draft"], s)
        if not bad:
            return {"verified": True, "trace": s["trace"] + ["verify ok"]}
        return {"verified": False, "force_template": True, "regen": s["regen"] + 1,
                "flags": s["flags"] + [f"ungrounded_numbers:{bad}"],
                "trace": s["trace"] + [f"E6 ungrounded numbers {bad} -> regenerate from template"]}

    def n_oversight(self, s):
        text, flags = s["draft"], list(s["flags"])
        if self.cfg.enable_oversight:
            aqis = [v["data"].get(k) for v in s["results"].values() if v.get("ok") for k in ("aqi_now", "aqi_24h", "aqi")
                    if isinstance(v.get("data"), dict) and v["data"].get(k) is not None]
            if aqis and max(aqis) > 300:
                text += " " + respond.SEVERE_FOOTER
                flags.append("very_poor_or_severe_air")
            if s.get("unresolved"):
                flags.append("unresolved_data_failure")
        return {"answer": text, "flags": flags}

    def n_finalize(self, s):
        sess, d = s["session"], s["decision"]
        flags = list(s["flags"])
        if self.cfg.enable_oversight and d["action"] == "direct" and d.get("reason") == "out_of_scope":
            flags.append("out_of_scope_query")
        if d["action"] == "plan":
            sess.last_intents, sess.last_slots = s["intents"], {k: v for k, v in s["slots"].items() if k != "query"}
        elif d["action"] == "clarify" and d.get("pending"):
            sess.last_intents = d["pending"]["intents"]
            sess.last_slots = {k: v for k, v in d["pending"]["slots"].items() if k != "query"}
        sess.turns.append({"q": s["text"], "a": s["answer"]})
        reply = {"text": s["answer"], "options": s.get("options", []), "action": d["action"], "intents": s.get("intents", []),
                 "flags": flags, "trace": s["trace"], "tools": [p["tool"] for p in s.get("plan", [])],
                 "results": s.get("results", {}), "plan": s.get("plan", []), "used_llm": s.get("used_llm", False)}
        self._log(sess, s["text"], reply)
        return {"reply": reply}

    def _log(self, sess, q, reply):
        try:
            os.makedirs(self.cfg.log_dir, exist_ok=True)
            rec = {"ts": str(pd.Timestamp.now()), "session": sess.id, "q": q, "a": reply["text"], "action": reply["action"],
                   "intents": reply["intents"], "tools": reply["tools"], "flags": reply["flags"], "trace": reply["trace"]}
            with open(os.path.join(self.cfg.log_dir, "turns.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
            if reply["flags"]:  # human-oversight queue for the administrator
                with open(os.path.join(self.cfg.log_dir, "oversight.jsonl"), "a") as f:
                    f.write(json.dumps(rec) + "\n")
        except OSError:
            pass

    # ---------------- routing + graph ----------------
    @staticmethod
    def r_decide(s): return "n_plan" if s["decision"]["action"] == "plan" else "n_finalize"
    @staticmethod
    def r_recover(s): return "n_execute" if s.get("replan") else "n_respond"
    @staticmethod
    def r_verify(s): return "n_respond" if (not s["verified"] and s["used_llm"] and s["regen"] <= 1) else "n_oversight"

    def _build(self):
        names = ["n_understand", "n_decide", "n_plan", "n_execute", "n_recover", "n_respond", "n_verify", "n_oversight", "n_finalize"]
        fns = {n: getattr(self, n) for n in names}
        simple = {"n_understand": "n_decide", "n_plan": "n_execute", "n_execute": "n_recover", "n_respond": "n_verify",
                  "n_oversight": "n_finalize", "n_finalize": END}
        cond = {"n_decide": (self.r_decide, ["n_plan", "n_finalize"]), "n_recover": (self.r_recover, ["n_execute", "n_respond"]),
                "n_verify": (self.r_verify, ["n_respond", "n_oversight"])}
        try:
            from langgraph.graph import StateGraph, END as LG_END
        except ImportError:
            return _SimpleGraph(fns, simple, cond)
        g = StateGraph(CaraState)
        for n, f in fns.items():
            g.add_node(n, f)
        g.set_entry_point("n_understand")
        for a, b in simple.items():
            g.add_edge(a, LG_END if b == END else b)
        for a, (fn, targets) in cond.items():
            g.add_conditional_edges(a, fn, {t: t for t in targets})
        return g.compile()


class _SimpleGraph:
    """Minimal stand-in with the same semantics as the LangGraph wiring above (used when langgraph isn't installed)."""
    def __init__(self, fns, simple, cond):
        self.fns, self.simple, self.cond = fns, simple, cond

    def invoke(self, state):
        node, steps = "n_understand", 0
        while node != END and steps < 40:
            state = {**state, **(self.fns[node](state) or {})}
            nxt = self.cond[node][0](state) if node in self.cond else self.simple[node]
            node, steps = nxt, steps + 1
        return state
