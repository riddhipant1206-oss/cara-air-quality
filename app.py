"""Streamlit chat UI - run locally with `streamlit run app.py` or deploy on Streamlit Community Cloud.
Settings (CARA_DATA, CARA_LLM_BASE_URL, CARA_LLM_API_KEY, CARA_LLM_MODEL, CARA_LLM_DAILY_CAP) come from
environment variables / Streamlit secrets. If a language model is configured it is used, with a daily cap;
when the cap is reached (or the model fails) the app answers in rule-based mode."""
import datetime
import os
import uuid

import streamlit as st

from cara.graph import Cara
from cara.memory import Session

MAX_USER_MESSAGES, MAX_CHARS = 30, 300
DAILY_LLM_CAP = int(os.getenv("CARA_LLM_DAILY_CAP", "300"))   # language-model calls per day for the whole app

st.set_page_config(page_title="CARA - Campus Air Quality Assistant")
st.title("CARA - Campus Air Quality Assistant")
st.caption("Ask about the air on campus: current AQI, trends, comparisons and health tips. General guidance, not medical advice.")


@st.cache_resource(ttl=600)      # reload sensor data every 10 minutes
def get_bots():
    main = Cara()
    rules = Cara(main.cfg, store=main.store, tools=main.tools, llm=None)   # same data, no language model
    return main, rules


@st.cache_resource
def usage():
    return {"day": None, "n": 0}


main_bot, rules_bot = get_bots()
u = usage()
today = datetime.date.today().isoformat()
if u["day"] != today:
    u["day"], u["n"] = today, 0
llm_on = main_bot.llm is not None and u["n"] < DAILY_LLM_CAP
st.caption("Mode: " + ("language-model assisted" if llm_on else "rule-based"))

if "session" not in st.session_state:
    st.session_state.session = Session(user_id=uuid.uuid4().hex)   # one private session per visitor
    st.session_state.chat = []
for role, text in st.session_state.chat:
    st.chat_message(role).write(text)

n_user = sum(1 for r, _ in st.session_state.chat if r == "user")
if n_user >= MAX_USER_MESSAGES:
    st.info("Message limit reached for this chat. Refresh the page to start a new one.")
elif q := st.chat_input("Ask about the air on campus..."):
    q = q[:MAX_CHARS]
    st.chat_message("user").write(q)
    if llm_on:
        u["n"] += 1
    r = (main_bot if llm_on else rules_bot).ask(q, st.session_state.session)
    msg = r["text"] + ("\n\nTry: " + " | ".join(r["options"]) if r["options"] else "")
    st.chat_message("assistant").write(msg)
    st.session_state.chat += [("user", q), ("assistant", msg)]
