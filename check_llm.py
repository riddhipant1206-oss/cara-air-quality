"""Run:  python check_llm.py   - tests your language-model settings before you start the app.
Set first (Windows cmd):  set "CARA_LLM_BASE_URL=..."   set "CARA_LLM_API_KEY=..."   set "CARA_LLM_MODEL=..." """
from cara.config import Config
from cara.llm import LLMError, get_llm

cfg = Config()
llm = get_llm(cfg)
if llm is None:
    raise SystemExit("Not configured. Set CARA_LLM_BASE_URL, CARA_LLM_API_KEY and CARA_LLM_MODEL first.")
print("Endpoint:", llm.url, "| model:", cfg.llm_model)
try:
    print("1. Plain reply  :", llm.complete("Reply in one short sentence.", "Say that the connection works."))
    print("2. JSON reply   :", llm.complete('Return only JSON like {"ok": true}.', "Return the JSON now.", json_mode=True))
    print("\nLLM settings work. Now run:  python -m streamlit run app.py")
except LLMError as e:
    print("\nFAILED:", e, "\nCheck the base URL, the key and the model name (copy the model name from your provider's list).")
