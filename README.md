# CARA - Conversational Agentic Retrieval Assistance (AERIA-AI, Track II)

Prototype of the Track II methodology: query understanding -> dialogue manager -> planner -> tool layer (+RAG) ->
error recovery -> grounded response -> verification -> human-oversight log.

## Run
    pip install -r requirements.txt
    python cli.py                       # offline mode (rule-based NLU + template answers, synthetic demo data)
    python -m unittest tests.test_cara  # 14 tests
    python -m eval.evaluate             # labelled-query check + fault-injection experiments -> eval/results.json
    streamlit run app.py                # chat UI

## Plug in YOUR data (edit nothing in the code - use env vars / Config)
    CARA_DATA="<published-Google-Sheet CSV url or local .csv>"
Dummy data for now: `CARA_DATA="dummy_data.csv"` and `CARA_DEMO_SHIFT=1` (slides the file forward by whole days so it never looks stale).
When your real sheet is ready: set CARA_DATA to its CSV link and REMOVE CARA_DEMO_SHIFT.
Columns expected: timestamp, pm25, pm10, no2 (and optionally location). Rename via `Config.columns`.
Set campus sensor names in `Config.locations` (default: a single "Campus" node).

## Plug in an LLM (optional; any OpenAI-compatible endpoint)
    CARA_LLM_BASE_URL=http://localhost:11434/v1   CARA_LLM_MODEL=llama3.1   CARA_LLM_API_KEY=ollama
The LLM is used only for (1) language understanding (validated JSON, falls back to rules) and (2) wording the answer
(numbers re-checked against tool outputs; falls back to templates). AQI maths is plain code in `cara/aqi.py`.

## Hooks for the other tracks
`Tools(forecast_provider=fn, report_provider=fn)` - connect Track I (forecast) and Track III (reports). Until then CARA
says so and degrades gracefully.

## Deploy (Streamlit Community Cloud)
Push this folder's CONTENTS to a GitHub repo (app.py at the repo root) -> share.streamlit.io -> Create app -> main file `app.py`
-> Advanced settings -> Secrets (TOML):  CARA_DATA = "<csv url>"  (+ optional CARA_LLM_* lines). Never commit keys.
`requirements.txt` omits langgraph on purpose: test it locally first (`pip install langgraph`), then add the line.

## Known limits / TODO before you rely on it
- Not run on real sensor data or with a real LLM yet. LangGraph wiring and app.py were not executed in the build sandbox.
- AQI top-band upper limits and the knowledge-base advisory lines must be verified against your Arduino code / cited sources.
- Retrieval is TF-IDF; dense embeddings are the planned ablation. Evaluation so far is functional, not a user study.
