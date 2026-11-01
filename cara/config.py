import os
from dataclasses import dataclass, field


@dataclass
class Config:
    # --- data (your Google Sheet, "Publish to web" as CSV, or a local CSV; empty = synthetic demo data)
    data_source: str = os.getenv("CARA_DATA", "")
    columns: dict = field(default_factory=lambda: {
        "timestamp": "timestamp", "location": "location",
        "pm25": "pm25", "pm10": "pm10", "no2": "no2"})
    # canonical location name -> lowercase aliases users may type
    locations: dict = field(default_factory=lambda: {"Campus": ["campus", "college", "maitreyi"]})
    stale_after_min: int = 120      # older than this => stale warning
    min_coverage: float = 0.75      # fraction of expected readings needed for a valid average
    # --- knowledge base / logs
    kb_dir: str = os.path.join(os.path.dirname(__file__), "knowledge")
    log_dir: str = os.getenv("CARA_LOG_DIR", "logs")
    # --- LLM (any OpenAI-compatible endpoint: Ollama, Groq, OpenAI, Gemini-compat ...). Empty = offline mode.
    llm_base_url: str = os.getenv("CARA_LLM_BASE_URL", "")
    llm_api_key: str = os.getenv("CARA_LLM_API_KEY", "")
    llm_model: str = os.getenv("CARA_LLM_MODEL", "")
    # --- feature switches (used for the ablation study)
    enable_clarify: bool = True
    enable_recovery: bool = True
    enable_verify: bool = True
    enable_oversight: bool = True
    max_retries: int = 1
    utc_offset_min: int = 330       # sensor timestamps are local time (IST = UTC+5:30); servers run in UTC
    # DEMO ONLY: slide a static CSV forward by whole days so it reaches "now" (keeps dummy data from looking stale).
    # Turn on with CARA_DEMO_SHIFT=1; leave unset when you connect real sensor data.
    demo_shift: bool = os.getenv("CARA_DEMO_SHIFT", "").lower() in ("1", "true", "yes")

    @property
    def default_location(self) -> str:
        return next(iter(self.locations))

    @property
    def user_memory_path(self) -> str:
        return os.path.join(self.log_dir, "user_memory.json")

    def now(self):
        """Current local time as a naive Timestamp (matches the sheet's timestamps even on a UTC server)."""
        import pandas as pd
        return pd.Timestamp.now("UTC").tz_localize(None) + pd.Timedelta(minutes=self.utc_offset_min)
