"""Minimal OpenAI-compatible chat client (works with Ollama, Groq, OpenAI, OpenRouter, Gemini-compat endpoints)."""
import json
import urllib.error
import urllib.request


class LLMError(Exception):
    pass


class OpenAICompatLLM:
    def __init__(self, base_url, api_key, model, timeout=30):
        base = base_url.strip().rstrip("/")
        if base.endswith("/chat/completions"):          # tolerate a full endpoint URL
            base = base[: -len("/chat/completions")]
        self.url = base + "/chat/completions"
        self.key, self.model, self.timeout = (api_key or "").strip(), model.strip(), timeout

    def _post(self, body):
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "cara-air-quality/1.0",       # Groq/Cloudflare rejects the default Python-urllib agent
            "Authorization": f"Bearer {self.key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            e.detail = e.read().decode("utf-8", "ignore")[:300]   # keep the provider's error message
            raise

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        body = {"model": self.model, "temperature": 0.2,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        try:
            if json_mode:
                try:
                    out = self._post({**body, "response_format": {"type": "json_object"}})
                except urllib.error.HTTPError as e:
                    if e.code != 400:      # some providers reject response_format: retry without it
                        raise
                    out = self._post(body)
            else:
                out = self._post(body)
        except urllib.error.HTTPError as e:
            raise LLMError(f"HTTP {e.code}: {getattr(e, 'detail', e.reason)}") from e
        except Exception as e:  # network, auth, bad JSON ...
            raise LLMError(str(e)) from e
        if not out or not str(out).strip():
            raise LLMError("empty response from the model")
        return str(out).strip()


def get_llm(cfg):
    if cfg.llm_base_url and cfg.llm_model:
        return OpenAICompatLLM(cfg.llm_base_url, cfg.llm_api_key, cfg.llm_model)
    return None
