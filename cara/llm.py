"""Minimal OpenAI-compatible chat client (works with Ollama, Groq, OpenAI, OpenRouter, Gemini-compat endpoints)."""
import json
import urllib.error
import urllib.request


class LLMError(Exception):
    pass


class OpenAICompatLLM:
    def __init__(self, base_url, api_key, model, timeout=30):
        self.url, self.key, self.model, self.timeout = base_url.rstrip("/") + "/chat/completions", api_key, model, timeout

    def _post(self, body):
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]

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
        except Exception as e:  # network, auth, bad JSON ...
            raise LLMError(str(e)) from e
        if not out or not str(out).strip():
            raise LLMError("empty response from the model")
        return str(out).strip()


def get_llm(cfg):
    if cfg.llm_base_url and cfg.llm_model:
        return OpenAICompatLLM(cfg.llm_base_url, cfg.llm_api_key, cfg.llm_model)
    return None
