"""Minimal OpenAI-compatible chat client (works with Ollama, Groq, OpenAI, OpenRouter, Gemini-compat endpoints)."""
import json
import urllib.request


class LLMError(Exception):
    pass


class OpenAICompatLLM:
    def __init__(self, base_url, api_key, model, timeout=30):
        self.url, self.key, self.model, self.timeout = base_url.rstrip("/") + "/chat/completions", api_key, model, timeout

    def complete(self, system: str, user: str, json_mode: bool = False) -> str:
        body = {"model": self.model, "temperature": 0.2,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"]
        except Exception as e:  # network, auth, bad JSON ...
            raise LLMError(str(e)) from e


def get_llm(cfg):
    if cfg.llm_base_url and cfg.llm_model:
        return OpenAICompatLLM(cfg.llm_base_url, cfg.llm_api_key, cfg.llm_model)
    return None
