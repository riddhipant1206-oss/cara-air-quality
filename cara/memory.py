"""Session memory (per chat, in RAM) and user memory (persistent, coarse and privacy-minimal)."""
from __future__ import annotations
import json
import os
import uuid
from dataclasses import dataclass, field


@dataclass
class Session:
    user_id: str = "anon"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    turns: list = field(default_factory=list)       # [{"q":..., "a":...}]
    last_intents: list = field(default_factory=list)
    last_slots: dict = field(default_factory=dict)
    group: str | None = None                         # stated for this chat only
    pending: dict | None = None                      # open clarification


class UserMemory:
    """Stores ONLY coarse preferences: {"sensitive": bool, "default_location": str}. No identity, no conditions."""

    def __init__(self, path):
        self.path = path
        self.data = {}
        if os.path.exists(path):
            with open(path) as f:
                self.data = json.load(f)

    def get(self, user_id):
        return self.data.get(user_id, {})

    def update(self, user_id, **kw):
        self.data.setdefault(user_id, {}).update(kw)
        self._save()

    def forget(self, user_id):
        self.data.pop(user_id, None)
        self._save()

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "w") as f:
                json.dump(self.data, f)
        except OSError:      # read-only hosting: keep working, just don't persist
            pass
