"""A disk cache in front of any LLMClient, for deterministic (temperature 0) calls."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from threading import Lock

import numpy as np

from ..interfaces.llm_client import LLMClient
from ..prompts import SYSTEM_PROMPT


class CachedLLM(LLMClient):
    """Caches chat completions made at temperature 0 in SQLite; everything else goes straight through.

    Useful for the judge: identical answers (common across configurations and runs) are graded once,
    so re-running an evaluation costs nothing for what was already graded. Sampled calls
    (temperature > 0) are never cached: they must stay independent. Hits record no usage.
    """

    def __init__(
        self, inner: LLMClient, path: str | Path, _shared: tuple[sqlite3.Connection, Lock] | None = None
    ) -> None:
        super().__init__(inner.model, inner.usage)
        self.inner, self.path = inner, Path(path)
        if _shared is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, check_same_thread=False)
            connection.execute("CREATE TABLE IF NOT EXISTS chat (key TEXT PRIMARY KEY, reply TEXT NOT NULL)")
            _shared = (connection, Lock())
        self._db, self._lock = _shared
        self.hits = 0

    def _key(self, prompt: str, system: str, json_mode: bool) -> str:
        payload = json.dumps([self.inner.model, system, prompt, json_mode], ensure_ascii=False)
        return hashlib.sha256(payload.encode()).hexdigest()

    def chat(
        self,
        prompt: str,
        label: str,
        system: str = SYSTEM_PROMPT,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> str:
        """Return a cached completion if there is one, else ask the inner client and store its reply."""
        if temperature != 0.0:
            return self.inner.chat(prompt, label, system, json_mode, temperature)
        key = self._key(prompt, system, json_mode)
        with self._lock:
            row = self._db.execute("SELECT reply FROM chat WHERE key = ?", (key,)).fetchone()
        if row is not None:
            self.hits += 1
            return row[0]
        reply = self.inner.chat(prompt, label, system, json_mode, temperature)
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO chat (key, reply) VALUES (?, ?)", (key, reply))
            self._db.commit()
        return reply

    def embed(self, texts: Sequence[str], label: str) -> np.ndarray:
        """Embeddings are not cached."""
        return self.inner.embed(texts, label)

    def with_model(self, model: str) -> CachedLLM:
        """Return a cached client for another model, sharing this cache file and usage counters."""
        return CachedLLM(self.inner.with_model(model), self.path, _shared=(self._db, self._lock))
