"""Bounded in-memory conversation history per session (swap for Redis in multi-replica setups)."""

from __future__ import annotations

import threading
from collections import OrderedDict

from rag_chatbot.schemas import Turn


class SessionStore:
    def __init__(self, max_turns: int, max_sessions: int = 1000) -> None:
        self._max_turns = max_turns
        self._max_sessions = max_sessions
        self._data: OrderedDict[str, list[Turn]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str) -> list[Turn]:
        with self._lock:
            return list(self._data.get(session_id, []))

    def append(self, session_id: str, turn: Turn) -> None:
        if self._max_turns == 0:
            return
        with self._lock:
            turns = self._data.setdefault(session_id, [])
            turns.append(turn)
            del turns[: -self._max_turns]
            self._data.move_to_end(session_id)
            while len(self._data) > self._max_sessions:
                self._data.popitem(last=False)

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._data.pop(session_id, None)
