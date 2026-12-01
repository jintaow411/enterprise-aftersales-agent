"""Dual-layer memory (sliding window + persistent entity dict) and TTL semantic cache."""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class SessionMemory:
    turns: List[Dict[str, str]] = field(default_factory=list)
    entities: Dict[str, Any] = field(default_factory=dict)
    summary: str = ""


class DualMemoryStore:
    """Prevents long-conversation entity drift by separating structured slots from turn history."""

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max_turns
        self._sessions: Dict[str, SessionMemory] = {}

    def get(self, session_id: str) -> SessionMemory:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionMemory()
        return self._sessions[session_id]

    def update_entities(self, session_id: str, new_entities: Dict[str, Any]) -> Dict[str, Any]:
        mem = self.get(session_id)
        for k, v in new_entities.items():
            if v is not None and v != "":
                mem.entities[k] = v
        return dict(mem.entities)

    def append_turn(self, session_id: str, user_query: str, assistant_answer: str) -> None:
        mem = self.get(session_id)
        mem.turns.append({"role": "user", "content": user_query})
        mem.turns.append({"role": "assistant", "content": assistant_answer})
        max_msgs = self.max_turns * 2
        if len(mem.turns) > max_msgs:
            overflow = mem.turns[:-max_msgs]
            mem.turns = mem.turns[-max_msgs:]
            # Compress overflow into compact rolling summary
            snippets = [f"{m['role']}:{m['content'][:40]}" for m in overflow[-4:]]
            mem.summary = " | ".join(snippets)


class SemanticCache:
    """Lightweight TTL cache for pure policy Q&A (bypassed for dynamic order/tool queries)."""

    def __init__(self, ttl_seconds: int = 600) -> None:
        self.ttl_seconds = ttl_seconds
        self._store: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    @staticmethod
    def _normalize(query: str) -> str:
        return "".join(query.strip().lower().split())

    def get(self, version: str, query: str) -> Optional[Dict[str, Any]]:
        key = f"{version}::{self._normalize(query)}"
        entry = self._store.get(key)
        if not entry:
            return None
        expires_at, payload = entry
        if time.time() > expires_at:
            self._store.pop(key, None)
            return None
        return dict(payload)

    def set(self, version: str, query: str, payload: Dict[str, Any]) -> None:
        key = f"{version}::{self._normalize(query)}"
        self._store[key] = (time.time() + self.ttl_seconds, dict(payload))

    def clear(self) -> None:
        self._store.clear()
