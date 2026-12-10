"""In-memory multi-turn session store for the portfolio Agent (Phase 1b).

Each session maps a ``session_id`` to the full message history of that
conversation. The agent restores this history before every turn, which is what
lets questions like "what tool did you just use?" refer back to earlier turns.

Design notes
------------
* Plain in-memory dict + ``threading.Lock``. FastAPI sync routes run in a
  thread pool, so reads/writes must be guarded.
* Two eviction policies keep memory bounded:
    - ``ttl_seconds``: a session not touched for this long is dropped.
    - ``max_turns``: only the most recent N user turns (and everything after
      the N-th-from-last user message) are kept. The cut is made at a user
      message boundary so an assistant ``tool_calls`` message is never
      separated from its matching ``tool`` result messages.
* Fully self-contained: no Redis / no filesystem, no dependency on ``tools.py``.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 1800  # 30 minutes of inactivity
DEFAULT_MAX_TURNS = 20  # keep the latest 20 user turns


@dataclass
class Session:
    messages: list[dict] = field(default_factory=list)
    updated_at: float = field(default_factory=time.time)


class SessionStore:
    """Thread-safe, TTL-bounded store of per-session message histories."""

    def __init__(
        self,
        ttl_seconds: int = DEFAULT_TTL_SECONDS,
        max_turns: int = DEFAULT_MAX_TURNS,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_turns = max_turns
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()

    # ---- public API ---------------------------------------------------
    def get(self, session_id: Optional[str]) -> list[dict]:
        """Return a copy of the session's history, or [] if absent/expired."""
        if not session_id:
            return []
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return []
            if self._expired(session):
                logger.info("[Session] %s expired, dropping it.", session_id)
                del self._sessions[session_id]
                return []
            session.updated_at = time.time()
            # Copy so the caller cannot mutate stored state in place.
            return [dict(m) for m in session.messages]

    def set(self, session_id: Optional[str], messages: list[dict]) -> None:
        """Replace the session's history with ``messages`` (trimmed to limit)."""
        if not session_id:
            return
        trimmed = self._trim(messages)
        with self._lock:
            existing = self._sessions.get(session_id)
            if existing is None:
                existing = Session()
                self._sessions[session_id] = existing
            existing.messages = [dict(m) for m in trimmed]
            existing.updated_at = time.time()

    def clear(self, session_id: Optional[str]) -> None:
        """Forget a session entirely (used by the /reset route)."""
        if not session_id:
            return
        with self._lock:
            self._sessions.pop(session_id, None)

    def prune(self) -> int:
        """Drop all expired sessions; return how many were removed."""
        now = time.time()
        removed = 0
        with self._lock:
            for sid in list(self._sessions):
                if now - self._sessions[sid].updated_at > self.ttl_seconds:
                    del self._sessions[sid]
                    removed += 1
        return removed

    def stats(self) -> dict:
        """Small observability helper (turn counts per active session)."""
        with self._lock:
            return {
                "active_sessions": len(self._sessions),
                "turns_per_session": {
                    sid: sum(1 for m in s.messages if m.get("role") == "user")
                    for sid, s in self._sessions.items()
                },
            }

    # ---- internals ----------------------------------------------------
    def _expired(self, session: Session) -> bool:
        return time.time() - session.updated_at > self.ttl_seconds

    def _trim(self, messages: list[dict]) -> list[dict]:
        """Keep at most ``max_turns`` user turns, cutting at a user boundary."""
        user_indices = [
            i for i, m in enumerate(messages) if m.get("role") == "user"
        ]
        if len(user_indices) <= self.max_turns:
            return list(messages)
        # Start from the (max_turns)-th-from-last user message.
        start = user_indices[-self.max_turns]
        return list(messages[start:])


# Module-level singleton so app.py and agent.py share one store.
_store: Optional[SessionStore] = None


def get_session_store() -> SessionStore:
    global _store
    if _store is None:
        _store = SessionStore()
    return _store
