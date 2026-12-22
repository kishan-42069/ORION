"""Persistent multi-turn CLI session store under ~/.orion/sessions/."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class SessionTurn(BaseModel):
    """One user or assistant message in a CLI session."""

    role: str
    content: str
    task_id: str | None = None
    route: str | None = None
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    citations: list[dict[str, Any]] = Field(default_factory=list)
    uncertainty_level: str = "none"
    trace: dict[str, Any] | None = None


class Session(BaseModel):
    """Persistent ORION conversation session."""

    session_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    title: str = "New session"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    turns: list[SessionTurn] = Field(default_factory=list)

    def add_turn(self, turn: SessionTurn) -> None:
        if not self.turns and turn.role == "user" and self.title == "New session":
            raw = turn.content.strip().splitlines()[0]
            self.title = raw[:57] + "..." if len(raw) > 60 else raw
        self.turns.append(turn)
        self.updated_at = datetime.now(UTC).isoformat()


class SessionStore:
    """Disk-backed JSON store for multi-turn interactive sessions."""

    def __init__(self, sessions_dir: Path) -> None:
        self._dir = sessions_dir

    def _path(self, session_id: str) -> Path:
        safe_id = "".join(c for c in session_id if c.isalnum() or c in "-_")
        return self._dir / f"{safe_id}.json"

    def create_session(self, title: str = "New session") -> Session:
        self._dir.mkdir(parents=True, exist_ok=True)
        session = Session(title=title)
        self.save_session(session)
        return session

    def save_session(self, session: Session) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path(session.session_id).write_text(
            session.model_dump_json(indent=2),
            encoding="utf-8",
        )

    def load_session(self, session_id: str) -> Session | None:
        path = self._path(session_id)
        if not path.is_file():
            matches = list(self._dir.glob(f"{session_id}*.json")) if self._dir.is_dir() else []
            if len(matches) == 1:
                path = matches[0]
            else:
                return None
        try:
            return Session.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            return None

    def list_sessions(self, limit: int = 20) -> list[Session]:
        if not self._dir.is_dir():
            return []
        sessions: list[Session] = []
        for path in self._dir.glob("*.json"):
            try:
                sessions.append(Session.model_validate_json(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        sessions.sort(key=lambda s: s.updated_at, reverse=True)
        return sessions[:limit]

    def delete_session(self, session_id: str) -> bool:
        path = self._path(session_id)
        if path.is_file():
            path.unlink()
            return True
        return False
