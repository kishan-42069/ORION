"""Structured execution log persistence under ~/.orion/logs/runs.jsonl."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class RunLogEntry(BaseModel):
    """Serializable summary + node trace for one ORION execution run."""

    task_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    query: str
    model: str
    status: str
    route: str = "UNKNOWN"
    retrieval_strategy: str = "NONE"
    dag_node_count: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_llm_calls: int = 0
    total_duration_seconds: float = 0.0
    final_answer: str = ""
    citations: list[dict[str, Any]] = Field(default_factory=list)
    uncertainty_level: str = "none"
    nodes: list[dict[str, Any]] = Field(default_factory=list)


class RunLogger:
    """Append-only JSONL execution logger for `orion logs` inspection."""

    def __init__(self, log_path: Path) -> None:
        self._path = log_path

    @property
    def path(self) -> Path:
        return self._path

    def append(self, entry: RunLogEntry) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as f:
            f.write(entry.model_dump_json() + "\n")

    def list_runs(
        self,
        *,
        limit: int = 20,
        task_id: str | None = None,
    ) -> list[RunLogEntry]:
        if not self._path.is_file():
            return []
        entries: list[RunLogEntry] = []
        for line in self._path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = RunLogEntry.model_validate_json(line)
            except Exception:
                continue
            if task_id and entry.task_id != task_id and not entry.task_id.startswith(task_id):
                continue
            entries.append(entry)
        entries.reverse()
        return entries[:limit]

    def clear(self) -> None:
        if self._path.is_file():
            self._path.unlink()
