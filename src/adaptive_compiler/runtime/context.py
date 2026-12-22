"""Thread-safe, append-only execution context for a single task run.

Records node outputs, token telemetry, and accumulated evidence.
Upstream outputs are immutable once written — enabling selective replanning
in Phase 7 without re-executing valid cached nodes.
"""

from __future__ import annotations

import threading
from typing import Any

from adaptive_compiler.domain.models import (
    ExecutionGraphModel,
    ExecutionTrace,
    NodeRecord,
    TaskProfile,
)
from adaptive_compiler.domain.rag_models import EvidenceChunk


class ContextWriteError(RuntimeError):
    """Raised when attempting to overwrite an already-written node output."""


class ExecutionContext:
    """Mutable but append-only state container for one task execution.

    Thread-safe: a single lock guards all mutations so that concurrent
    asyncio tasks writing their outputs do not race.
    """

    def __init__(self, task_id: str, profile: TaskProfile) -> None:
        self.task_id = task_id
        self.profile = profile

        # Keyed by node_id; immutable after first write.
        self._node_outputs: dict[str, Any] = {}
        # Accumulated token counts across all LLM calls.
        self._token_ledger: dict[str, int] = {
            "prompt": 0,
            "completion": 0,
            "total": 0,
        }
        # Retrieved evidence chunks, deduplicated by chunk_id.
        self._evidence_store: dict[str, EvidenceChunk] = {}

        self._llm_call_count: int = 0
        self._retrieval_round_count: int = 0

        self._node_records: list[NodeRecord] = []
        self._replan_count: int = 0

        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Node output management
    # ------------------------------------------------------------------

    def add_output(self, node_id: str, payload: dict[str, Any]) -> None:
        """Record the output of a completed node.

        Raises ContextWriteError if node_id already has an output.
        """
        with self._lock:
            if node_id in self._node_outputs:
                raise ContextWriteError(
                    f"Output for node '{node_id}' has already been recorded. "
                    "Overwriting cached results is not permitted."
                )
            self._node_outputs[node_id] = payload

    def get_output(self, node_id: str) -> Any:
        """Retrieve the recorded output for a node.

        Raises KeyError if the node has not yet completed.
        """
        with self._lock:
            if node_id not in self._node_outputs:
                raise KeyError(
                    f"No output recorded for node '{node_id}'. "
                    "The node may not have completed yet."
                )
            return self._node_outputs[node_id]

    def has_output(self, node_id: str) -> bool:
        """Return True if a node has already written its output."""
        with self._lock:
            return node_id in self._node_outputs

    def all_outputs(self) -> dict[str, Any]:
        """Return a shallow copy of all recorded node outputs."""
        with self._lock:
            return dict(self._node_outputs)

    # ------------------------------------------------------------------
    # Token telemetry
    # ------------------------------------------------------------------

    def add_tokens(
        self,
        prompt: int,
        completion: int,
        total: int | None = None,
    ) -> None:
        """Thread-safely accumulate token usage from one LLM call."""
        with self._lock:
            self._token_ledger["prompt"] += prompt
            self._token_ledger["completion"] += completion
            if prompt == 0 and completion == 0 and total is not None:
                self._token_ledger["total"] += max(total, 0)
            else:
                split_sum = prompt + completion
                self._token_ledger["total"] += (
                    max(total, split_sum) if total is not None else split_sum
                )
            self._llm_call_count += 1

    @property
    def token_ledger(self) -> dict[str, int]:
        """Return a snapshot of the current token counts."""
        with self._lock:
            return dict(self._token_ledger)

    @property
    def llm_call_count(self) -> int:
        with self._lock:
            return self._llm_call_count

    # ------------------------------------------------------------------
    # Evidence store
    # ------------------------------------------------------------------

    def add_evidence(self, chunks: list[EvidenceChunk]) -> None:
        """Accumulate retrieved evidence chunks, deduplicating by chunk_id."""
        with self._lock:
            for chunk in chunks:
                if chunk.chunk_id not in self._evidence_store:
                    self._evidence_store[chunk.chunk_id] = chunk
            self._retrieval_round_count += 1

    @property
    def evidence(self) -> list[EvidenceChunk]:
        """Return all accumulated evidence chunks."""
        with self._lock:
            return list(self._evidence_store.values())

    @property
    def retrieval_round_count(self) -> int:
        with self._lock:
            return self._retrieval_round_count

    # ------------------------------------------------------------------
    # Node record (for trace)
    # ------------------------------------------------------------------

    def record_node(self, record: NodeRecord) -> None:
        """Append a node execution record to the trace."""
        with self._lock:
            self._node_records.append(record)

    # ------------------------------------------------------------------
    # Trace assembly
    # ------------------------------------------------------------------

    @property
    def node_records(self) -> list[NodeRecord]:
        """Return all recorded node execution records (snapshot)."""
        with self._lock:
            return list(self._node_records)

    @property
    def replan_count(self) -> int:
        """Return the number of replanning cycles that have occurred."""
        return self._replan_count

    def increment_replan(self) -> None:
        """Increment the replanning cycle counter."""
        with self._lock:
            self._replan_count += 1

    def to_trace(
        self,
        graph_snapshot: ExecutionGraphModel,
        success: bool,
        replan_count: int = 0,
        total_duration_seconds: float = 0.0,
    ) -> ExecutionTrace:
        """Assemble the immutable ExecutionTrace from accumulated context state."""
        with self._lock:
            return ExecutionTrace(
                task_id=self.task_id,
                profile=self.profile,
                graph_snapshot=graph_snapshot,
                node_records=list(self._node_records),
                total_prompt_tokens=self._token_ledger["prompt"],
                total_completion_tokens=self._token_ledger["completion"],
                total_tokens=self._token_ledger["total"],
                total_llm_calls=self._llm_call_count,
                total_retrieval_rounds=self._retrieval_round_count,
                total_duration_seconds=total_duration_seconds,
                replan_count=replan_count,
                success=success,
            )
