"""Unified ORION Application Runtime Layer.

Coordinates configuration, telemetry, TaskProfiler, ReasoningCompiler,
AsyncExecutionEngine, Adaptive RAG, Verification, Recovery, and Synthesizer.
CLI commands and interactive sessions invoke this runtime without bypassing ORION.
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import httpx

from adaptive_compiler.adapters.llm import LLMConfig, LLMGateway
from adaptive_compiler.application.config import (
    OrionConfig,
    get_orion_home,
    load_config,
)
from adaptive_compiler.application.run_logger import RunLogEntry, RunLogger
from adaptive_compiler.application.session_store import SessionStore
from adaptive_compiler.compiler.compiler import ReasoningCompiler
from adaptive_compiler.domain.enums import RetrievalNeed, TaskType
from adaptive_compiler.domain.models import (
    Budget,
    ExecutionTrace,
    TaskProfile,
)
from adaptive_compiler.profiler.service import TaskProfiler
from adaptive_compiler.rag.ingestion import ingest_document
from adaptive_compiler.rag.memory_store import (
    InMemoryDocumentStore,
    InMemoryRAGController,
    get_document_store,
)
from adaptive_compiler.rag.query_planner import QueryPlanner
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.engine import AsyncExecutionEngine
from adaptive_compiler.runtime.executors.base import ExecutorServices
from adaptive_compiler.runtime.graph import DAG
from adaptive_compiler.telemetry import async_trace_phase, configure_telemetry

logger = logging.getLogger(__name__)


@dataclass
class RuntimeEvent:
    """Observable lifecycle event emitted to CLI/UI presenters."""

    phase: str
    message: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskExecutionResult:
    """Consolidated outcome of running one task through ORION."""

    task_id: str
    status: str
    profile: TaskProfile
    dag_node_count: int
    final_answer: str
    citations: list[dict[str, Any]]
    uncertainty_level: str
    uncertainty_reasons: list[str]
    injection_warnings: list[str]
    trace: ExecutionTrace | None
    outputs: dict[str, Any] = field(default_factory=dict)


class _SafeProfiler:
    """Fallback wrapper when a local model fails JSON classification on PROFILE nodes."""

    def __init__(self, inner: TaskProfiler, fallback_profile: TaskProfile) -> None:
        self._inner = inner
        self._fallback = fallback_profile

    async def profile(self, raw_task: str, **kwargs: Any) -> TaskProfile:
        try:
            return await self._inner.profile(raw_task=raw_task, **kwargs)
        except Exception:
            return self._fallback


class _NoOpReranker:
    """Pass-through reranker when no external FlagEmbedding model is wired."""

    async def rerank_and_deduplicate(self, query: str, chunks: list[Any]) -> list[Any]:
        del query
        return chunks


def extract_outputs_summary(outputs: dict[str, Any]) -> dict[str, Any]:
    """Extract final_answer, citations, and uncertainty metadata from context outputs."""
    final_answer = ""
    citations: list[dict[str, Any]] = []
    uncertainty_level = "none"
    uncertainty_reasons: list[str] = []
    injection_warnings: list[str] = []

    for payload in outputs.values():
        if isinstance(payload, dict) and "final_answer" in payload:
            final_answer = str(payload.get("final_answer", ""))
            raw_cits = payload.get("citations", [])
            citations = [c for c in raw_cits if isinstance(c, dict)]
            uncertainty_level = str(payload.get("uncertainty_level", "none"))
            uncertainty_reasons = [
                str(r) for r in payload.get("uncertainty_reasons", [])
            ]
            injection_warnings = []

    if not final_answer:
        for payload in outputs.values():
            if isinstance(payload, dict) and "answer" in payload:
                final_answer = str(payload.get("answer", ""))
                break

    return {
        "final_answer": final_answer,
        "citations": citations,
        "uncertainty_level": uncertainty_level,
        "uncertainty_reasons": uncertainty_reasons,
        "injection_warnings": injection_warnings,
    }


class OrionRuntime:
    """Application runtime coordinating ORION's intelligence and infrastructure layers."""

    def __init__(
        self,
        config: OrionConfig | None = None,
        *,
        home_dir: Path | None = None,
        gateway: LLMGateway | None = None,
        document_store: InMemoryDocumentStore | None = None,
        persist_documents: bool = True,
        record_logs: bool = True,
    ) -> None:
        self.home_dir = get_orion_home(home_dir)
        self.config = config or load_config(self.home_dir)
        self.persist_documents = persist_documents
        self.record_logs = record_logs
        self._docs_path = self.home_dir / "documents.json"

        configure_telemetry(
            service_name=self.config.service_name,
            export_endpoint=self.config.telemetry_endpoint,
        )

        self.gateway = gateway or LLMGateway(
            config=LLMConfig(
                model=self.config.model_name,
                api_base=self.config.api_base,
                max_tokens=self.config.max_tokens,
                timeout=self.config.timeout_seconds,
            )
        )

        if document_store is not None:
            self.document_store = document_store
        elif persist_documents:
            self.document_store = InMemoryDocumentStore()
            self.document_store.load_from_file(self._docs_path)
        else:
            self.document_store = get_document_store()

        self.session_store = SessionStore(self.home_dir / "sessions")
        self.run_logger = RunLogger(self.home_dir / "logs" / "runs.jsonl")

    def _emit(
        self,
        on_event: Callable[[RuntimeEvent], None] | None,
        phase: str,
        message: str,
        **detail: Any,
    ) -> None:
        if on_event is not None:
            on_event(RuntimeEvent(phase=phase, message=message, detail=detail))

    async def prepare_task(
        self,
        query: str,
        *,
        sources: list[str] | None = None,
        constraints: dict[str, Any] | None = None,
        budget: Budget | None = None,
        enable_heuristic_gate: bool | None = None,
        no_retrieval: bool = False,
        on_event: Callable[[RuntimeEvent], None] | None = None,
    ) -> tuple[TaskProfile, DAG, Budget]:
        """Profile and compile a task into a validated DAG."""
        self._emit(on_event, "profiling", "Profiling task complexity and retrieval need...")

        effective_budget = budget or Budget(
            max_tokens=self.config.max_tokens,
            max_llm_calls=10,
            max_retrieval_rounds=0 if no_retrieval else 3,
            timeout_seconds=self.config.timeout_seconds,
        )

        fastpath = (
            self.config.enable_heuristic_gate and self.config.enable_heuristic_fastpath
            if enable_heuristic_gate is None
            else enable_heuristic_gate
        )
        profiler = TaskProfiler(
            llm_gateway=self.gateway,
            enable_heuristic_fastpath=fastpath,
        )

        try:
            profile = await profiler.profile(
                raw_task=query,
                attached_documents=sources,
                user_constraints=constraints,
            )
        except Exception:
            profile = TaskProfile(
                raw_task=query,
                task_type=TaskType.REASONING,
                complexity_score=0.5,
                uncertainty_score=0.3,
                knowledge_freshness_needed=False,
                retrieval_need=RetrievalNeed.NONE,
                budget_allocation=effective_budget,
                metadata={"profiling_path": "fallback"},
            )

        if no_retrieval:
            profile = profile.model_copy(
                update={
                    "retrieval_need": RetrievalNeed.NONE,
                    "metadata": {
                        **profile.metadata,
                        "retrieval_strategy": "NO_RETRIEVAL",
                    },
                }
            )
        elif (
            self.document_store.has_documents()
            and profile.metadata.get("route") not in ("DIRECT", "REASONING_FAST", "RAG_FAST")
            and (
                profile.task_type in (TaskType.KNOWLEDGE_RETRIEVAL, TaskType.MULTI_HOP)
                or bool(self.document_store.search(query, top_k=2))
            )
        ):
            profile = profile.model_copy(
                update={
                    "task_type": TaskType.KNOWLEDGE_RETRIEVAL,
                    "retrieval_need": RetrievalNeed.MANDATORY,
                    "metadata": {**profile.metadata, "route": "RAG_FAST"},
                }
            )

        if budget is not None:
            profile = profile.model_copy(update={"budget_allocation": budget})
        elif self.config.timeout_seconds > profile.budget_allocation.timeout_seconds:
            profile = profile.model_copy(
                update={
                    "budget_allocation": profile.budget_allocation.model_copy(
                        update={"timeout_seconds": self.config.timeout_seconds}
                    )
                }
            )

        compiler = ReasoningCompiler()
        dag = compiler.compile(profile)
        route = str(profile.metadata.get("route") or profile.task_type.value.upper())
        self._emit(
            on_event,
            "compiled",
            f"Compiled {len(dag.nodes)}-node DAG ({route})",
            node_count=len(dag.nodes),
            route=route,
        )
        return profile, dag, effective_budget

    async def execute_compiled(
        self,
        task_id: str,
        profile: TaskProfile,
        dag: DAG,
        budget: Budget,
        *,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        on_event: Callable[[RuntimeEvent], None] | None = None,
    ) -> TaskExecutionResult:
        """Execute a compiled DAG through AsyncExecutionEngine and record trace/logs."""
        context = ExecutionContext(task_id=task_id, profile=profile)
        fastpath = (
            self.config.enable_heuristic_gate and self.config.enable_heuristic_fastpath
        )

        services = ExecutorServices(
            gateway=self.gateway,
            profiler=cast(
                Any,
                _SafeProfiler(
                    TaskProfiler(
                        llm_gateway=self.gateway,
                        enable_heuristic_fastpath=fastpath,
                    ),
                    profile,
                ),
            ),
            query_planner=QueryPlanner(gateway=self.gateway),
            rag_controller=cast(Any, InMemoryRAGController(store=self.document_store)),
            reranker=cast(Any, _NoOpReranker()),
            embedder=None,
            extra={
                "enable_deterministic_math": self.config.enable_deterministic_math,
                "stream": stream,
                "on_token": on_token,
            },
        )

        if self.config.max_workers is not None:
            workers = self.config.max_workers
        elif self.config.model_name.startswith(("ollama/", "ollama_chat/")):
            workers = 1
        else:
            workers = 4

        node_types = ", ".join(n.node_type.value for n in dag.all_nodes())
        self._emit(on_event, "executing", f"Running pipeline: {node_types}")

        t0 = time.monotonic()
        trace: ExecutionTrace | None = None
        outputs: dict[str, Any] = {}
        try:
            async with async_trace_phase("orion.task.execute", task_id=task_id):
                base_timeout = max(
                    budget.timeout_seconds,
                    profile.budget_allocation.timeout_seconds,
                )
                global_timeout = (
                    base_timeout * max(1, min(4, len(dag.nodes)))
                    if workers == 1 and len(dag.nodes) > 2
                    else base_timeout
                )
                engine = AsyncExecutionEngine(
                    dag=dag,
                    context=context,
                    services=services,
                    max_workers=workers,
                    global_timeout_seconds=global_timeout,
                )
                trace = await engine.run()

            outputs = context.all_outputs()
            summary = extract_outputs_summary(outputs)
            status = "completed" if trace.success else "failed"
        except Exception as exc:
            logger.exception("Task %s failed with unhandled error", task_id)
            status = "failed"
            summary = {
                "final_answer": f"Execution error: {exc}",
                "citations": [],
                "uncertainty_level": "none",
                "uncertainty_reasons": [],
                "injection_warnings": [],
            }

        duration = trace.total_duration_seconds if trace else (time.monotonic() - t0)
        result = TaskExecutionResult(
            task_id=task_id,
            status=status,
            profile=profile,
            dag_node_count=len(dag.nodes),
            final_answer=summary["final_answer"],
            citations=summary["citations"],
            uncertainty_level=summary["uncertainty_level"],
            uncertainty_reasons=summary["uncertainty_reasons"],
            injection_warnings=summary["injection_warnings"],
            trace=trace,
            outputs=outputs,
        )

        if self.record_logs:
            self._record_run_log(result, duration)

        self._emit(
            on_event,
            "completed",
            f"Finished ({status}, {duration:.2f}s)",
            status=status,
            duration=duration,
        )
        return result

    async def execute_task(
        self,
        query: str,
        *,
        sources: list[str] | None = None,
        constraints: dict[str, Any] | None = None,
        budget: Budget | None = None,
        enable_heuristic_gate: bool | None = None,
        no_retrieval: bool = False,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        on_event: Callable[[RuntimeEvent], None] | None = None,
        conversation_context: str | None = None,
    ) -> TaskExecutionResult:
        """End-to-end execution: profile -> compile -> execute -> verify -> synthesize."""
        effective_query = query
        if conversation_context:
            # Keep raw query isolated in profile.raw_task when possible; attach compact context only as constraint hint.
            merged_constraints = dict(constraints or {})
            merged_constraints.setdefault("conversation_context", conversation_context)
            constraints = merged_constraints

        profile, dag, effective_budget = await self.prepare_task(
            effective_query,
            sources=sources,
            constraints=constraints,
            budget=budget,
            enable_heuristic_gate=enable_heuristic_gate,
            no_retrieval=no_retrieval,
            on_event=on_event,
        )
        task_id = str(uuid.uuid4())
        return await self.execute_compiled(
            task_id,
            profile,
            dag,
            effective_budget,
            stream=stream,
            on_token=on_token,
            on_event=on_event,
        )

    def _record_run_log(self, result: TaskExecutionResult, duration: float) -> None:
        nodes_data: list[dict[str, Any]] = []
        if result.trace is not None:
            for nr in result.trace.node_records:
                nodes_data.append(
                    {
                        "node_id": nr.node_id,
                        "node_type": nr.node_type.value
                        if hasattr(nr.node_type, "value")
                        else str(nr.node_type),
                        "status": nr.status.value
                        if hasattr(nr.status, "value")
                        else str(nr.status),
                        "prompt_tokens": nr.token_usage.get("prompt", 0),
                        "completion_tokens": nr.token_usage.get("completion", 0),
                        "total_tokens": nr.token_usage.get(
                            "total",
                            nr.token_usage.get("prompt", 0)
                            + nr.token_usage.get("completion", 0),
                        ),
                        "duration_seconds": nr.duration_seconds or 0.0,
                        "error": nr.error,
                        "details": nr.details,
                    }
                )
        entry = RunLogEntry(
            task_id=result.task_id,
            query=result.profile.raw_task,
            model=self.config.model_name,
            status=result.status,
            route=str(
                result.profile.metadata.get("route")
                or result.profile.task_type.value.upper()
            ),
            retrieval_strategy=str(
                result.profile.metadata.get("retrieval_strategy")
                or result.profile.retrieval_need.value.upper()
            ),
            dag_node_count=result.dag_node_count,
            total_prompt_tokens=result.trace.total_prompt_tokens if result.trace else 0,
            total_completion_tokens=result.trace.total_completion_tokens if result.trace else 0,
            total_tokens=result.trace.total_tokens if result.trace else 0,
            total_llm_calls=result.trace.total_llm_calls if result.trace else 0,
            total_duration_seconds=duration,
            final_answer=result.final_answer,
            citations=result.citations,
            uncertainty_level=result.uncertainty_level,
            nodes=nodes_data,
        )
        try:
            self.run_logger.append(entry)
        except OSError:
            logger.debug("Failed to write run log", exc_info=True)

    # ------------------------------------------------------------------
    # Document management
    # ------------------------------------------------------------------

    def ingest_file(self, path: Path | str, *, title: str | None = None) -> dict[str, Any]:
        """Ingest a Markdown, TXT, PDF, or HTML file into the retrieval store."""
        file_path = Path(path)
        doc_id = str(uuid.uuid4())
        doc_title = title or file_path.name
        ext = file_path.suffix.lower().lstrip(".") or "txt"
        chunks = ingest_document(file_path, document_id=doc_id)
        stored = self.document_store.add_chunks(
            document_id=doc_id,
            title=doc_title,
            chunks=chunks,
            doc_format=ext,
        )
        if self.persist_documents:
            self.document_store.save_to_file(self._docs_path)
        return {
            "document_id": doc_id,
            "title": doc_title,
            "chunk_count": len(stored),
            "status": "ingested",
        }

    def ingest_inline(
        self,
        title: str,
        content: str,
        doc_format: str = "markdown",
    ) -> dict[str, Any]:
        doc_id = str(uuid.uuid4())
        stored = self.document_store.add_document(
            document_id=doc_id,
            title=title,
            content=content,
            doc_format=doc_format,
        )
        if self.persist_documents:
            self.document_store.save_to_file(self._docs_path)
        return {
            "document_id": doc_id,
            "title": title,
            "chunk_count": len(stored),
            "status": "ingested",
        }

    def list_documents(self) -> list[dict[str, Any]]:
        return self.document_store.list_documents()

    def delete_document(self, document_id: str) -> bool:
        deleted = self.document_store.delete_document(document_id)
        if deleted and self.persist_documents:
            self.document_store.save_to_file(self._docs_path)
        return deleted

    # ------------------------------------------------------------------
    # Status & model discovery
    # ------------------------------------------------------------------

    async def probe_ollama_models(self) -> tuple[bool, list[dict[str, Any]], str | None]:
        """Probe Ollama /api/tags if reachable without failing on offline setups."""
        base = (
            self.config.api_base
            or os.getenv("OLLAMA_HOST")
            or "http://localhost:11434"
        ).rstrip("/")
        if not base.startswith("http"):
            base = f"http://{base}"
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{base}/api/tags")
                resp.raise_for_status()
                payload = resp.json()
                models = payload.get("models", [])
                return True, models if isinstance(models, list) else [], base
        except Exception:
            return False, [], base

    async def check_status(self) -> dict[str, Any]:
        """Collect runtime, subsystem, storage, and model integration status."""
        ollama_ok, ollama_models, ollama_url = await self.probe_ollama_models()
        return {
            "status": "ok",
            "version": "0.1.0",
            "home_dir": str(self.home_dir),
            "model": self.config.model_name,
            "heuristic_gate": self.config.enable_heuristic_gate
            and self.config.enable_heuristic_fastpath,
            "deterministic_math": self.config.enable_deterministic_math,
            "timeout_seconds": self.config.timeout_seconds,
            "documents_indexed": self.document_store.document_count(),
            "sessions_saved": len(self.session_store.list_sessions(limit=100)),
            "ollama_reachable": ollama_ok,
            "ollama_url": ollama_url,
            "ollama_models_count": len(ollama_models),
        }
