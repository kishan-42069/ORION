"""FastAPI route handlers for ORION.

All endpoints are typed with Pydantic v2 request/response models.
The heavy work (profiling, compilation, execution) is deferred to
background tasks or performed inline per endpoint contract.
"""

from __future__ import annotations

import uuid
from typing import Any, cast

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field

from adaptive_compiler.api.server import AppSettings, get_gateway, get_settings
from adaptive_compiler.compiler.compiler import ReasoningCompiler
from adaptive_compiler.domain.models import Budget, TaskProfile
from adaptive_compiler.evaluation.baselines import BaselineType
from adaptive_compiler.evaluation.benchmark import format_markdown_report, run_benchmark
from adaptive_compiler.profiler.service import TaskProfiler
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.engine import AsyncExecutionEngine
from adaptive_compiler.runtime.executors.base import ExecutorServices
from adaptive_compiler.telemetry import async_trace_phase

router = APIRouter()

# In-memory task store (replaced by persistent store in production).
_task_store: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------


class BudgetOverride(BaseModel):
    max_tokens: int = Field(default=2048, gt=0)
    max_llm_calls: int = Field(default=10, gt=0)
    max_retrieval_rounds: int = Field(default=3, gt=0)
    timeout_seconds: float = Field(default=60.0, gt=0)


class TaskRequest(BaseModel):
    query: str = Field(..., min_length=1)
    sources: list[str] | None = None
    constraints: dict[str, Any] | None = None
    budget: BudgetOverride | None = None
    enable_heuristic_gate: bool | None = None
    enable_heuristic_fastpath: bool | None = None
    async_durable: bool | None = None


class TaskResponse(BaseModel):
    task_id: str
    status: str
    profile: dict[str, Any]
    dag_node_count: int


class CitationSchema(BaseModel):
    doc_index: int
    page: int | None
    chunk_id: str


class TaskResultResponse(BaseModel):
    task_id: str
    status: str
    final_answer: str
    citations: list[CitationSchema]
    uncertainty_level: str
    uncertainty_reasons: list[str]
    injection_warnings: list[str]


class NodeTraceSchema(BaseModel):
    node_id: str
    node_type: str
    status: str
    prompt_tokens: int
    completion_tokens: int
    duration_seconds: float
    error: str | None
    details: dict[str, Any] = Field(default_factory=dict)


class TaskTraceResponse(BaseModel):
    task_id: str
    total_tokens: int
    total_llm_calls: int
    total_duration_seconds: float
    replan_count: int
    success: bool
    nodes: list[NodeTraceSchema]


class DocumentIngestRequest(BaseModel):
    title: str = Field(..., min_length=1)
    content: str = Field(..., min_length=1)
    format: str = Field(default="markdown", pattern="^(markdown|txt|pdf)$")


class DocumentIngestResponse(BaseModel):
    document_id: str
    chunk_count: int
    status: str


class BenchmarkRequest(BaseModel):
    baselines: list[str] | None = None
    category: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    model: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/health", response_model=HealthResponse)
async def health(settings: AppSettings = Depends(get_settings)) -> HealthResponse:
    """Liveness check — returns service version and configured model."""
    return HealthResponse(status="ok", version="0.1.0", model=settings.model_name)


@router.post("/tasks", response_model=TaskResponse, status_code=202)
async def submit_task(
    request: TaskRequest,
    background_tasks: BackgroundTasks,
    settings: AppSettings = Depends(get_settings),
) -> TaskResponse:
    """Submit a task for execution. Returns immediately with task_id and DAG summary."""
    gateway = get_gateway()
    task_id = str(uuid.uuid4())

    budget_override = request.budget or BudgetOverride(
        max_tokens=settings.max_tokens,
        timeout_seconds=settings.timeout_seconds,
    )
    budget = Budget(
        max_tokens=budget_override.max_tokens,
        max_llm_calls=budget_override.max_llm_calls,
        max_retrieval_rounds=budget_override.max_retrieval_rounds,
        timeout_seconds=budget_override.timeout_seconds,
    )

    if request.enable_heuristic_gate is not None:
        fastpath = request.enable_heuristic_gate
    elif request.enable_heuristic_fastpath is not None:
        fastpath = request.enable_heuristic_fastpath
    else:
        fastpath = settings.enable_heuristic_gate and settings.enable_heuristic_fastpath
    profiler = TaskProfiler(llm_gateway=gateway, enable_heuristic_fastpath=fastpath)
    try:
        profile = await profiler.profile(
            raw_task=request.query,
            attached_documents=request.sources,
            user_constraints=request.constraints,
        )
    except Exception:
        from adaptive_compiler.domain.enums import RetrievalNeed, TaskType
        from adaptive_compiler.domain.models import TaskProfile
        profile = TaskProfile(
            raw_task=request.query,
            task_type=TaskType.REASONING,
            complexity_score=0.5,
            uncertainty_score=0.3,
            knowledge_freshness_needed=False,
            retrieval_need=RetrievalNeed.NONE,
            budget_allocation=budget,
            metadata={"profiling_path": "fallback"},
        )

    from adaptive_compiler.domain.enums import RetrievalNeed, TaskType
    from adaptive_compiler.rag.memory_store import get_document_store

    store = get_document_store()
    if (
        store.has_documents()
        and profile.metadata.get("route") not in ("DIRECT", "REASONING_FAST", "RAG_FAST")
        and (
            profile.task_type in (TaskType.KNOWLEDGE_RETRIEVAL, TaskType.MULTI_HOP)
            or bool(store.search(request.query, top_k=2))
        )
    ):
        profile = profile.model_copy(
            update={
                "task_type": TaskType.KNOWLEDGE_RETRIEVAL,
                "retrieval_need": RetrievalNeed.MANDATORY,
                "metadata": {**profile.metadata, "route": "RAG_FAST"},
            }
        )

    if request.budget is None and settings.timeout_seconds > profile.budget_allocation.timeout_seconds:
        profile = profile.model_copy(
            update={
                "budget_allocation": profile.budget_allocation.model_copy(
                    update={"timeout_seconds": settings.timeout_seconds}
                )
            }
        )
    elif request.budget is not None:
        profile = profile.model_copy(update={"budget_allocation": budget})

    compiler = ReasoningCompiler()
    dag = compiler.compile(profile)
    node_count = len(dag.nodes)

    _task_store[task_id] = {
        "status": "pending",
        "profile": profile.model_dump(),
        "dag_node_count": node_count,
        "dag": dag,
        "budget": budget,
        "result": None,
        "trace": None,
    }

    use_async_durable = (
        settings.async_durable
        if request.async_durable is None
        else request.async_durable
    )
    from adaptive_compiler.domain.enums import RetrievalNeed
    is_fast_inline = (
        node_count <= 2
        and profile.retrieval_need == RetrievalNeed.NONE
        and not use_async_durable
    )
    if is_fast_inline:
        await _run_task(task_id, gateway, settings)
        final_status = str(_task_store[task_id]["status"])
        return TaskResponse(
            task_id=task_id,
            status=final_status,
            profile=profile.model_dump(),
            dag_node_count=node_count,
        )

    background_tasks.add_task(_run_task, task_id, gateway, settings)

    return TaskResponse(
        task_id=task_id,
        status="pending",
        profile=profile.model_dump(),
        dag_node_count=node_count,
    )


async def _run_task(task_id: str, gateway: Any, settings: AppSettings) -> None:
    """Background task: execute the compiled DAG and store results."""
    entry = _task_store.get(task_id)
    if entry is None:
        return

    entry["status"] = "running"
    dag = entry["dag"]
    budget = entry["budget"]

    from adaptive_compiler.domain.models import TaskProfile
    profile = TaskProfile(**entry["profile"])
    context = ExecutionContext(task_id=task_id, profile=profile)

    from adaptive_compiler.rag.memory_store import (
        InMemoryRAGController,
        get_document_store,
    )
    from adaptive_compiler.rag.query_planner import QueryPlanner

    store = get_document_store()

    class _NoOpReranker:
        async def rerank_and_deduplicate(self, query: str, chunks: list[Any]) -> list[Any]:
            return chunks

    class _SafeProfiler:
        def __init__(self, inner: TaskProfiler, fallback_profile: TaskProfile) -> None:
            self._inner = inner
            self._fallback = fallback_profile

        async def profile(self, raw_task: str, **kwargs: Any) -> TaskProfile:
            try:
                return await self._inner.profile(raw_task=raw_task, **kwargs)
            except Exception:
                return self._fallback

    services = ExecutorServices(
        gateway=gateway,
        profiler=cast(Any, _SafeProfiler(
            TaskProfiler(
                llm_gateway=gateway,
                enable_heuristic_fastpath=settings.enable_heuristic_fastpath,
            ),
            profile,
        )),
        query_planner=QueryPlanner(gateway=gateway),
        rag_controller=cast(Any, InMemoryRAGController(store=store)),
        reranker=cast(Any, _NoOpReranker()),
        embedder=None,
        extra={"enable_deterministic_math": settings.enable_deterministic_math},
    )

    try:
        async with async_trace_phase("orion.task.execute", task_id=task_id):
            if settings.max_workers is not None:
                workers = settings.max_workers
            elif settings.model_name.startswith(("ollama/", "ollama_chat/")):
                workers = 1
            else:
                workers = 4

            engine = AsyncExecutionEngine(
                dag=dag,
                context=context,
                services=services,
                max_workers=workers,
                global_timeout_seconds=max(budget.timeout_seconds, profile.budget_allocation.timeout_seconds),
            )
            trace = await engine.run()

        entry["status"] = "completed" if trace.success else "failed"
        entry["trace"] = trace
        entry["result"] = context.all_outputs()
    except Exception as exc:
        import logging
        logging.getLogger(__name__).exception("Task %s failed with unhandled error", task_id)
        entry["status"] = "failed"
        entry["result"] = {"error": {"final_answer": f"Execution error: {exc}"}}


@router.get("/tasks/{task_id}", response_model=TaskResultResponse)
async def get_task_result(task_id: str) -> TaskResultResponse:
    """Poll task status and retrieve the final answer with citations."""
    entry = _task_store.get(task_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")

    status = entry["status"]
    result = entry.get("result") or {}

    final_answer = ""
    citations: list[CitationSchema] = []
    uncertainty_level = "none"
    uncertainty_reasons: list[str] = []
    injection_warnings: list[str] = []

    for payload in result.values():
        if isinstance(payload, dict) and "final_answer" in payload:
            final_answer = payload.get("final_answer", "")
            raw_cits = payload.get("citations", [])
            citations = [CitationSchema(**c) for c in raw_cits if isinstance(c, dict)]
            uncertainty_level = payload.get("uncertainty_level", "none")
            uncertainty_reasons = payload.get("uncertainty_reasons", [])
            injection_warnings = []
    if not final_answer:
        for payload in result.values():
            if isinstance(payload, dict) and "answer" in payload:
                final_answer = str(payload.get("answer", ""))
                break

    return TaskResultResponse(
        task_id=task_id,
        status=status,
        final_answer=final_answer,
        citations=citations,
        uncertainty_level=uncertainty_level,
        uncertainty_reasons=uncertainty_reasons,
        injection_warnings=injection_warnings,
    )


@router.get("/tasks/{task_id}/trace", response_model=TaskTraceResponse)
async def get_task_trace(task_id: str) -> TaskTraceResponse:
    """Return the full structured execution trace — node-by-node results and token counts."""
    entry = _task_store.get(task_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")

    trace = entry.get("trace")
    if trace is None:
        raise HTTPException(status_code=409, detail="Task has not completed yet.")

    nodes = [
        NodeTraceSchema(
            node_id=nr.node_id,
            node_type=nr.node_type.value if hasattr(nr.node_type, "value") else str(nr.node_type),
            status=nr.status.value if hasattr(nr.status, "value") else str(nr.status),
            prompt_tokens=nr.token_usage.get("prompt", 0) if isinstance(nr.token_usage, dict) else 0,
            completion_tokens=nr.token_usage.get("completion", 0) if isinstance(nr.token_usage, dict) else 0,
            duration_seconds=nr.duration_seconds or 0.0,
            error=nr.error,
            details=nr.details,
        )
        for nr in trace.node_records
    ]

    return TaskTraceResponse(
        task_id=task_id,
        total_tokens=trace.total_tokens,
        total_llm_calls=trace.total_llm_calls,
        total_duration_seconds=trace.total_duration_seconds,
        replan_count=trace.replan_count,
        success=trace.success,
        nodes=nodes,
    )


@router.post("/documents", response_model=DocumentIngestResponse, status_code=201)
async def ingest_document(request: DocumentIngestRequest) -> DocumentIngestResponse:
    """Ingest and section-index a document into the active retrieval store."""
    from adaptive_compiler.rag.memory_store import get_document_store

    document_id = str(uuid.uuid4())
    chunks = get_document_store().add_document(
        document_id=document_id,
        title=request.title,
        content=request.content,
        doc_format=request.format,
    )
    return DocumentIngestResponse(
        document_id=document_id,
        chunk_count=len(chunks),
        status="ingested",
    )


@router.delete("/documents/{document_id}", status_code=204)
async def delete_document(document_id: str) -> None:
    """Delete a document and its indexed chunks from the retrieval store."""
    from adaptive_compiler.rag.memory_store import get_document_store

    get_document_store().delete_document(document_id)


@router.post("/benchmark")
async def run_benchmark_endpoint(
    request: BenchmarkRequest,
) -> dict[str, str]:
    """Trigger a benchmark run and return a Markdown comparison report."""
    gateway = get_gateway()

    selected_baselines: list[BaselineType] | None = None
    if request.baselines:
        try:
            selected_baselines = [BaselineType(b) for b in request.baselines]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    report = await run_benchmark(
        llm=gateway,
        baselines=selected_baselines,
        category=request.category,
    )
    return {"report": format_markdown_report(report)}
