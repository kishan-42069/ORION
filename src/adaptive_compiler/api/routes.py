"""FastAPI route handlers for ORION.

Delegates execution to the shared OrionRuntime so HTTP and CLI execution
follow the exact same profiling, compilation, RAG, verification, and synthesis path.
"""

from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field

from adaptive_compiler.api.server import AppSettings, get_gateway, get_settings
from adaptive_compiler.application.runtime import OrionRuntime
from adaptive_compiler.domain.enums import RetrievalNeed
from adaptive_compiler.domain.models import Budget
from adaptive_compiler.evaluation.baselines import BaselineType
from adaptive_compiler.evaluation.benchmark import format_markdown_report, run_benchmark
from adaptive_compiler.rag.memory_store import get_document_store

router = APIRouter()

# In-memory task store for HTTP polling compatibility.
_task_store: dict[str, dict[str, Any]] = {}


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
    total_tokens: int = 0
    duration_seconds: float
    error: str | None
    details: dict[str, Any] = Field(default_factory=dict)


class TaskTraceResponse(BaseModel):
    task_id: str
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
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
    """Submit a task through the shared OrionRuntime."""
    gateway = get_gateway()
    task_id = str(uuid.uuid4())

    runtime = OrionRuntime(
        config=settings,
        gateway=gateway,
        document_store=get_document_store(),
        persist_documents=False,
        record_logs=False,
    )

    budget_arg: Budget | None = None
    if request.budget is not None:
        budget_arg = Budget(
            max_tokens=request.budget.max_tokens,
            max_llm_calls=request.budget.max_llm_calls,
            max_retrieval_rounds=request.budget.max_retrieval_rounds,
            timeout_seconds=request.budget.timeout_seconds,
        )

    if request.enable_heuristic_gate is not None:
        fastpath: bool | None = request.enable_heuristic_gate
    elif request.enable_heuristic_fastpath is not None:
        fastpath = request.enable_heuristic_fastpath
    else:
        fastpath = None

    profile, dag, effective_budget = await runtime.prepare_task(
        request.query,
        sources=request.sources,
        constraints=request.constraints,
        budget=budget_arg,
        enable_heuristic_gate=fastpath,
    )
    node_count = len(dag.nodes)

    _task_store[task_id] = {
        "status": "pending",
        "profile": profile.model_dump(),
        "dag_node_count": node_count,
        "dag": dag,
        "budget": effective_budget,
        "result": None,
        "trace": None,
    }

    use_async_durable = (
        settings.async_durable
        if request.async_durable is None
        else request.async_durable
    )
    if (
        node_count <= 2
        and profile.retrieval_need == RetrievalNeed.NONE
        and not use_async_durable
    ):
        outcome = await runtime.execute_compiled(
            task_id, profile, dag, effective_budget
        )
        _task_store[task_id]["status"] = outcome.status
        _task_store[task_id]["trace"] = outcome.trace
        _task_store[task_id]["result"] = outcome.outputs
        return TaskResponse(
            task_id=task_id,
            status=outcome.status,
            profile=profile.model_dump(),
            dag_node_count=node_count,
        )

    background_tasks.add_task(_run_task, task_id, runtime)

    return TaskResponse(
        task_id=task_id,
        status="pending",
        profile=profile.model_dump(),
        dag_node_count=node_count,
    )


async def _run_task(task_id: str, runtime: OrionRuntime) -> None:
    """Background task: execute compiled DAG via OrionRuntime."""
    entry = _task_store.get(task_id)
    if entry is None:
        return

    entry["status"] = "running"
    from adaptive_compiler.domain.models import TaskProfile

    profile = TaskProfile(**entry["profile"])
    outcome = await runtime.execute_compiled(
        task_id, profile, entry["dag"], entry["budget"]
    )
    entry["status"] = outcome.status
    entry["trace"] = outcome.trace
    entry["result"] = outcome.outputs


@router.get("/tasks/{task_id}", response_model=TaskResultResponse)
async def get_task_result(task_id: str) -> TaskResultResponse:
    """Poll task status and retrieve the final answer with citations."""
    entry = _task_store.get(task_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")

    from adaptive_compiler.application.runtime import extract_outputs_summary

    summary = extract_outputs_summary(entry.get("result") or {})
    citations = [CitationSchema(**c) for c in summary["citations"]]

    return TaskResultResponse(
        task_id=task_id,
        status=entry["status"],
        final_answer=summary["final_answer"],
        citations=citations,
        uncertainty_level=summary["uncertainty_level"],
        uncertainty_reasons=summary["uncertainty_reasons"],
        injection_warnings=summary["injection_warnings"],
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
            total_tokens=(
                nr.token_usage.get(
                    "total",
                    nr.token_usage.get("prompt", 0) + nr.token_usage.get("completion", 0),
                )
                if isinstance(nr.token_usage, dict)
                else 0
            ),
            duration_seconds=nr.duration_seconds or 0.0,
            error=nr.error,
            details=nr.details,
        )
        for nr in trace.node_records
    ]

    return TaskTraceResponse(
        task_id=task_id,
        total_prompt_tokens=trace.total_prompt_tokens,
        total_completion_tokens=trace.total_completion_tokens,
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
