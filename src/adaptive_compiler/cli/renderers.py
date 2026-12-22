"""Rich terminal renderers for the ORION CLI.

Presents answers, citations, uncertainty disclosures, execution traces,
document lists, status diagnostics, and errors cleanly without clutter.
"""

from __future__ import annotations

from typing import Any

from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from adaptive_compiler.application.run_logger import RunLogEntry
from adaptive_compiler.application.runtime import TaskExecutionResult


def render_welcome(
    console: Console,
    *,
    model: str,
    docs_count: int,
    session_id: str,
) -> None:
    """Display the interactive session header."""
    console.print()
    console.print(
        Panel(
            f"[bold white]ORION[/bold white] [dim]— Adaptive Reasoning Compiler[/dim]\n"
            f"[dim]Model:[/dim] [cyan]{model}[/cyan]  "
            f"[dim]Docs:[/dim] {docs_count}  "
            f"[dim]Session:[/dim] {session_id}\n"
            "[dim]Type a prompt, or [white]/help[/white] for commands ([white]/trace[/white], [white]/ingest[/white], [white]/new[/white], [white]/exit[/white]).[/dim]",
            border_style="cyan",
            box=box.ROUNDED,
            padding=(0, 2),
        )
    )


def render_result(
    console: Console,
    result: TaskExecutionResult,
    *,
    show_trace: bool = False,
    already_streamed: bool = False,
) -> None:
    """Render grounded answer, citations, uncertainty badge, and optional trace."""
    if not already_streamed:
        console.print()
        if result.status == "failed" and not result.final_answer:
            console.print("[red]Task execution failed without returning an answer.[/red]")
        elif result.status == "failed":
            console.print(f"[red]{result.final_answer}[/red]")
        else:
            console.print(Markdown(result.final_answer or "(no answer produced)"))

    if result.citations:
        cits = "  ".join(
            f"[cyan][Doc{c.get('doc_index')}][/cyan] {str(c.get('chunk_id', ''))[:10]}"
            for c in result.citations
        )
        console.print(f"\n[dim]Citations:[/dim] {cits}")

    if result.uncertainty_level and result.uncertainty_level != "none":
        console.print(f"[yellow]Uncertainty ({result.uncertainty_level})[/yellow]")
        for reason in result.uncertainty_reasons:
            console.print(f"  [dim]- {reason}[/dim]")

    if result.injection_warnings:
        for warn in result.injection_warnings:
            console.print(f"[yellow]Security notice:[/yellow] {warn}")

    route = str(
        result.profile.metadata.get("route")
        or result.profile.task_type.value.upper()
    )
    retrieval = str(
        result.profile.metadata.get("retrieval_strategy")
        or result.profile.retrieval_need.value.upper()
    )
    tokens = result.trace.total_tokens if result.trace else 0
    calls = result.trace.total_llm_calls if result.trace else 0
    dur = result.trace.total_duration_seconds if result.trace else 0.0
    console.print(
        f"[dim]{route} · {retrieval} · {result.dag_node_count} nodes · "
        f"{tokens} tokens · {calls} LLM calls · {dur:.2f}s[/dim]"
    )

    if show_trace and result.trace is not None:
        render_trace_nodes(
            console,
            [
                {
                    "node_type": nr.node_type.value
                    if hasattr(nr.node_type, "value")
                    else str(nr.node_type),
                    "status": nr.status.value
                    if hasattr(nr.status, "value")
                    else str(nr.status),
                    "duration_seconds": nr.duration_seconds or 0.0,
                    "prompt_tokens": nr.token_usage.get("prompt", 0),
                    "completion_tokens": nr.token_usage.get("completion", 0),
                    "error": nr.error,
                    "details": nr.details,
                }
                for nr in result.trace.node_records
            ],
            title=f"Execution Trace ({result.task_id[:8]})",
        )


def render_trace_nodes(
    console: Console,
    nodes: list[dict[str, Any]],
    *,
    title: str = "Execution Trace",
) -> None:
    """Render node-by-node execution trace and retrieved chunk provenance."""
    table = Table(title=title, box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("Node", style="cyan")
    table.add_column("Status")
    table.add_column("Duration", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Details", style="dim")

    for node in nodes:
        status = str(node.get("status", ""))
        style = "green" if status == "completed" else ("red" if status == "failed" else "dim")
        tokens = int(node.get("prompt_tokens", 0)) + int(node.get("completion_tokens", 0))
        dur = float(node.get("duration_seconds", 0.0))
        detail_parts: list[str] = []
        if node.get("error"):
            detail_parts.append(f"error={node['error']}")
        details = node.get("details") or {}
        if isinstance(details, dict):
            chunks = details.get("chunks")
            if isinstance(chunks, list) and chunks:
                formatted = ", ".join(
                    f"{c.get('section') or 'chunk'}({c.get('chunk_id')})={c.get('score')}"
                    for c in chunks[:5]
                    if isinstance(c, dict)
                )
                detail_parts.append(formatted)
            elif "relevance_passed" in details:
                detail_parts.append(f"relevance={details['relevance_passed']}")
        table.add_row(
            str(node.get("node_type", "")),
            f"[{style}]{status}[/{style}]",
            f"{dur:.2f}s",
            str(tokens),
            "; ".join(detail_parts),
        )

    console.print(table)


def render_status(console: Console, status: dict[str, Any]) -> None:
    """Render runtime and component status table."""
    table = Table(title="ORION Status", box=box.SIMPLE, show_header=False)
    table.add_column("Component", style="bold cyan")
    table.add_column("Value")

    table.add_row("Runtime", str(status.get("status", "ok")))
    table.add_row("Version", str(status.get("version", "")))
    table.add_row("State Directory", str(status.get("home_dir", "")))
    table.add_row("Active Model", str(status.get("model", "")))
    table.add_row("Heuristic Gate", "enabled" if status.get("heuristic_gate") else "disabled")
    table.add_row("Deterministic Math", "enabled" if status.get("deterministic_math") else "disabled")
    table.add_row("Timeout", f"{status.get('timeout_seconds')}s")
    table.add_row("Indexed Documents", str(status.get("documents_indexed", 0)))
    table.add_row("Saved Sessions", str(status.get("sessions_saved", 0)))
    ollama_state = (
        f"[green]reachable[/green] ({status.get('ollama_models_count', 0)} models at {status.get('ollama_url')})"
        if status.get("ollama_reachable")
        else f"[yellow]not reachable[/yellow] ({status.get('ollama_url')})"
    )
    table.add_row("Ollama Runtime", ollama_state)
    console.print(table)


def render_models(
    console: Console,
    *,
    active_model: str,
    ollama_reachable: bool,
    ollama_models: list[dict[str, Any]],
    ollama_url: str | None,
) -> None:
    """Render active model, adapter readiness, and local Ollama models."""
    console.print(f"[bold]Active model:[/bold] [cyan]{active_model}[/cyan]")
    console.print("[dim]Model integration: LiteLLM gateway (Ollama / OpenAI / Anthropic / Gemini / vLLM)[/dim]")

    if ollama_reachable and ollama_models:
        table = Table(title=f"Local Ollama Models ({ollama_url})", box=box.SIMPLE)
        table.add_column("Model", style="cyan")
        table.add_column("Parameter Size")
        table.add_column("Quantization")
        for m in ollama_models:
            details = m.get("details") or {}
            table.add_row(
                f"ollama/{m.get('name', m.get('model', ''))}",
                str(details.get("parameter_size", "-")),
                str(details.get("quantization_level", "-")),
            )
        console.print(table)
    elif ollama_reachable:
        console.print(f"[yellow]Ollama reachable at {ollama_url}, no local models pulled.[/yellow]")
    else:
        console.print(f"[dim]Ollama not reachable at {ollama_url} (cloud providers via LiteLLM remain available).[/dim]")


def render_documents(console: Console, docs: list[dict[str, Any]]) -> None:
    """Render indexed documents table."""
    if not docs:
        console.print("[dim]No documents currently indexed.[/dim]")
        return
    table = Table(title="Indexed Documents", box=box.SIMPLE)
    table.add_column("Document ID", style="dim")
    table.add_column("Title", style="cyan")
    table.add_column("Format")
    table.add_column("Chunks", justify="right")
    for d in docs:
        table.add_row(
            str(d.get("document_id", ""))[:12],
            str(d.get("title", "")),
            str(d.get("format", "")),
            str(d.get("chunk_count", 0)),
        )
    console.print(table)


def render_logs(
    console: Console,
    entries: list[RunLogEntry],
    *,
    show_trace: bool = False,
) -> None:
    """Render recent execution run logs."""
    if not entries:
        console.print("[dim]No execution logs recorded yet.[/dim]")
        return
    table = Table(title="Recent Execution Runs", box=box.SIMPLE)
    table.add_column("Task ID", style="dim")
    table.add_column("Route", style="cyan")
    table.add_column("Status")
    table.add_column("Nodes", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Duration", justify="right")
    table.add_column("Query")

    for e in entries:
        st_style = "green" if e.status == "completed" else "red"
        q_short = e.query[:48] + "..." if len(e.query) > 48 else e.query
        table.add_row(
            e.task_id[:8],
            e.route,
            f"[{st_style}]{e.status}[/{st_style}]",
            str(e.dag_node_count),
            str(e.total_tokens),
            f"{e.total_duration_seconds:.2f}s",
            q_short,
        )
    console.print(table)

    if show_trace and entries[0].nodes:
        render_trace_nodes(
            console,
            entries[0].nodes,
            title=f"Trace for {entries[0].task_id[:8]}",
        )
