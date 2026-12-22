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
from rich.text import Text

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
            failed_details = ""
            if result.trace is not None:
                errs = [
                    f"{nr.node_type.value}: {nr.error}"
                    for nr in result.trace.node_records
                    if nr.error
                ]
                if errs:
                    failed_details = f" ({'; '.join(errs)})"
            console.print(
                f"[red]Task execution failed without returning an answer{failed_details}. "
                "Run /trace for details.[/red]"
            )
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
    prompt_tokens = result.trace.total_prompt_tokens if result.trace else 0
    completion_tokens = result.trace.total_completion_tokens if result.trace else 0
    tokens = result.trace.total_tokens if result.trace else 0
    calls = result.trace.total_llm_calls if result.trace else 0
    dur = result.trace.total_duration_seconds if result.trace else 0.0
    tok_summary = format_tokens_summary(prompt_tokens, completion_tokens, tokens)
    console.print(
        f"[dim]{route} · {retrieval} · {result.dag_node_count} nodes · "
        f"{tok_summary} · {calls} LLM calls · {dur:.2f}s[/dim]"
    )

    if show_trace and result.trace is not None:
        render_trace_nodes(
            console,
            trace_nodes_to_dicts(result.trace.node_records),
            title=f"Execution Trace ({result.task_id[:8]})",
            total_prompt_tokens=prompt_tokens,
            total_completion_tokens=completion_tokens,
            total_tokens=tokens,
        )


def format_tokens_summary(
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
) -> str:
    """Format prompt/completion/total tokens, falling back if split counts are omitted."""
    if prompt_tokens > 0 or completion_tokens > 0:
        effective_total = max(total_tokens, prompt_tokens + completion_tokens)
        return (
            f"{effective_total} tokens "
            f"({prompt_tokens} prompt, {completion_tokens} completion)"
        )
    return f"{total_tokens} tokens"


def _format_token_cells(
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int | None = None,
) -> tuple[str, str, str, int, int, int]:
    """Return display strings and normalized counts for prompt, completion, and total."""
    t_tok = (
        int(total_tokens)
        if total_tokens is not None
        else (prompt_tokens + completion_tokens)
    )
    if prompt_tokens > 0 or completion_tokens > 0:
        t_tok = max(t_tok, prompt_tokens + completion_tokens)
        return (
            str(prompt_tokens),
            str(completion_tokens),
            str(t_tok),
            prompt_tokens,
            completion_tokens,
            t_tok,
        )
    if t_tok > 0:
        return "-", "-", str(t_tok), 0, 0, t_tok
    return "0", "0", "0", 0, 0, 0


def trace_nodes_to_dicts(node_records: list[Any]) -> list[dict[str, Any]]:
    """Convert NodeRecord objects into plain dicts for terminal rendering and logs."""
    rows: list[dict[str, Any]] = []
    for nr in node_records:
        usage = nr.token_usage if isinstance(nr.token_usage, dict) else {}
        p_tok = int(usage.get("prompt", 0) or 0)
        c_tok = int(usage.get("completion", 0) or 0)
        t_tok = int(usage.get("total", p_tok + c_tok) or (p_tok + c_tok))
        rows.append(
            {
                "node_type": (
                    nr.node_type.value
                    if hasattr(nr.node_type, "value")
                    else str(nr.node_type)
                ),
                "status": (
                    nr.status.value if hasattr(nr.status, "value") else str(nr.status)
                ),
                "duration_seconds": nr.duration_seconds or 0.0,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
                "error": nr.error,
                "details": nr.details,
            }
        )
    return rows


def _format_chunk_item(item: dict[str, Any]) -> str:
    section = str(item.get("section") or "chunk")
    chunk_id = str(item.get("chunk_id") or "")
    ref = f"[{item['doc_ref']}] " if item.get("doc_ref") else ""
    label = f"{ref}{section}({chunk_id})" if chunk_id else f"{ref}{section}"
    if item.get("score") is not None:
        label += f"={item['score']}"
    if item.get("reason"):
        label += f" [{item['reason']}]"
    return label


def _format_node_details(node: dict[str, Any]) -> str:
    detail_parts: list[str] = []
    if node.get("error"):
        detail_parts.append(f"error={node['error']}")
    details = node.get("details") or {}
    if not isinstance(details, dict):
        return "; ".join(detail_parts)

    targets = details.get("comparison_targets")
    if isinstance(targets, list) and targets:
        detail_parts.append(f"targets={', '.join(str(t) for t in targets)}")

    injected = details.get("injected_chunks")
    if not isinstance(injected, list) or not injected:
        injected = details.get("chunks")
    if isinstance(injected, list) and injected:
        formatted_inj = ", ".join(
            _format_chunk_item(c) for c in injected if isinstance(c, dict)
        )
        prefix = f"injected({len(injected)}): "
        detail_parts.append(f"{prefix}{formatted_inj}")

    pruned = details.get("pruned_chunks")
    if isinstance(pruned, list) and pruned:
        formatted_pruned = ", ".join(
            _format_chunk_item(c) for c in pruned if isinstance(c, dict)
        )
        detail_parts.append(f"pruned({len(pruned)}): {formatted_pruned}")

    if "relevance_passed" in details:
        detail_parts.append(f"relevance={details['relevance_passed']}")
    if details.get("short_circuited"):
        detail_parts.append("short_circuited=True")
    warnings = details.get("citation_warnings")
    if isinstance(warnings, list) and warnings:
        detail_parts.append(f"citation_warnings={len(warnings)}")
    elif "citation_checks_passed" in details and not details.get("short_circuited"):
        detail_parts.append(f"citations_ok={details['citation_checks_passed']}")

    return "; ".join(detail_parts)


def render_trace_nodes(
    console: Console,
    nodes: list[dict[str, Any]],
    *,
    title: str = "Execution Trace",
    total_prompt_tokens: int | None = None,
    total_completion_tokens: int | None = None,
    total_tokens: int | None = None,
) -> None:
    """Render node-by-node execution trace, token splits, and chunk provenance."""
    table = Table(title=title, box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("Node", style="cyan")
    table.add_column("Status")
    table.add_column("Duration", justify="right")
    table.add_column("Prompt", justify="right")
    table.add_column("Completion", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Details", style="dim")

    sum_p = 0
    sum_c = 0
    sum_t = 0
    for node in nodes:
        status = str(node.get("status", ""))
        style = (
            "green"
            if status == "completed"
            else ("red" if status == "failed" else "dim")
        )
        dur = float(node.get("duration_seconds", 0.0))
        p_raw = int(node.get("prompt_tokens", 0) or 0)
        c_raw = int(node.get("completion_tokens", 0) or 0)
        t_raw = node.get("total_tokens")
        p_str, c_str, t_str, p_add, c_add, t_add = _format_token_cells(
            p_raw,
            c_raw,
            int(t_raw) if t_raw is not None else None,
        )
        sum_p += p_add
        sum_c += c_add
        sum_t += t_add
        table.add_row(
            str(node.get("node_type", "")),
            f"[{style}]{status}[/{style}]",
            f"{dur:.2f}s",
            p_str,
            c_str,
            t_str,
            Text(_format_node_details(node), style="dim"),
        )

    eff_p = sum_p if total_prompt_tokens is None else total_prompt_tokens
    eff_c = sum_c if total_completion_tokens is None else total_completion_tokens
    eff_t = sum_t if total_tokens is None else total_tokens
    table.caption = f"Totals: {format_tokens_summary(eff_p, eff_c, eff_t)}"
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
    table.add_column("Prompt", justify="right")
    table.add_column("Completion", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Duration", justify="right")
    table.add_column("Query")

    for e in entries:
        st_style = "green" if e.status == "completed" else "red"
        q_short = e.query[:48] + "..." if len(e.query) > 48 else e.query
        p_str, c_str, t_str, _, _, _ = _format_token_cells(
            e.total_prompt_tokens,
            e.total_completion_tokens,
            e.total_tokens,
        )
        table.add_row(
            e.task_id[:8],
            e.route,
            f"[{st_style}]{e.status}[/{st_style}]",
            str(e.dag_node_count),
            p_str,
            c_str,
            t_str,
            f"{e.total_duration_seconds:.2f}s",
            q_short,
        )
    console.print(table)

    if show_trace and entries[0].nodes:
        render_trace_nodes(
            console,
            entries[0].nodes,
            title=f"Trace for {entries[0].task_id[:8]}",
            total_prompt_tokens=entries[0].total_prompt_tokens,
            total_completion_tokens=entries[0].total_completion_tokens,
            total_tokens=entries[0].total_tokens,
        )
