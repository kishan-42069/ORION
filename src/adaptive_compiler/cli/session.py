"""Interactive multi-turn CLI session for ORION."""

from __future__ import annotations

import asyncio
from typing import Any

from rich.console import Console
from rich.table import Table

from adaptive_compiler.application.config import save_config
from adaptive_compiler.application.runtime import (
    OrionRuntime,
    RuntimeEvent,
    TaskExecutionResult,
)
from adaptive_compiler.application.session_store import Session, SessionTurn
from adaptive_compiler.cli.renderers import (
    render_documents,
    render_result,
    render_status,
    render_trace_nodes,
    render_welcome,
    trace_nodes_to_dicts,
)


def _format_recent_context(session: Session, max_turns: int = 4) -> str | None:
    """Build compact turn summary for multi-turn continuity without polluting retrieval."""
    if not session.turns:
        return None
    recent = session.turns[-max_turns:]
    lines = [f"{t.role}: {t.content[:200]}" for t in recent]
    return "\n".join(lines)


def _print_help(console: Console) -> None:
    table = Table(box=None, show_header=False)
    table.add_column("Command", style="cyan")
    table.add_column("Action")
    cmds = [
        ("/help", "Show session commands"),
        ("/new", "Start a new conversation session"),
        ("/sessions", "List saved sessions"),
        ("/load <id>", "Load an existing session by ID prefix"),
        ("/history", "Show messages in the current session"),
        ("/clear", "Clear messages in the current session"),
        ("/ingest <path>", "Ingest a document (.md, .txt, .pdf, .html)"),
        ("/docs", "List indexed documents"),
        ("/trace", "Show execution trace for the last response"),
        ("/retry", "Re-run the last user query"),
        ("/model <name>", "Switch active model"),
        ("/stream", "Toggle streaming output"),
        ("/status", "Show runtime status"),
        ("/exit", "Exit ORION"),
    ]
    for cmd, desc in cmds:
        table.add_row(cmd, desc)
    console.print(table)


async def _execute_with_display(
    *,
    runtime: OrionRuntime,
    console: Console,
    query: str,
    stream_enabled: bool,
    conv_ctx: str | None,
) -> tuple[TaskExecutionResult, bool]:
    """Execute one query while rendering progress or streamed token deltas."""
    streamed_any = False

    def _on_token(delta: str) -> None:
        nonlocal streamed_any
        if not streamed_any:
            console.print()
            streamed_any = True
        console.print(delta, end="", highlight=False, markup=False)

    if stream_enabled:
        def _on_stream_event(ev: RuntimeEvent) -> None:
            if not streamed_any:
                console.print(f"[dim]{ev.message}[/dim]")

        result = await runtime.execute_task(
            query,
            stream=True,
            on_token=_on_token,
            on_event=_on_stream_event,
            conversation_context=conv_ctx,
        )
        if streamed_any:
            console.print()
        return result, streamed_any

    with console.status("[cyan]ORION reasoning...[/cyan]", spinner="dots") as status_spinner:
        def _on_status_event(ev: RuntimeEvent) -> None:
            status_spinner.update(f"[cyan]{ev.message}[/cyan]")

        result = await runtime.execute_task(
            query,
            stream=False,
            on_event=_on_status_event,
            conversation_context=conv_ctx,
        )
    return result, False


async def run_interactive_session(
    runtime: OrionRuntime,
    console: Console,
    *,
    session_id: str | None = None,
    stream: bool = False,
) -> int:
    """Launch the interactive ORION terminal workspace."""
    session: Session | None = None
    if session_id:
        session = runtime.session_store.load_session(session_id)
        if session is None:
            console.print(f"[yellow]Session '{session_id}' not found; creating a new one.[/yellow]")
    if session is None:
        session = runtime.session_store.create_session()

    last_result: TaskExecutionResult | None = None
    last_query: str | None = None
    stream_enabled = stream or runtime.config.stream

    render_welcome(
        console,
        model=runtime.config.model_name,
        docs_count=runtime.document_store.document_count(),
        session_id=session.session_id,
    )

    while True:
        try:
            raw = console.input("[bold cyan]orion>[/bold cyan] ")
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session closed.[/dim]")
            return 0

        text = raw.strip()
        if not text:
            continue

        if text.startswith("/"):
            parts = text.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in ("/exit", "/quit", "/q"):
                console.print("[dim]Session saved. Goodbye.[/dim]")
                return 0
            if cmd == "/help":
                _print_help(console)
                continue
            if cmd == "/new":
                session = runtime.session_store.create_session()
                last_result = None
                last_query = None
                console.print(f"[green]Started new session:[/green] {session.session_id}")
                continue
            if cmd == "/sessions":
                sessions = runtime.session_store.list_sessions(limit=15)
                if not sessions:
                    console.print("[dim]No saved sessions.[/dim]")
                for s in sessions:
                    marker = "*" if s.session_id == session.session_id else " "
                    console.print(
                        f"{marker} [cyan]{s.session_id}[/cyan]  ({len(s.turns)} turns)  {s.title}"
                    )
                continue
            if cmd == "/load":
                if not arg:
                    console.print("[yellow]Usage: /load <session_id>[/yellow]")
                    continue
                loaded = runtime.session_store.load_session(arg)
                if loaded is None:
                    console.print(f"[red]Session '{arg}' not found.[/red]")
                else:
                    session = loaded
                    console.print(f"[green]Loaded session {session.session_id}:[/green] {session.title}")
                continue
            if cmd == "/history":
                if not session.turns:
                    console.print("[dim]No messages in this session yet.[/dim]")
                for t in session.turns:
                    who = "[bold]You[/bold]" if t.role == "user" else "[bold cyan]ORION[/bold cyan]"
                    console.print(f"{who}: {t.content}")
                continue
            if cmd == "/clear":
                session.turns.clear()
                runtime.session_store.save_session(session)
                last_result = None
                console.print("[dim]Session history cleared.[/dim]")
                continue
            if cmd == "/docs":
                render_documents(console, runtime.list_documents())
                continue
            if cmd == "/ingest":
                if not arg:
                    console.print("[yellow]Usage: /ingest <file_path>[/yellow]")
                    continue
                try:
                    info = runtime.ingest_file(arg)
                    console.print(
                        f"[green]Ingested[/green] '{info['title']}' "
                        f"({info['chunk_count']} chunks, id={info['document_id'][:12]})"
                    )
                except Exception as exc:
                    console.print(f"[red]Ingestion error:[/red] {exc}")
                continue
            if cmd == "/trace":
                if last_result is not None and last_result.trace is not None:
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
                                "total_tokens": nr.token_usage.get(
                                    "total",
                                    nr.token_usage.get("prompt", 0)
                                    + nr.token_usage.get("completion", 0),
                                ),
                                "error": nr.error,
                                "details": nr.details,
                            }
                            for nr in last_result.trace.node_records
                        ],
                        title=f"Execution Trace ({last_result.task_id[:8]})",
                    )
                else:
                    last_trace = next(
                        (t.trace for t in reversed(session.turns) if t.trace), None
                    )
                    if last_trace and isinstance(last_trace, dict):
                        render_trace_nodes(
                            console,
                            last_trace.get("nodes", []),
                            total_prompt_tokens=last_trace.get("total_prompt_tokens"),
                            total_completion_tokens=last_trace.get("total_completion_tokens"),
                            total_tokens=last_trace.get("total_tokens"),
                        )
                    else:
                        console.print("[dim]No trace recorded in this session yet.[/dim]")
                continue
            if cmd == "/model":
                if not arg:
                    console.print(f"[bold]Active model:[/bold] [cyan]{runtime.config.model_name}[/cyan]")
                else:
                    runtime.config = runtime.config.model_copy(update={"model_name": arg})
                    runtime.gateway._config = runtime.gateway._config.model_copy(update={"model": arg})
                    save_config(runtime.config, runtime.home_dir)
                    console.print(f"[green]Model switched to:[/green] [cyan]{arg}[/cyan]")
                continue
            if cmd == "/stream":
                stream_enabled = not stream_enabled
                console.print(f"[dim]Streaming: {'on' if stream_enabled else 'off'}[/dim]")
                continue
            if cmd == "/status":
                st = await runtime.check_status()
                render_status(console, st)
                continue
            if cmd == "/retry":
                if not last_query:
                    console.print("[dim]Nothing to retry yet.[/dim]")
                    continue
                text = last_query
            else:
                console.print(f"[yellow]Unknown command '{cmd}'. Type /help for options.[/yellow]")
                continue

        # Execute query through the full ORION pipeline
        last_query = text
        conv_ctx = _format_recent_context(session)
        session.add_turn(SessionTurn(role="user", content=text))

        result, streamed_any = await _execute_with_display(
            runtime=runtime,
            console=console,
            query=text,
            stream_enabled=stream_enabled,
            conv_ctx=conv_ctx,
        )

        last_result = result
        render_result(console, result, show_trace=False, already_streamed=streamed_any)

        trace_payload: dict[str, Any] | None = None
        if result.trace is not None:
            trace_payload = {
                "total_prompt_tokens": result.trace.total_prompt_tokens,
                "total_completion_tokens": result.trace.total_completion_tokens,
                "total_tokens": result.trace.total_tokens,
                "nodes": trace_nodes_to_dicts(result.trace.node_records),
            }

        session.add_turn(
            SessionTurn(
                role="assistant",
                content=result.final_answer,
                task_id=result.task_id,
                route=str(
                    result.profile.metadata.get("route")
                    or result.profile.task_type.value.upper()
                ),
                citations=result.citations,
                uncertainty_level=result.uncertainty_level,
                trace=trace_payload,
            )
        )
        runtime.session_store.save_session(session)


def start_session_sync(
    runtime: OrionRuntime,
    console: Console,
    *,
    session_id: str | None = None,
    stream: bool = False,
) -> int:
    return asyncio.run(
        run_interactive_session(
            runtime,
            console,
            session_id=session_id,
            stream=stream,
        )
    )
