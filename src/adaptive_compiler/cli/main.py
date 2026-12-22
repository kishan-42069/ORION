"""Native Typer command-line interface for ORION.

Supports both one-shot commands and an interactive terminal session powered
by OrionRuntime and the full ORION intelligence pipeline.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from adaptive_compiler.application.config import (
    OrionConfig,
    ensure_orion_dirs,
    load_config,
    save_config,
)
from adaptive_compiler.application.runtime import OrionRuntime, RuntimeEvent
from adaptive_compiler.cli.renderers import (
    render_documents,
    render_logs,
    render_models,
    render_result,
    render_status,
)
from adaptive_compiler.cli.session import start_session_sync
from adaptive_compiler.domain.models import Budget

app = typer.Typer(
    name="orion",
    help="ORION — Orchestrated Reasoning and Intelligent Operations Network.",
    invoke_without_command=True,
    no_args_is_help=False,
    add_completion=False,
)

docs_app = typer.Typer(help="Manage indexed retrieval documents.")
config_app = typer.Typer(help="Manage ORION configuration.")
app.add_typer(docs_app, name="docs")
app.add_typer(config_app, name="config")

console = Console()


def _make_runtime(
    *,
    model: str | None = None,
    api_base: str | None = None,
    max_tokens: int | None = None,
    timeout: float | None = None,
) -> OrionRuntime:
    cfg = load_config()
    updates: dict[str, Any] = {}
    if model is not None:
        updates["model_name"] = model
    if api_base is not None:
        updates["api_base"] = api_base
    if max_tokens is not None:
        updates["max_tokens"] = max_tokens
    if timeout is not None:
        updates["timeout_seconds"] = timeout
    if updates:
        cfg = cfg.model_copy(update=updates)
    return OrionRuntime(config=cfg)


@app.callback(invoke_without_command=True)
def root(
    ctx: typer.Context,
    session: str | None = typer.Option(None, "--session", "-s", help="Resume an existing session ID."),
    model: str | None = typer.Option(None, "--model", "-m", help="Override active LiteLLM model."),
    stream: bool = typer.Option(False, "--stream", help="Stream tokens during direct/synthesis output."),
) -> None:
    """Launch the interactive ORION session when invoked without a subcommand."""
    if ctx.invoked_subcommand is not None:
        return
    runtime = _make_runtime(model=model)
    code = start_session_sync(runtime, console, session_id=session, stream=stream)
    raise typer.Exit(code=code)


@app.command("init")
def cmd_init(
    model: str | None = typer.Option(None, "--model", "-m", help="Default LiteLLM model identifier."),
    api_base: str | None = typer.Option(None, "--api-base", help="Optional model API base URL."),
    timeout: float | None = typer.Option(None, "--timeout", help="Default timeout in seconds."),
    heuristic_gate: bool | None = typer.Option(
        None, "--heuristic-gate/--no-heuristic-gate", help="Toggle fast pre-profiler heuristic gate."
    ),
    stream: bool | None = typer.Option(None, "--stream/--no-stream", help="Enable streaming by default."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Accept defaults without interactive prompts."),
) -> None:
    """Initialize ORION state directories and configuration."""
    home = ensure_orion_dirs()
    cfg = load_config(home)

    if not yes and model is None and sys.stdin.isatty():
        model = typer.prompt("Default model", default=cfg.model_name)
    if not yes and timeout is None and sys.stdin.isatty():
        timeout = typer.prompt("Default timeout (seconds)", default=cfg.timeout_seconds, type=float)

    updates: dict[str, Any] = {}
    if model is not None:
        updates["model_name"] = model
    if api_base is not None:
        updates["api_base"] = api_base
    if timeout is not None:
        updates["timeout_seconds"] = timeout
    if heuristic_gate is not None:
        updates["enable_heuristic_gate"] = heuristic_gate
        updates["enable_heuristic_fastpath"] = heuristic_gate
    if stream is not None:
        updates["stream"] = stream

    new_cfg = cfg.model_copy(update=updates)
    saved = save_config(new_cfg, home)
    console.print(f"[green]Initialized ORION[/green] at [cyan]{home}[/cyan]")
    console.print(f"[dim]Config written to:[/dim] {saved}")


@app.command("status")
def cmd_status(
    json_out: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Display ORION runtime, storage, and model integration status."""
    runtime = _make_runtime()
    status = asyncio.run(runtime.check_status())
    if json_out:
        console.print_json(json.dumps(status))
        return
    render_status(console, status)


@app.command("models")
def cmd_models(
    json_out: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Display configured model and discovered local Ollama models."""
    runtime = _make_runtime()
    ok, ollama_models, ollama_url = asyncio.run(runtime.probe_ollama_models())
    if json_out:
        console.print_json(
            json.dumps(
                {
                    "active_model": runtime.config.model_name,
                    "ollama_reachable": ok,
                    "ollama_url": ollama_url,
                    "ollama_models": [m.get("name", m.get("model", "")) for m in ollama_models],
                }
            )
        )
        return
    render_models(
        console,
        active_model=runtime.config.model_name,
        ollama_reachable=ok,
        ollama_models=ollama_models,
        ollama_url=ollama_url,
    )


@app.command("run")
def cmd_run(
    query_arg: str | None = typer.Argument(None, help="Task query string."),
    query: str | None = typer.Option(None, "--query", "-q", help="Task query string."),
    model: str | None = typer.Option(None, "--model", "-m", help="LiteLLM model identifier."),
    api_base: str | None = typer.Option(None, "--api-base", help="Optional LiteLLM API base URL."),
    max_tokens: int | None = typer.Option(None, "--max-tokens", help="Token budget."),
    timeout: float | None = typer.Option(None, "--timeout", help="Timeout in seconds."),
    source: list[str] | None = typer.Option(None, "--source", "-f", help="Attach document file or ID."),
    no_retrieval: bool = typer.Option(False, "--no-retrieval", help="Force NO_RETRIEVAL mode."),
    no_gate: bool = typer.Option(False, "--no-gate", help="Disable pre-profiler heuristic gate."),
    trace: bool = typer.Option(False, "--trace", "-t", help="Display node-by-node execution trace."),
    stream: bool = typer.Option(False, "--stream", help="Stream output tokens where supported."),
    json_out: bool = typer.Option(False, "--json", help="Print structured JSON output."),
) -> None:
    """Execute a task through the full ORION reasoning & retrieval pipeline."""
    task_query = query if query is not None else query_arg
    if not task_query or not task_query.strip():
        console.print("[red]Error:[/red] Provide a query string or --query '<text>'.")
        raise typer.Exit(code=2)

    runtime = _make_runtime(model=model, api_base=api_base, max_tokens=max_tokens, timeout=timeout)

    attached_names: list[str] | None = None
    if source:
        attached_names = []
        for s in source:
            p = Path(s)
            if p.is_file():
                info = runtime.ingest_file(p)
                attached_names.append(str(info["document_id"]))
            else:
                attached_names.append(s)

    budget: Budget | None = None
    if max_tokens is not None or timeout is not None or no_retrieval:
        budget = Budget(
            max_tokens=max_tokens or runtime.config.max_tokens,
            max_llm_calls=10,
            max_retrieval_rounds=0 if no_retrieval else 3,
            timeout_seconds=timeout or runtime.config.timeout_seconds,
        )

    use_stream = stream or (runtime.config.stream and not json_out)
    streamed_any = False

    def _on_token(delta: str) -> None:
        nonlocal streamed_any
        if not streamed_any:
            console.print()
            streamed_any = True
        console.print(delta, end="", highlight=False, markup=False)

    async def _exec() -> Any:
        if json_out or use_stream:
            res = await runtime.execute_task(
                task_query,
                sources=attached_names,
                budget=budget,
                enable_heuristic_gate=False if no_gate else None,
                no_retrieval=no_retrieval,
                stream=use_stream,
                on_token=_on_token if use_stream else None,
            )
            if streamed_any:
                console.print()
            return res

        with console.status("[cyan]ORION reasoning...[/cyan]", spinner="dots") as sp:
            def _on_event(ev: RuntimeEvent) -> None:
                sp.update(f"[cyan]{ev.message}[/cyan]")

            return await runtime.execute_task(
                task_query,
                sources=attached_names,
                budget=budget,
                enable_heuristic_gate=False if no_gate else None,
                no_retrieval=no_retrieval,
                stream=False,
                on_event=_on_event,
            )

    result = asyncio.run(_exec())

    if json_out:
        payload = {
            "task_id": result.task_id,
            "status": result.status,
            "profile": result.profile.model_dump(mode="json"),
            "dag_node_count": result.dag_node_count,
            "final_answer": result.final_answer,
            "citations": result.citations,
            "uncertainty_level": result.uncertainty_level,
            "uncertainty_reasons": result.uncertainty_reasons,
            "trace": result.trace.model_dump(mode="json") if result.trace else None,
        }
        console.print_json(json.dumps(payload))
    else:
        render_result(console, result, show_trace=trace, already_streamed=streamed_any)

    if result.status != "completed":
        raise typer.Exit(code=1)


@app.command("ingest")
def cmd_ingest(
    file: Path = typer.Argument(..., help="Path to file (.md, .txt, .pdf, .html)."),
    title: str | None = typer.Option(None, "--title", help="Optional document title."),
) -> None:
    """Ingest a local file into the ORION retrieval store."""
    if not file.is_file():
        console.print(f"[red]Error:[/red] File not found: {file}")
        raise typer.Exit(code=1)
    ext = file.suffix.lower()
    if ext not in (".md", ".markdown", ".txt", ".pdf", ".htm", ".html"):
        console.print(
            f"[red]Error:[/red] Unsupported format '{ext}'. Supported: .md, .txt, .pdf, .html"
        )
        raise typer.Exit(code=1)

    runtime = _make_runtime()
    info = runtime.ingest_file(file, title=title)
    console.print(
        f"[green]Ingested[/green] '{info['title']}' — "
        f"{info['chunk_count']} chunks (id={info['document_id']})"
    )


@docs_app.command("list")
def cmd_docs_list() -> None:
    """List all indexed documents in the ORION store."""
    runtime = _make_runtime()
    render_documents(console, runtime.list_documents())


@docs_app.command("remove")
def cmd_docs_remove(document_id: str = typer.Argument(..., help="Document ID to remove.")) -> None:
    """Remove an indexed document by ID."""
    runtime = _make_runtime()
    if runtime.delete_document(document_id):
        console.print(f"[green]Removed[/green] document '{document_id}'.")
    else:
        console.print(f"[red]Document '{document_id}' not found.[/red]")
        raise typer.Exit(code=1)


@docs_app.command("clear")
def cmd_docs_clear() -> None:
    """Clear all indexed documents from the ORION store."""
    runtime = _make_runtime()
    runtime.document_store.clear()
    if runtime.persist_documents:
        runtime.document_store.save_to_file(runtime.home_dir / "documents.json")
    console.print("[dim]Cleared all indexed documents.[/dim]")


@config_app.command("show")
def cmd_config_show() -> None:
    """Display active configuration."""
    cfg = load_config()
    table = Table(title="ORION Configuration", box=None)
    table.add_column("Key", style="cyan")
    table.add_column("Value")
    for k, v in cfg.model_dump().items():
        table.add_row(k, str(v))
    console.print(table)


@config_app.command("get")
def cmd_config_get(key: str = typer.Argument(..., help="Configuration key.")) -> None:
    """Get a single configuration value."""
    cfg = load_config().model_dump()
    if key not in cfg:
        console.print(f"[red]Unknown config key:[/red] {key}")
        raise typer.Exit(code=1)
    console.print(str(cfg[key]))


@config_app.command("set")
def cmd_config_set(
    key: str = typer.Argument(..., help="Configuration key."),
    value: str = typer.Argument(..., help="New value."),
) -> None:
    """Set and persist a configuration key in ~/.orion/config.json."""
    cfg = load_config()
    data = cfg.model_dump()
    if key not in data:
        console.print(f"[red]Unknown config key:[/red] {key}")
        raise typer.Exit(code=1)

    current = data[key]
    parsed: Any = value
    if isinstance(current, bool):
        parsed = value.lower() in ("1", "true", "yes", "on")
    elif isinstance(current, int):
        parsed = int(value)
    elif isinstance(current, float):
        parsed = float(value)
    elif value.lower() in ("none", "null"):
        parsed = None

    updated = cfg.model_copy(update={key: parsed})
    path = save_config(updated)
    console.print(f"[green]Updated[/green] {key}={parsed} in {path}")


@config_app.command("reset")
def cmd_config_reset() -> None:
    """Reset persisted configuration to defaults."""
    path = save_config(OrionConfig())
    console.print(f"[dim]Reset configuration to defaults at {path}[/dim]")


@app.command("logs")
def cmd_logs(
    limit: int = typer.Option(20, "--limit", "-n", help="Maximum recent runs to show."),
    task_id: str | None = typer.Option(None, "--task-id", help="Filter by task ID prefix."),
    trace: bool = typer.Option(False, "--trace", "-t", help="Show node trace for newest match."),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON output."),
    clear: bool = typer.Option(False, "--clear", help="Clear saved execution logs."),
) -> None:
    """Inspect recent ORION execution logs and traces."""
    runtime = _make_runtime()
    if clear:
        runtime.run_logger.clear()
        console.print("[dim]Execution logs cleared.[/dim]")
        return

    entries = runtime.run_logger.list_runs(limit=limit, task_id=task_id)
    if json_out:
        console.print_json(json.dumps([e.model_dump() for e in entries]))
        return
    render_logs(console, entries, show_trace=trace)


@app.command("benchmark")
def cmd_benchmark(
    model: str | None = typer.Option(None, "--model", "-m", help="LiteLLM model identifier."),
    api_base: str | None = typer.Option(None, "--api-base", help="Optional LiteLLM API base URL."),
    baselines: list[str] | None = typer.Option(None, "--baselines", help="Baselines to run."),
    category: str | None = typer.Option(
        None, "--category", help="Filter category (factual|multi_hop|reasoning_math|adversarial)."
    ),
    output: Path | None = typer.Option(None, "--output", "-o", help="Save Markdown report to file."),
) -> None:
    """Run the ORION evaluation benchmark harness."""
    from adaptive_compiler.evaluation.baselines import BaselineType
    from adaptive_compiler.evaluation.benchmark import (
        format_markdown_report,
        run_benchmark,
    )

    runtime = _make_runtime(model=model, api_base=api_base, max_tokens=1024, timeout=60.0)
    selected: list[BaselineType] | None = None
    if baselines:
        try:
            selected = [BaselineType(b) for b in baselines]
        except ValueError as exc:
            console.print(f"[red]Error:[/red] invalid baseline name — {exc}")
            raise typer.Exit(code=1) from exc

    report = asyncio.run(
        run_benchmark(llm=runtime.gateway, baselines=selected, category=category)
    )
    md = format_markdown_report(report)
    if output is not None:
        output.write_text(md, encoding="utf-8")
        console.print(f"[green]Report saved to[/green] {output}")
    else:
        console.print(md)


@app.command("health")
def cmd_health(
    model: str | None = typer.Option(None, "--model", "-m", help="LiteLLM model identifier."),
    api_base: str | None = typer.Option(None, "--api-base", help="Optional LiteLLM API base URL."),
) -> None:
    """Quick health check of ORION configuration and model runtime reachability."""
    runtime = _make_runtime(model=model, api_base=api_base)
    status = asyncio.run(runtime.check_status())
    render_status(console, status)


@app.command("serve")
def cmd_serve(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", help="Bind port."),
) -> None:
    """(Optional) Launch the preserved FastAPI HTTP service."""
    import uvicorn

    from adaptive_compiler.api.server import create_app

    uvicorn.run(create_app(), host=host, port=port)


def main() -> None:
    """Entry point for the `orion` CLI command."""
    app()


if __name__ == "__main__":
    main()
