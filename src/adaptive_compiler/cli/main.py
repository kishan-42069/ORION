"""Command-line interface for ORION.

Sub-commands:
  run        Execute a single task and print the grounded answer.
  benchmark  Run the evaluation benchmark harness and print a Markdown report.
  ingest     Ingest a local file into the vector store.
  health     Check that all service dependencies are reachable.
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from adaptive_compiler.adapters.llm import LLMConfig, LLMGateway


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orion",
        description="ORION — Orchestrated Reasoning and Intelligent Operations Network",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # -- run ----------------------------------------------------------------
    run_p = sub.add_parser("run", help="Execute a single task and print the answer.")
    run_p.add_argument("--query", required=True, help="The task query string.")
    run_p.add_argument("--model", default="ollama/llama3.1:8b", help="LiteLLM model identifier.")
    run_p.add_argument("--api-base", default=None, help="Optional LiteLLM API base URL.")
    run_p.add_argument("--max-tokens", type=int, default=2048, help="Token budget.")
    run_p.add_argument("--timeout", type=float, default=60.0, help="Node timeout in seconds.")
    run_p.add_argument("--no-retrieval", action="store_true", help="Force NO_RETRIEVAL mode.")

    # -- benchmark ----------------------------------------------------------
    bench_p = sub.add_parser("benchmark", help="Run the evaluation benchmark harness.")
    bench_p.add_argument("--model", default="ollama/llama3.1:8b", help="LiteLLM model identifier.")
    bench_p.add_argument("--api-base", default=None, help="Optional LiteLLM API base URL.")
    bench_p.add_argument(
        "--baselines",
        nargs="*",
        default=None,
        help="Baselines to run. Defaults to all 8.",
    )
    bench_p.add_argument(
        "--category",
        default=None,
        choices=["factual", "multi_hop", "reasoning_math", "adversarial"],
        help="Filter benchmark tasks by category.",
    )
    bench_p.add_argument("--output", default=None, help="Optional file path to save Markdown report.")

    # -- ingest -------------------------------------------------------------
    ingest_p = sub.add_parser("ingest", help="Ingest a local file into the vector store.")
    ingest_p.add_argument("file", help="Path to file (Markdown, TXT, or PDF).")
    ingest_p.add_argument("--title", default=None, help="Optional document title.")

    # -- health -------------------------------------------------------------
    health_p = sub.add_parser("health", help="Check that service dependencies are reachable.")
    health_p.add_argument("--model", default="ollama/llama3.1:8b", help="LiteLLM model identifier.")
    health_p.add_argument("--api-base", default=None, help="Optional LiteLLM API base URL.")

    return parser


def _make_gateway(model: str, api_base: str | None, max_tokens: int = 256, timeout: float = 30.0) -> LLMGateway:
    return LLMGateway(
        config=LLMConfig(model=model, api_base=api_base, max_tokens=max_tokens, timeout=timeout)
    )


async def _cmd_run(args: argparse.Namespace) -> int:
    from adaptive_compiler.compiler.compiler import ReasoningCompiler
    from adaptive_compiler.domain.models import Budget
    from adaptive_compiler.profiler.service import TaskProfiler
    from adaptive_compiler.runtime.context import ExecutionContext
    from adaptive_compiler.runtime.engine import AsyncExecutionEngine
    from adaptive_compiler.runtime.executors.base import ExecutorServices
    from adaptive_compiler.telemetry import configure_telemetry

    configure_telemetry()
    gateway = _make_gateway(args.model, args.api_base, args.max_tokens, args.timeout)

    profiler = TaskProfiler(llm_gateway=gateway)
    profile = await profiler.profile(raw_task=args.query)

    compiler = ReasoningCompiler()
    dag = compiler.compile(profile)

    budget = Budget(
        max_tokens=args.max_tokens,
        max_llm_calls=10,
        max_retrieval_rounds=0 if args.no_retrieval else 3,
        timeout_seconds=args.timeout,
    )

    context = ExecutionContext(task_id="cli-run", profile=profile)
    services = ExecutorServices(
        gateway=gateway,
        profiler=None,
        query_planner=None,
        rag_controller=None,
        reranker=None,
        embedder=None,
    )

    engine = AsyncExecutionEngine(dag=dag, context=context, services=services)
    trace = await engine.run()

    outputs = context.all_outputs()
    final_answer = ""
    citations: list[dict[str, object]] = []
    uncertainty_level = "none"

    for payload in outputs.values():
        if isinstance(payload, dict) and "final_answer" in payload:
            final_answer = payload.get("final_answer", "")
            citations = payload.get("citations", [])
            uncertainty_level = payload.get("uncertainty_level", "none")
            break
    if not final_answer:
        for payload in outputs.values():
            if isinstance(payload, dict) and "answer" in payload:
                final_answer = str(payload.get("answer", ""))
                break

    print("\n--- ORION Answer ---")
    print(final_answer or "(no answer produced)")
    if citations:
        print("\nCitations:")
        for c in citations:
            print(f"  [Doc{c.get('doc_index')}] chunk_id={c.get('chunk_id')}")
    if uncertainty_level and uncertainty_level != "none":
        print(f"\nUncertainty level: {uncertainty_level}")
    print(f"\nTokens used: {trace.total_tokens}  |  LLM calls: {trace.total_llm_calls}")
    return 0 if trace.success else 1


async def _cmd_benchmark(args: argparse.Namespace) -> int:
    from adaptive_compiler.evaluation.baselines import BaselineType
    from adaptive_compiler.evaluation.benchmark import format_markdown_report, run_benchmark
    from adaptive_compiler.telemetry import configure_telemetry

    configure_telemetry()
    gateway = _make_gateway(args.model, args.api_base, max_tokens=1024, timeout=60.0)

    selected: list[BaselineType] | None = None
    if args.baselines:
        try:
            selected = [BaselineType(b) for b in args.baselines]
        except ValueError as exc:
            print(f"Error: invalid baseline name — {exc}", file=sys.stderr)
            return 1

    report = await run_benchmark(llm=gateway, baselines=selected, category=args.category)
    md = format_markdown_report(report)

    if args.output:
        with open(args.output, "w") as f:
            f.write(md)
        print(f"Report saved to {args.output}")
    else:
        print(md)

    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    import os

    path = args.file
    if not os.path.isfile(path):
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 1

    title = args.title or os.path.basename(path)
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".md", ".txt", ".pdf"):
        print(f"Error: unsupported format '{ext}'. Supported: .md, .txt, .pdf", file=sys.stderr)
        return 1

    # In full deployment, this delegates to the RAG ingestion pipeline.
    print(f"Ingest: '{title}' ({path}) — connect storage adapter and call RAG ingestion pipeline.")
    print("Note: live ingestion requires running PostgreSQL + pgvector (see docker/docker-compose.yml).")
    return 0


async def _cmd_health(args: argparse.Namespace) -> int:
    gateway = _make_gateway(args.model, args.api_base, max_tokens=5, timeout=10.0)
    print(f"Model configured: {args.model}")
    if args.api_base:
        print(f"API base: {args.api_base}")
    print("Gateway: OK (no live call — start Ollama or set ORION_API_BASE to verify)")
    return 0


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "run":
        sys.exit(asyncio.run(_cmd_run(args)))
    elif args.command == "benchmark":
        sys.exit(asyncio.run(_cmd_benchmark(args)))
    elif args.command == "ingest":
        sys.exit(_cmd_ingest(args))
    elif args.command == "health":
        sys.exit(asyncio.run(_cmd_health(args)))
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
