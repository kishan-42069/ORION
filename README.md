# ORION: Orchestrated Reasoning and Intelligent Operations Network

Adaptive Reasoning Compiler with Policy-Driven Adaptive RAG for Language Models.

Research Title: *Compiling Problems into Reasoning Programs: Adaptive Test-Time Computation and Retrieval for Language Models*

---

## What is ORION

ORION is a CLI-native, model-agnostic execution compiler and runtime that transforms user queries into dynamic Directed Acyclic Graphs (DAGs) of discrete reasoning and retrieval steps. Rather than routing all queries through a monolithic pipeline or static chain-of-thought prompt, ORION dynamically compiles an optimal execution topology tailored to the complexity, domain, freshness needs, and uncertainty profile of the task.

The system requires zero fine-tuning or weight modification. It orchestrates test-time compute and retrieval using a custom, dependency-free execution engine, providing provenance-grounded answers with verifiable citations and explicit epistemic uncertainty disclosures directly in the terminal.

---

## Why It Was Built

Standard Large Language Model pipelines exhibit two persistent operational failure modes:

1. **Static Compute Allocation**:
   Simple factual questions often waste tokens on unnecessary multi-step reasoning or repetitive retrieval queries. Conversely, complex multi-hop or contradictory queries fail under standard single-pass pipelines because they require iterative search, decomposition, and verification.

2. **Unverifiable Generation and Fragile Recovery**:
   Conventional retrieval-augmented generation (RAG) often suffers from hallucinated citations, prompt injection vulnerability from external corpora, and silent reasoning errors. When a step in a traditional pipeline fails, the entire workflow typically crashes or restarts from scratch, discarding valid intermediate work.

ORION addresses these challenges by introducing:
- **Adaptive Test-Time Compute**: Allocates reasoning depth, verification tiers, and retrieval rounds proportional to estimated task complexity and uncertainty.
- **Selective Replanning**: Diagnoses execution failures and prunes only the failed node and its downstream dependents, preserving valid intermediate state across retry budgets.
- **Strict Provenance and Epistemic Honesty**: Enforces citation integrity against retrieved chunks, sanitizes adversarial prompt injection patterns, and explicitly qualifies answers with uncertainty levels when evidence is conflicting or incomplete.
- **Zero Heavy Framework Lock-In**: Implements a standalone `graphlib` topological scheduler without dependency on external orchestration frameworks.

---

## How It Works

ORION processes every task through an end-to-end discrete compilation lifecycle:

1. **Task Profiling**  
   A fast pre-profiler heuristic gate checks trivial direct queries and self-contained math/logic tasks, falling back to model-assisted classification when needed to produce a validated `TaskProfile`.

2. **Strategy Routing and DAG Compilation**  
   Based on the profile, the compiler selects the minimal reliable strategy (`DIRECT`, `REASONING_FAST`, `RAG_FAST`, `REASONING_CHAIN`, `ADAPTIVE_RAG`, or `HYBRID_DECOMPOSED`) and generates a validated DAG of typed execution nodes.

3. **Asynchronous Topological Execution**  
   The custom DAG engine resolves dependencies and executes ready nodes under strict token, timeout, and call budgets.

4. **Adaptive Retrieval**  
   When external knowledge is required, the retrieval subsystem performs section-aware indexing, hybrid search (dense embeddings combined with lexical BM25 and section boosting), optional cross-encoder reranking, and evidence sufficiency assessments.

5. **Multi-Tier Verification and Selective Replanning**  
   Generated outputs pass through tiered verification checks:
   - Tier 1: Deterministic validation (JSON schema, Python syntax, AST arithmetic/equation checks).
   - Tier 2: Evidence grounding and claim entailment.
   - Tier 3: Semantic critique for high-complexity, high-uncertainty tasks.  
   If verification or execution fails, the diagnostics engine classifies the root cause and the replanner repairs the affected subgraph.

6. **Grounded Synthesis and Provenance Tracking**  
   Retrieved context is filtered for prompt injections before synthesis. The synthesizer cites source chunks (`[DocN]`), refuses deterministically when required evidence is missing, and attaches structured epistemic uncertainty disclosures.

---

## System Architecture

ORION is structured into clean, modular layers:

- **CLI Interface Layer (`adaptive_compiler.cli`)**: Typer + Rich terminal interface providing one-shot commands and an interactive multi-turn session (`main.py`, `session.py`, `renderers.py`).
- **Application Runtime Layer (`adaptive_compiler.application`)**: Coordinates initialization, `OrionConfig` (`~/.orion/config.json` + `ORION_*` environment variables), persistent sessions (`~/.orion/sessions/`), structured execution logs (`~/.orion/logs/runs.jsonl`), and the shared `OrionRuntime` pipeline.
- **Domain Layer (`adaptive_compiler.domain`)**: Pure Pydantic v2 schemas and enums defining task profiles, execution nodes, DAG definitions, budgets, and evidence models.
- **Task Profiler (`adaptive_compiler.profiler`)**: Heuristic gate and classifier-driven analyzers estimating task parameters and resource allocations.
- **Reasoning Compiler (`adaptive_compiler.compiler`)**: Dynamic topology builder translating task profiles into validated DAGs.
- **Async Runtime Engine (`adaptive_compiler.runtime`)**: Topological scheduler, execution context, and typed node executors supporting parallel batch execution and budget enforcement.
- **Adaptive RAG Controller (`adaptive_compiler.rag`)**: Structure/section-aware ingestion, in-memory hybrid BM25 + section-boosted store, PostgreSQL hybrid search, query planning, reranking, and evidence sufficiency checks.
- **Verification and Recovery (`adaptive_compiler.verifier`, `adaptive_compiler.recovery`)**: Multi-tier verification pipeline, failure diagnostics, and surgical DAG replanner.
- **Final Synthesizer (`adaptive_compiler.synthesizer`)**: Anti-injection filtering, provenance tracking, citation integrity checking, and epistemic uncertainty signaling.
- **Model and Storage Adapters (`adaptive_compiler.adapters`)**: Unified gateways for model inference (`LiteLLM` across Ollama, OpenAI, Anthropic, Gemini, vLLM), embeddings, cross-encoder reranking, and persistent vector/lexical storage (`PostgreSQL + pgvector`).
- **Evaluation and Observability (`adaptive_compiler.evaluation`, `adaptive_compiler.telemetry`)**: Benchmark harness with 8 baselines and ablation toggles, plus OpenTelemetry span tracing.
- **Optional Service Adapter (`adaptive_compiler.api`)**: FastAPI HTTP adapter delegating to `OrionRuntime`, retained for programmatic service usage via `orion serve`.

---

## Installation

### Prerequisites

- Python 3.12+ and `uv`
- Ollama (for local models) or an API key for a LiteLLM-supported provider
- Docker and Docker Compose (optional, for PostgreSQL + pgvector)

### Setup

```bash
uv sync --extra dev
```

*(If your workspace path prevents editable `.pth` resolution, prefix CLI invocations with `PYTHONPATH=src`.)*

---

## Usage

### Initialize Configuration

```bash
PYTHONPATH=src .venv/bin/python -m adaptive_compiler.cli init
```

Configuration is persisted to `~/.orion/config.json` (or `$ORION_HOME/config.json`) and can be overridden with `ORION_*` environment variables (such as `ORION_MODEL_NAME`, `ORION_API_BASE`, `ORION_TIMEOUT_SECONDS`, `ORION_ENABLE_HEURISTIC_GATE`).

### Interactive Terminal Session

```bash
PYTHONPATH=src .venv/bin/python -m adaptive_compiler.cli
```

Interactive slash commands:
- `/help` — Show available session commands
- `/new`, `/sessions`, `/load <id>`, `/history`, `/clear` — Manage persistent sessions
- `/ingest <file>`, `/docs` — Ingest `.md`, `.txt`, `.pdf`, or `.html` files and inspect indexed documents
- `/trace` — Inspect node-by-node execution trace and retrieved chunk scores for the last response
- `/retry`, `/model <name>`, `/stream`, `/status`, `/exit`

### CLI Commands

| Command | Purpose |
|---|---|
| `orion` | Launch the interactive multi-turn terminal session |
| `orion init` | Initialize ORION state directories and configuration |
| `orion status` | Display runtime, storage, document, and Ollama integration status |
| `orion models` | Display active model and discovered local Ollama models |
| `orion run "<query>"` | Execute a task (supports `--model`, `--source`, `--no-retrieval`, `--no-gate`, `--trace`, `--stream`, `--json`) |
| `orion ingest <file>` | Ingest and index a Markdown, TXT, PDF, or HTML document |
| `orion docs list \| remove \| clear` | Inspect or remove indexed documents |
| `orion config show \| get \| set \| reset` | View or update persisted configuration |
| `orion logs` | Inspect recent execution logs and node traces (`--limit`, `--task-id`, `--trace`, `--json`) |
| `orion benchmark` | Run the evaluation benchmark suite across baselines |
| `orion health` | Check active configuration and model runtime reachability |
| `orion serve` | Optionally start the FastAPI HTTP adapter |

### Examples

```bash
# Run a direct task with execution trace
PYTHONPATH=src .venv/bin/python -m adaptive_compiler.cli run "What is 2+2?" --trace

# Ingest a specification document and query sections
PYTHONPATH=src .venv/bin/python -m adaptive_compiler.cli ingest spec.md
PYTHONPATH=src .venv/bin/python -m adaptive_compiler.cli run "Compare Section 9 and Section 15" --trace

# Inspect configuration and recent execution logs
PYTHONPATH=src .venv/bin/python -m adaptive_compiler.cli config set model_name ollama/rnj-1-16k:latest
PYTHONPATH=src .venv/bin/python -m adaptive_compiler.cli logs --trace
```

### Run Tests

```bash
.venv/bin/pytest tests/
```
