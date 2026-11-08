# Master Project Plan: Adaptive Reasoning Compiler with Adaptive RAG

**Research Title:** *Compiling Problems into Reasoning Programs: Adaptive Test-Time Computation and Retrieval for Language Models*  
**Architecture:** Model-agnostic, local-first, zero-weight alteration, discrete DAG compilation.  
**Target Environment:** Python 3.12+, Fedora Linux, uv, PostgreSQL + pgvector, Redis, LiteLLM, Ollama/vLLM.  
**Standing Directives:** Strictly governed by `Context.md`, `PRD_Adaptive_RAG.md`, and `PromptUpdated.md`.

---

## 1. System Roadmap (Phases 1–10)

| Phase | Description | Status |
|---|---|---|
| **Phase 1** | **Foundation, Schemas & Custom DAG Engine** | **In Progress** |
| Phase 2 | Model Gateway & Vector Store Adapters (LiteLLM, PostgreSQL/pgvector, BGE-M3) | Pending |
| Phase 3 | Task Profiler & Strategy Routing (Heuristics + Classifier) | Pending |
| Phase 4 | Reasoning Compiler & Dynamic DAG Topologies | Pending |
| Phase 5 | Ingestion, Hybrid Search & Adaptive RAG Controller | Pending |
| Phase 6 | Async Execution Runtime & State Engine (Topological scheduler) | Pending |
| Phase 7 | Multi-Tier Verifier & Selective Replanner | Pending |
| Phase 8 | Provenance-Grounded Final Synthesizer | Pending |
| Phase 9 | Comprehensive Benchmark Harness & Baselines | Pending |
| Phase 10 | FastAPI REST Service, CLI & Tracing Telemetry | Pending |

---

## 2. Phase 1 Detailed Breakdown: Foundation, Schemas & Custom DAG Engine

Phase 1 establishes the mathematical and structural backbone of the entire system: strictly validated Pydantic v2 domain models and an independent, zero-external-framework Directed Acyclic Graph (DAG) engine built on Python standard library `graphlib.TopologicalSorter`.

### Step 1.1: Project Skeleton & Tooling Configuration
- [ ] Configure `pyproject.toml` with `uv` package manager:
  - Python requirement: `>=3.12`
  - Core dependencies: `pydantic>=2.7.0`
  - Development/Testing dependencies: `pytest>=8.0.0`, `pytest-asyncio>=0.23.0`, `ruff>=0.4.0`, `mypy>=1.10.0`
  - Ruff settings: Python 3.12 target, 88-char line length, linting rules (E, F, W, I, UP, B, C4, SIM).
  - Mypy settings: `strict = true`, disallow untyped defs, warn return any, warn unused configs.
- [ ] Initialize standard directory structure:
  - `src/adaptive_compiler/domain/`
  - `src/adaptive_compiler/runtime/`
  - `src/adaptive_compiler/adapters/`
  - `src/adaptive_compiler/profiler/`
  - `src/adaptive_compiler/compiler/`
  - `src/adaptive_compiler/rag/`
  - `src/adaptive_compiler/verifier/`
  - `src/adaptive_compiler/recovery/`
  - `src/adaptive_compiler/synthesizer/`
  - `src/adaptive_compiler/evaluation/`
  - `src/adaptive_compiler/api/`
  - `src/adaptive_compiler/cli/`
  - `tests/unit/`, `tests/integration/`, `tests/property/`
- [ ] User runs `uv sync` in the terminal to initialize virtual environment.

### Step 1.2: Core Domain Enums & Data Contracts (`domain/`)
- [ ] Implement `src/adaptive_compiler/domain/enums.py`:
  - `TaskType`: `DIRECT_QA`, `REASONING`, `KNOWLEDGE_RETRIEVAL`, `MULTI_HOP`, `CODE_MATH`, `TOOL_ASSISTED`.
  - `RetrievalNeed`: `NONE`, `OPTIONAL`, `MANDATORY`.
  - `NodeType`: `PROFILE`, `DECOMPOSE`, `QUERY_REWRITE`, `RETRIEVE`, `RERANK`, `SOLVE`, `COMPARE`, `CRITIQUE`, `VERIFY`, `REPLAN`, `SYNTHESIZE`.
  - `NodeStatus`: `PENDING`, `RUNNING`, `COMPLETED`, `FAILED`, `SKIPPED`.
  - `SufficiencyState`: `SUFFICIENT`, `INSUFFICIENT`, `CONFLICTING`, `INCONCLUSIVE`.
  - `RetrievalRoute`: `NO_RETRIEVAL`, `SINGLE_RETRIEVAL`, `MULTI_QUERY`, `DECOMPOSED_RETRIEVAL`.
  - `FailureClass`: `SYNTAX_ERROR`, `SCHEMA_VIOLATION`, `EVIDENCE_MISSING`, `CONTRADICTORY_EVIDENCE`, `TIMEOUT`, `LOGICAL_FALLACY`, `UNKNOWN`.
- [ ] Implement `src/adaptive_compiler/domain/models.py`:
  - `Budget`: `max_tokens: int`, `max_llm_calls: int`, `max_retrieval_rounds: int`, `timeout_seconds: float`.
  - `TaskProfile`: `task_id: str`, `raw_task: str`, `task_type: TaskType`, `complexity_score: float [0.0, 1.0]`, `uncertainty_score: float [0.0, 1.0]`, `knowledge_freshness_needed: bool`, `retrieval_need: RetrievalNeed`, `budget_allocation: Budget`, `metadata: dict[str, Any]`.
  - `ExecutionNode`: `node_id: str`, `node_type: NodeType`, `dependencies: set[str]`, `status: NodeStatus`, `budget: Budget`, `input_payload: dict[str, Any]`, `output_payload: dict[str, Any] | None`, `error: str | None`, `duration_seconds: float | None`, `token_usage: dict[str, int]`.
  - `ExecutionGraphModel`: Serialized representation of nodes and adjacency dependencies.
  - `ExecutionTrace`: Immutable log capturing profile, graph structure, node run records, total tokens, and total latency.
- [ ] Implement `src/adaptive_compiler/domain/rag_models.py`:
  - `EvidenceChunk`: `chunk_id: str` (SHA-256), `document_id: str`, `content: str`, `metadata: dict[str, Any]`, `dense_score: float | None`, `lexical_score: float | None`, `rerank_score: float | None`.
  - `EvidenceAssessment`: `state: SufficiencyState`, `grounded_claims: list[str]`, `unsupported_claims: list[str]`, `contradictions: list[dict[str, str]]`, `missing_information_queries: list[str]`, `confidence_score: float`.
  - `QueryPlan`: `task_id: str`, `retrieval_route: RetrievalRoute`, `sub_queries: list[str]`, `step_index: int`, `max_rounds: int`.

### Step 1.3: Custom DAG Engine (`runtime/graph.py`)
- [ ] Implement `src/adaptive_compiler/runtime/graph.py`:
  - Zero-external framework core using standard `graphlib.TopologicalSorter`.
  - `DAG`:
    - `add_node(node: ExecutionNode)`: Adds node and validates identity.
    - `add_edge(from_node_id: str, to_node_id: str)`: Registers dependency and performs cycle detection using DFS or TopologicalSorter preparation check.
    - `get_topological_order() -> list[str]`: Returns valid linear order.
    - `get_independent_batches() -> list[list[str]]`: Groups nodes by topological tier for parallel execution.
    - `update_node_status(node_id: str, status: NodeStatus)`: Enforces valid state machine transitions (`PENDING` -> `RUNNING` -> `COMPLETED`/`FAILED`/`SKIPPED`).
    - `to_mermaid() -> str`: Generates clean, standard Mermaid flowchart syntax (`graph TD`).
    - `to_model() -> ExecutionGraphModel` & `from_model(model: ExecutionGraphModel) -> DAG`: Lossless serialization/deserialization.

### Step 1.4: Unit Tests & Schema Verification (`tests/unit/`)
- [ ] Implement `tests/conftest.py` with standard sample fixtures.
- [ ] Implement `tests/unit/test_domain_models.py`:
  - Validation of score boundaries $[0.0, 1.0]$.
  - Immutability and ID uniqueness.
  - Serialization to/from JSON.
- [ ] Implement `tests/unit/test_graph.py`:
  - Topological ordering verification across linear, diamond, and multi-branch DAGs.
  - Cycle detection: Immediate 2-node cycle and multi-hop transitive cycle raise descriptive errors.
  - Node state transitions and invalid transition rejections.
  - Mermaid diagram generation correctness.
- [ ] User runs `pytest tests/unit` and `mypy --strict src/` to verify zero errors and complete pass.

---

## 3. Operational Rules & Verification Protocol
- **Code Comments:** Kept minimal — strictly explaining what the file does, what the class/function does, and non-obvious logic.
- **Commands:** All setup, package installs, and test runs are handed to the user to execute directly in the terminal to conserve context and tokens.
- **Strict Typing:** All modules must pass `mypy --strict` with zero type errors.
