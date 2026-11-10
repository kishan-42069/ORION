# Master Project Plan: Adaptive Reasoning Compiler with Adaptive RAG

**Research Title:** *Compiling Problems into Reasoning Programs: Adaptive Test-Time Computation and Retrieval for Language Models*  
**Architecture:** Model-agnostic, local-first, zero-weight alteration, discrete DAG compilation.  
**Target Environment:** Python 3.12+, Fedora Linux, uv, PostgreSQL + pgvector, Redis, LiteLLM, Ollama/vLLM.  
**Standing Directives:** Strictly governed by `Context.md`, `PRD_Adaptive_RAG.md`, and `PromptUpdated.md`.

---

## 1. System Roadmap (Phases 1–10)

| Phase | Description | Status |
|---|---|---|
| Phase 1 | Foundation, Schemas & Custom DAG Engine (44 unit tests passing) | Completed ✅ |
| Phase 2 | Model Gateway & Vector Store Adapters (74 tests passing) | Completed ✅ |
| Phase 3 | Task Profiler & Strategy Routing (90 tests passing) | Completed ✅ |
| **Phase 4** | **Reasoning Compiler & Dynamic DAG Topologies** | **In Progress** |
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
- [x] Configure `pyproject.toml` with `uv` package manager:
  - Python requirement: `>=3.12`
  - Core dependencies: `pydantic>=2.7.0`
  - Development/Testing dependencies: `pytest>=8.0.0`, `pytest-asyncio>=0.23.0`, `ruff>=0.4.0`, `mypy>=1.10.0`
  - Ruff settings: Python 3.12 target, 88-char line length, linting rules (E, F, W, I, UP, B, C4, SIM).
  - Mypy settings: `strict = true`, disallow untyped defs, warn return any, warn unused configs.
- [x] Initialize standard directory structure:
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
- [x] User runs `uv sync` in the terminal to initialize virtual environment.

### Step 1.2: Core Domain Enums & Data Contracts (`domain/`)
- [x] Implement `src/adaptive_compiler/domain/enums.py`:
  - `TaskType`: `DIRECT_QA`, `REASONING`, `KNOWLEDGE_RETRIEVAL`, `MULTI_HOP`, `CODE_MATH`, `TOOL_ASSISTED`.
  - `RetrievalNeed`: `NONE`, `OPTIONAL`, `MANDATORY`.
  - `NodeType`: `PROFILE`, `DECOMPOSE`, `QUERY_REWRITE`, `RETRIEVE`, `RERANK`, `SOLVE`, `COMPARE`, `CRITIQUE`, `VERIFY`, `REPLAN`, `SYNTHESIZE`.
  - `NodeStatus`: `PENDING`, `RUNNING`, `COMPLETED`, `FAILED`, `SKIPPED`.
  - `SufficiencyState`: `SUFFICIENT`, `INSUFFICIENT`, `CONFLICTING`, `INCONCLUSIVE`.
  - `RetrievalRoute`: `NO_RETRIEVAL`, `SINGLE_RETRIEVAL`, `MULTI_QUERY`, `DECOMPOSED_RETRIEVAL`.
  - `FailureClass`: `SYNTAX_ERROR`, `SCHEMA_VIOLATION`, `EVIDENCE_MISSING`, `CONTRADICTORY_EVIDENCE`, `TIMEOUT`, `LOGICAL_FALLACY`, `UNKNOWN`.
- [x] Implement `src/adaptive_compiler/domain/models.py`:
  - `Budget`: `max_tokens: int`, `max_llm_calls: int`, `max_retrieval_rounds: int`, `timeout_seconds: float`.
  - `TaskProfile`: `task_id: str`, `raw_task: str`, `task_type: TaskType`, `complexity_score: float [0.0, 1.0]`, `uncertainty_score: float [0.0, 1.0]`, `knowledge_freshness_needed: bool`, `retrieval_need: RetrievalNeed`, `budget_allocation: Budget`, `metadata: dict[str, Any]`.
  - `ExecutionNode`: `node_id: str`, `node_type: NodeType`, `dependencies: set[str]`, `status: NodeStatus`, `budget: Budget`, `input_payload: dict[str, Any]`, `output_payload: dict[str, Any] | None`, `error: str | None`, `duration_seconds: float | None`, `token_usage: dict[str, int]`.
  - `ExecutionGraphModel`: Serialized representation of nodes and adjacency dependencies.
  - `ExecutionTrace`: Immutable log capturing profile, graph structure, node run records, total tokens, and total latency.
- [x] Implement `src/adaptive_compiler/domain/rag_models.py`:
  - `EvidenceChunk`: `chunk_id: str` (SHA-256), `document_id: str`, `content: str`, `metadata: dict[str, Any]`, `dense_score: float | None`, `lexical_score: float | None`, `rerank_score: float | None`.
  - `EvidenceAssessment`: `state: SufficiencyState`, `grounded_claims: list[str]`, `unsupported_claims: list[str]`, `contradictions: list[dict[str, str]]`, `missing_information_queries: list[str]`, `confidence_score: float`.
  - `QueryPlan`: `task_id: str`, `retrieval_route: RetrievalRoute`, `sub_queries: list[str]`, `step_index: int`, `max_rounds: int`.

### Step 1.3: Custom DAG Engine (`runtime/graph.py`)
- [x] Implement `src/adaptive_compiler/runtime/graph.py`:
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
- [x] Implement `tests/conftest.py` with standard sample fixtures.
- [x] Implement `tests/unit/test_domain_models.py`:
  - Validation of score boundaries $[0.0, 1.0]$.
  - Immutability and ID uniqueness.
  - Serialization to/from JSON.
- [x] Implement `tests/unit/test_graph.py`:
  - Topological ordering verification across linear, diamond, and multi-branch DAGs.
  - Cycle detection: Immediate 2-node cycle and multi-hop transitive cycle raise descriptive errors.
  - Node state transitions and invalid transition rejections.
  - Mermaid diagram generation correctness.
- [x] User runs `pytest tests/unit` (44/44 passing) and `mypy --strict src/` to verify zero errors and complete pass.

---


## 3. Phase 2 Detailed Breakdown: Model Gateway & Vector Store Adapters

Phase 2 establishes the external communication layer: model-agnostic LLM interface (LiteLLM), PostgreSQL + pgvector storage and hybrid retrieval, BGE-M3 embeddings, and cross-encoder reranker.

### Step 2.1: Dependency Specification
- [x] Update `pyproject.toml` with `litellm`, `asyncpg`, `pgvector`, `sentence-transformers`, `FlagEmbedding`, `numpy`, and `pytest-mock`.
- [x] User runs `uv sync --extra dev` in terminal to sync dependencies into the environment.

### Step 2.2: Unified Model Gateway (`adapters/llm.py`)
- [x] Implement `LLMGateway`:
  - Unified `complete()` and `complete_structured()` methods via `litellm`.
  - JSON Schema injection for local Ollama/vLLM models without native JSON mode.
  - Token and latency tracking.

### Step 2.3: Storage Adapter (`adapters/storage.py`)
- [x] Implement `StorageAdapter`:
  - `asyncpg` connection pool lifecycle (`connect()`, `close()`).
  - DDL initialization: `vector` extension, `documents` table, `chunks` table, HNSW cosine index, FTS GIN index.
  - Document and chunk upsert methods (single and transactional batch).
  - Dense vector cosine similarity search.
  - Full-text search using `ts_rank` and `plainto_tsquery`.

### Step 2.4: Embedding Adapter (`adapters/embeddings.py`)
- [x] Implement `EmbeddingAdapter`:
  - Lazy loading of `BAAI/bge-m3` via Sentence Transformers.
  - Batched vector encoding with L2 normalization.
  - Query embedding and dimension inspection.

### Step 2.5: Cross-Encoder Reranker (`adapters/reranker.py`)
- [x] Implement `RerankerAdapter`:
  - Lazy loading of `BAAI/bge-reranker-large` via FlagEmbedding.
  - Passage scoring and chunk reranking by descending score.

### Step 2.6: Integration Test Suite (`tests/integration/`)
- [x] Implement `tests/integration/test_llm_adapter.py` (chat completion, structured outputs, markdown fence stripping).
- [x] Implement `tests/integration/test_embeddings_reranker.py` (lazy loading, batch embedding, reranking sort order).
- [x] Implement `tests/integration/test_storage_adapter.py` (connection pool lifecycle, DDL execution, upserts, dense & lexical searches).
- [x] User runs `uv run pytest tests/` in terminal to verify all tests pass (74/74 passing).


## 4. Phase 3 Detailed Breakdown: Task Profiler & Dynamic Strategy Selection

Phase 3 establishes the task profiling layer: dual-path classification (fast regex & rule heuristics, followed by model-assisted classification), and dynamic resource budget allocation.

### Step 3.1: Fast Heuristic Rules (`profiler/heuristic.py`)
- [x] Implement `HeuristicResult` and `apply_heuristics()`:
  - Fast regex matching for arithmetic, equations, code syntax, greetings, freshness terms, and attachments.
  - Zero token cost, sub-millisecond execution.

### Step 3.2: Model-Assisted Classifier (`profiler/classifier.py`)
- [x] Implement `TaskClassifier`:
  - Structured Pydantic schema `ClassifierOutput`.
  - JSON schema prompt augmentation via `LLMGateway`.
  - Deterministic temperature 0.0 classification for ambiguous requests.

### Step 3.3: Unified Profiling Service (`profiler/service.py`)
- [x] Implement `TaskProfiler` and `allocate_budget()`:
  - Heuristic filter first; fallback to classifier if inconclusive.
  - Dynamic budget allocation based on task type, complexity, and retrieval need.
  - User constraint overrides.

### Step 3.4: Unit Tests (`tests/unit/test_profiler.py`)
- [x] 16 comprehensive unit tests verifying heuristic matches, classifier invocations, budget scaling, and service fallbacks (100% pass rate).

## 5. Operational Rules & Verification Protocol
- **Code Comments:** Kept minimal — strictly explaining what the file does, what the class/function does, and non-obvious logic.
- **Commands:** All setup, package installs, and test runs are handed to the user to execute directly in the terminal to conserve context and tokens.
- **Strict Typing:** All modules must pass `mypy --strict` with zero type errors.
