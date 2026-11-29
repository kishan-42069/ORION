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
| Phase 4 | Reasoning Compiler & Dynamic DAG Topologies (115 tests passing) | Completed ✅ |
| Phase 5 | Ingestion, Hybrid Search & Adaptive RAG Controller (149 tests passing) | Completed ✅ |
| **Phase 6** | **Async Execution Runtime & State Engine (Topological scheduler)** | **✅ Completed (22 tests)** |
| **Phase 7** | **Multi-Tier Verifier & Selective Replanner** | **✅ Completed (71 tests)** |
| **Phase 8** | **Provenance-Grounded Final Synthesizer** | **✅ Completed (39 tests)** |
| **Phase 9** | **Comprehensive Benchmark Harness & Baselines** | **✅ Completed (40 tests)** |
| **Phase 10** | **FastAPI REST Service, CLI & Tracing Telemetry** | **✅ Completed (37 tests)** |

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
  - `docker/`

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
  - `TaskProfile`: Validated output of the profiler with complexity/uncertainty scores.
  - `ExecutionNode`: Single graph node with strict state machine transitions (`PENDING -> RUNNING -> COMPLETED/FAILED/SKIPPED`).
  - `ExecutionGraphModel`: Pydantic representation for graph serialization.
  - `ExecutionTrace`: Run telemetry and resource tracking.
- [x] Implement `src/adaptive_compiler/domain/rag_models.py`:
  - `EvidenceChunk`: Automated SHA-256 chunk hashing, dense/lexical/rerank scores.
  - `EvidenceAssessment`: `state: SufficiencyState`, `grounded_claims: list[dict[str, str]]`, `contradictions: list[dict[str, str]]`, `missing_information_queries: list[str]`, `confidence_score: float`.
  - `QueryPlan`: `task_id: str`, `retrieval_route: RetrievalRoute`, `sub_queries: list[str]`, `step_index: int`, `max_rounds: int`.

### Step 1.3: Custom DAG Engine (`runtime/graph.py`)
- [x] Implement `src/adaptive_compiler/runtime/graph.py`:
  - Zero-external-framework core using standard `graphlib.TopologicalSorter`.
  - `DAG`:
    - `add_node(node: ExecutionNode)`: Adds node and validates identity.
    - `add_edge(from_node_id: str, to_node_id: str)`: Registers dependency and performs cycle detection.
    - `get_topological_order() -> list[str]`: Returns valid linear order.
    - `get_independent_batches() -> list[list[str]]`: Groups nodes by topological tier for parallel execution.
    - `update_node_status(node_id: str, status: NodeStatus)`: Enforces valid state machine transitions.
    - `to_mermaid() -> str`: Generates clean, standard Mermaid flowchart syntax (`graph TD`).
    - `to_model() -> ExecutionGraphModel` & `from_model(model: ExecutionGraphModel) -> DAG`: Lossless serialization.

### Step 1.4: Unit Tests (`tests/unit/`)
- [x] Implement `tests/unit/test_domain_models.py` (20 tests).
- [x] Implement `tests/unit/test_graph.py` (24 tests).
- [x] Verify all 44 unit tests pass with strict typing.

---

## 3. Phase 2 Detailed Breakdown: Model Gateway & Vector Store Adapters

Phase 2 establishes the physical infrastructure connectors: unified LiteLLM client for local Ollama/vLLM models and external cloud providers, PostgreSQL + pgvector async storage adapter, BGE-M3 embeddings, and BGE cross-encoder reranker.

### Step 2.1: Local Infrastructure (`docker/`)
- [x] `docker/docker-compose.yml`: PostgreSQL 16 + pgvector, Redis, Ollama.
- [x] `docker/init_db.sql`: Schema DDL with HNSW vector index and FTS GIN index.

### Step 2.2: Unified Model Gateway (`adapters/llm.py`)
- [x] LiteLLM async wrapper with structured JSON schema injection and fence stripping.

### Step 2.3: PostgreSQL + pgvector Storage Adapter (`adapters/storage.py`)
- [x] Connection pooling, transactional batch upserts, dense cosine search, lexical FTS search.

### Step 2.4: BGE-M3 Dense Embedding Adapter (`adapters/embeddings.py`)
- [x] Sentence Transformers wrapper with lazy loading and L2 normalization.

### Step 2.5: BGE-Reranker-Large Cross-Encoder Adapter (`adapters/reranker.py`)
- [x] FlagEmbedding cross-encoder wrapper with lazy loading.

### Step 2.6: Integration Test Suite (`tests/integration/`)
- [x] 30 integration tests verifying LLM completions, storage operations, embeddings, and reranker (74 total tests passing).

---

## 4. Phase 3 Detailed Breakdown: Task Profiler & Dynamic Strategy Selection

Phase 3 establishes the task profiling layer: dual-path classification (fast regex & rule heuristics, followed by model-assisted classification), and dynamic resource budget allocation.

### Step 3.1: Fast Heuristic Rules (`profiler/heuristic.py`)
- [x] Regex matching for arithmetic, equations, code syntax, greetings, freshness terms, attachments.

### Step 3.2: Model-Assisted Classifier (`profiler/classifier.py`)
- [x] Structured Pydantic schema `ClassifierOutput`, deterministic temperature 0.0 classification.

### Step 3.3: Unified Profiling Service (`profiler/service.py`)
- [x] Heuristic filter first; fallback to classifier if inconclusive. Dynamic budget allocation.

### Step 3.4: Unit Tests (`tests/unit/test_profiler.py`)
- [x] 16 unit tests (90 total tests passing).

---

## 5. Phase 4 Detailed Breakdown: Reasoning Compiler & Dynamic Topologies

Phase 4 establishes the reasoning compiler that maps a `TaskProfile` to one of four budgeted execution topologies:
- Direct Path (1-3 nodes)
- Reasoning-Only Chain (7 nodes with parallel decomposition and comparison)
- Adaptive RAG Path (7 nodes pipeline)
- Hybrid Decomposed Path (9 nodes combining parallel reasoning and retrieval)

### Step 4.1: Topologies Builder (`compiler/strategies.py`)
- [x] Four builder functions mapping task complexity and type to distinct DAG architectures with explicit token/timeout budgets per node.

### Step 4.2: Reasoning Compiler (`compiler/compiler.py`)
- [x] Strategy router mapping `TaskProfile` to concrete execution graphs with budget allocation.

### Step 4.3: Unit Tests (`tests/unit/test_compiler.py`)
- [x] 25 unit tests (115 total tests passing).

---

## 6. Phase 5 Detailed Breakdown: Adaptive RAG Subsystem

Phase 5 establishes the complete retrieval pipeline: document loaders, chunking, concurrent hybrid search with Reciprocal Rank Fusion, cross-encoder reranking, query planning, evidence sufficiency evaluation, and bounded iterative retrieval loops.

### Step 5.1: Ingestion & Chunking (`rag/ingestion.py`)
- [x] Markdown header splitting, PDF loader, TXT loader, HTML loader with script/style stripping.
- [x] Sliding-window token chunker with configurable size and overlap.
- [x] Deterministic SHA-256 chunk IDs and metadata preservation.

### Step 5.2: Hybrid Search & Reciprocal Rank Fusion (`rag/hybrid_search.py`)
- [x] Concurrent dense vector search + lexical FTS search via `asyncio.gather`.
- [x] Reciprocal Rank Fusion ($k=60$) score accumulation and ranking.

### Step 5.3: Cross-Encoder Reranking & Deduplication (`rag/rerank.py`)
- [x] BGE-reranker cross-encoder scoring.
- [x] Semantic deduplication (cosine similarity $> 0.92$).
- [x] Lexical deduplication (Jaccard token overlap $> 0.85$).

### Step 5.4: Query Planner (`rag/query_planner.py`)
- [x] Multi-query generator (3–5 diverse variations).
- [x] Query rewriter for clarity and retrieval-friendliness.
- [x] Multi-hop query decomposer producing ordered sub-queries.

### Step 5.5: Evidence Sufficiency & Stop Conditions (`rag/sufficiency.py`)
- [x] LLM sufficiency evaluation producing `EvidenceAssessment`.
- [x] Four prioritized stop conditions: SUFFICIENT, max rounds, budget exhausted, diminishing returns ($\epsilon=0.05$).
- [x] Marginal information gain calculation across retrieval rounds.

### Step 5.6: Adaptive RAG Controller (`rag/controller.py`)
- [x] Orchestrates bounded retrieval loop: `QueryPlan -> [hybrid_search -> rerank -> sufficiency] * <= max_rounds`.
- [x] Adversarial defense: wraps chunks in isolated `<evidence id="..." source="...">` XML blocks.
- [x] Handles `NO_RETRIEVAL`, `SINGLE_RETRIEVAL`, `MULTI_QUERY`, and `DECOMPOSED_RETRIEVAL`.

### Step 5.7: Unit Tests (`tests/unit/test_rag.py`)
- [x] 34 unit tests covering ingestion, hybrid search, reranking, query planning, sufficiency evaluation, and controller orchestration (149 total tests passing).

---

## 7. Operational Rules & Verification Protocol
- **Code Comments:** Kept minimal — strictly explaining what the file does, what the class/function does, and non-obvious logic.
- **Commands:** All setup, package installs, and test runs are handed to the user to execute directly in the terminal to conserve context and tokens.
- **Strict Typing:** All modules must pass `mypy --strict` with zero type errors.
