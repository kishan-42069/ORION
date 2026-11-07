# Product Requirements Document (PRD)
## Adaptive Reasoning Compiler for LLMs with Adaptive RAG

**Research title:** *Compiling Problems into Reasoning Programs: Adaptive Test-Time Computation and Retrieval for Language Models*  
**Version:** 2.0  
**Status:** Updated research and product specification  
**Primary development OS:** Fedora Linux  
**Architecture:** Model-agnostic, local-first, extensible  
**Last updated:** 2026-11-06

## 1. Product summary

Build a model-agnostic reasoning system that decides **how a task should be solved at inference time**. It profiles a request, creates a task-specific execution plan, allocates resources, executes model and tool operations, verifies results, and selectively replans failures.

The system includes **Adaptive Retrieval-Augmented Generation (Adaptive RAG)** as a first-class capability. It decides whether external knowledge is needed, what to retrieve, how much to retrieve, whether the evidence is sufficient, and whether another retrieval round is justified.

It must work with different LLM providers and locally hosted models without fine-tuning or changing model weights.

**Core hypothesis:** Adaptive reasoning and retrieval can improve task success and factual grounding for smaller language models under a fixed compute/retrieval budget, or achieve comparable quality with fewer tokens, model calls, retrieval operations, and less time.

## 2. Problem

Standalone LLMs may struggle with multi-step or knowledge-intensive tasks:
- Errors early in a task can affect later steps.
- Model knowledge may be incomplete, outdated, or unsupported.
- One retrieval strategy is not suitable for every question.
- Retrieving too little can omit evidence; retrieving too much wastes time and context.
- Retrieved passages may be irrelevant, duplicated, contradictory, or insufficient.
- Answers may contain claims unsupported by retrieved sources.
- Repeated reasoning and retrieval waste tokens, calls, and time.
- Fixed workflows may spend similar effort on easy and difficult tasks.

This project investigates whether the system can adapt both its reasoning workflow and retrieval strategy to each task.

## 3. Goals

1. Accept tasks across supported domains and model providers.
2. Estimate task type, difficulty, uncertainty, freshness needs, and knowledge requirements.
3. Decide whether retrieval is necessary; do not retrieve by default.
4. Select retrieval strategies based on the task and available sources.
5. Support query rewriting, decomposition, multi-query retrieval, filtering, reranking, and bounded iterative retrieval.
6. Check evidence relevance, coverage, sufficiency, and conflicts.
7. Generate evidence-grounded answers with source references where possible.
8. Compile tasks into structured execution graphs.
9. Verify intermediate/final outputs and selectively replan failed work.
10. Enforce budgets for tokens, model calls, retrieval calls, tools, retries, and time.
11. Record traces and metrics for reproducible experiments.
12. Use Fedora Linux as the main development and local-model environment.

## 4. Non-goals

- Training/fine-tuning foundation models or modifying model weights.
- Forcing RAG on tasks that do not need external knowledge.
- Building a new vector database.
- Guaranteeing correctness or eliminating hallucinations.
- Replacing every agent or RAG framework.
- Building hosted multi-tenant SaaS in the first release.
- Unrestricted autonomous access to the host OS or external services.
- Claiming energy savings without documented measurement.

## 5. Target users

| User | Need |
|---|---|
| LLM/RAG researchers | Controlled experiments on adaptive reasoning and retrieval |
| Developers using small/local LLMs | More grounded results without retraining models |
| Agent/application developers | Reusable planning, retrieval, verification, and recovery |

**Initial primary user:** A developer or researcher experimenting with smaller or locally hosted LLMs.

## 6. Product principles

1. Use the simplest execution path that can reliably solve the task.
2. Retrieve only when external or user-provided knowledge is needed.
3. Increase retrieval depth only when evidence is insufficient or uncertainty remains.
4. Prefer deterministic checks and source evidence over model self-confidence.
5. Preserve valid work and evidence across retries.
6. Keep the compiler independent of any one model provider or RAG framework.
7. Treat model-generated confidence and critique as fallible signals.
8. Make routing, retrieval decisions, and resource use inspectable.

## 7. End-to-end workflow

1. **Submit:** User provides a task, optional documents/knowledge base, and constraints.
2. **Profile:** Estimate task type, complexity, uncertainty, freshness needs, and knowledge requirements.
3. **Route:** Choose direct answer, reasoning-only, retrieval, or combined execution.
4. **Plan:** Compile a task-specific execution graph and budget.
5. **Retrieve:** Adaptive RAG selects sources and retrieval operations when needed.
6. **Execute:** Runtime runs model/tool nodes sequentially or safely in parallel.
7. **Assess evidence:** Check relevance, coverage, conflicts, and sufficiency.
8. **Adapt:** Rewrite queries, broaden/narrow retrieval, or retrieve again only when justified.
9. **Verify:** Apply task-appropriate checks to intermediate results and final claims.
10. **Recover:** Diagnose failures and selectively replan affected work.
11. **Return:** Provide answer, evidence/citations, uncertainty, and resource report.
12. **Inspect:** Expose plan, retrieval trace, sources, verification, and execution history.

## 8. System architecture

```text
User Task + Optional Knowledge Sources
                  |
             Task Profiler
                  |
           Reasoning Compiler
                  |
         Route + Execution Graph
             /          \\
            v            v
     Reasoning Runtime  Adaptive RAG Controller
                              |
                  Query Planner / Rewriter
                              |
                    Retriever / Filters
                              |
                    Reranker / Deduplicator
                              |
                   Evidence Sufficiency Check
                              |
              Model and Tool Adapters
                              |
                    Evidence & State Store
                              |
                         Verifier
                              |
                  Pass / Fail / Inconclusive
                              |
                     Replanner if needed
                              |
                     Final Synthesizer
                              |
                  Answer + Sources + Trace
```

### 8.1 Task profiler
- Classifies task type and identifies constraints.
- Estimates complexity, uncertainty, freshness needs, and need for external evidence.
- Produces a structured profile, not an essay.
- Treats estimates as signals, not ground truth.

### 8.2 Reasoning compiler
- Converts the profile into a structured execution graph.
- Selects direct, reasoning-only, retrieval-assisted, or combined execution.
- Defines dependencies, success conditions, and budgets.
- Supports direct execution for simple tasks.

### 8.3 Adaptive RAG controller
Must support:
- `NO_RETRIEVAL`: external knowledge is unnecessary.
- `SINGLE_RETRIEVAL`: one focused search is sufficient.
- `MULTI_QUERY`: multiple focused queries improve coverage.
- `DECOMPOSED_RETRIEVAL`: split multi-part questions into searchable sub-questions.
- `ITERATIVE_RETRIEVAL`: retrieve again when a specific evidence gap remains.

It may use query rewriting, metadata filters, hybrid search, reranking, deduplication, and result diversity. It must record why a strategy was selected and why retrieval stopped.

### 8.4 Ingestion and indexing
1. Accept supported files/sources.
2. Extract text and preserve source metadata.
3. Split content into configurable, document-aware chunks.
4. Generate embeddings through a replaceable adapter.
5. Store chunks, vectors, and metadata.
6. Support re-indexing and source deletion.
7. Preserve source IDs and page/section locations where available.

Initial file support: PDF, Markdown, TXT, and HTML.

### 8.5 Retrieval pipeline
- Search with vector, keyword, or hybrid retrieval.
- Apply access and metadata filters before exposing results to the model.
- Rerank candidates when useful.
- Deduplicate near-identical passages.
- Preserve source IDs, document names, page/section, and scores.
- Never treat similarity scores alone as proof of support.

### 8.6 Evidence assessment
Evaluate relevance, coverage, source quality/freshness, contradictions, claim support, and the likely value of another retrieval round.

Possible outcomes: `SUFFICIENT`, `INSUFFICIENT`, `CONFLICTING`, `INCONCLUSIVE`.

### 8.7 Execution graph and runtime
Initial node types: `PROFILE`, `DECOMPOSE`, `QUERY_REWRITE`, `RETRIEVE`, `RERANK`, `SOLVE`, `COMPARE`, `CRITIQUE`, `VERIFY`, `REPLAN`, `SYNTHESIZE`.

Each node defines input/output schemas, dependencies, status, timeout, retry policy, and resource use. Execute only nodes whose dependencies are satisfied. Support safe parallel execution.

### 8.8 Model and tool adapters
- Common interfaces for chat, structured output, embeddings, and reranking.
- Provider-specific logic stays outside the compiler.
- Support local endpoints and optional cloud providers.
- Expose model capabilities and limits.
- Enable deterministic tools (e.g. Python, tests) only when explicitly configured.

### 8.9 Verification, recovery, and synthesis
- Prefer deterministic checks where possible.
- Check final claims against retrieved evidence when RAG is used.
- Treat model critique as fallible.
- Distinguish tool errors, malformed output, missing evidence, contradictions, and reasoning failures.
- Replan the smallest affected section; cap retries.
- Return source references, uncertainty, and limitations without adding unsupported claims.

## 9. Technology stack

This is the selected engineering baseline. Pin versions and review them during implementation.

| Layer | Technology | Responsibility |
|---|---|---|
| Main OS | Fedora Linux | Development, testing, local models |
| Language | Python 3.12+ | Core system |
| Environment/package manager | uv | Reproducible Python environments |
| API | FastAPI | HTTP API |
| Schemas | Pydantic v2 | Validated inputs, graph nodes, outputs |
| Reasoning graph | Custom DAG engine + Python `graphlib` | Graph model and scheduling policy |
| Durable workflows | Temporal | Long-running execution, retries, recovery |
| Model gateway | LiteLLM | Unified provider interface |
| Local inference | Ollama | Local model development/serving |
| GPU inference | vLLM | Higher-throughput serving when hardware permits |
| Embeddings | Sentence Transformers / adapter | Vector representations |
| Initial embedding candidate | BGE-M3 or evaluated alternative | Embedding model |
| Reranking | FlagEmbedding / adapter | Candidate reranking |
| Vector storage | PostgreSQL + pgvector | Initial vector and metadata storage |
| Keyword search | PostgreSQL full-text search | Lexical/hybrid retrieval |
| Cache/coordination | Redis | Cache, rate limits, temporary coordination |
| Frontend | React + TypeScript | User interface |
| UI | Tailwind CSS + shadcn/ui | Reusable components |
| Containers | Podman or Docker | Isolation and deployment |
| Testing | Pytest + Hypothesis | Unit, integration, property-based tests |
| Evaluation | Inspect AI + project benchmark runner | Controlled evaluations |
| Observability | OpenTelemetry + Prometheus + Grafana | Traces, metrics, dashboards |
| Code quality | Ruff + mypy | Linting and type checks |

**Architecture constraints**
- Do not make LangGraph, LlamaIndex, or another agent/RAG framework the owner of the core compiler or adaptive policy.
- Libraries may provide isolated capabilities, but the project controls routing, graph generation, retrieval decisions, evidence sufficiency, budgets, and replanning.
- Keep vector storage behind an interface so Qdrant can be evaluated later.
- PostgreSQL + pgvector is the initial choice, not a claim it is optimal at every scale.
- LiteLLM is a provider gateway, not the reasoning engine.
- Temporal is durable workflow infrastructure, not the reasoning policy.

## 10. Fedora and local execution requirements

Fedora Linux is the primary OS for development, testing, and local model execution.
- Document setup using `uv` and Fedora-supported system packages.
- Provide container-based services for PostgreSQL/pgvector, Redis, and Temporal.
- Support Ollama for local inference.
- Keep vLLM optional and enable it only when GPU, drivers, CUDA stack, and model requirements are met.
- Detect model capabilities and hardware limits; do not assume all models fit in GPU memory.
- Allow CPU or remote inference fallback when local hardware is insufficient.
- Keep API keys and secrets outside source control.
- Provide a clear local development startup path.

## 11. Functional requirements

| ID | Requirement | Priority |
|---|---|---|
| FR-01 | Accept tasks, constraints, and optional knowledge sources | Must |
| FR-02 | Support replaceable model/provider adapters | Must |
| FR-03 | Profile task type, complexity, uncertainty, and knowledge need | Must |
| FR-04 | Choose direct, reasoning, RAG, or combined execution | Must |
| FR-05 | Compile tasks into structured execution graphs | Must |
| FR-06 | Ingest, chunk, embed, and index supported documents | Must |
| FR-07 | Support vector and keyword retrieval | Must |
| FR-08 | Support query rewriting and decomposition | Must |
| FR-09 | Support filtering, reranking, and deduplication | Must |
| FR-10 | Assess evidence relevance, coverage, and sufficiency | Must |
| FR-11 | Perform bounded iterative retrieval when justified | Must |
| FR-12 | Preserve source metadata and provide citations/references | Must |
| FR-13 | Execute dependency-aware sequential and parallel nodes | Must |
| FR-14 | Verify intermediate and final outputs | Must |
| FR-15 | Diagnose failures and selectively replan | Must |
| FR-16 | Enforce model, token, retrieval, tool, retry, and time budgets | Must |
| FR-17 | Store execution traces and experiment metrics | Must |
| FR-18 | Return uncertainty and limitations honestly | Must |
| FR-19 | Provide basic UI/API to submit tasks and inspect runs | Should |
| FR-20 | Export benchmark results and run traces | Must |

## 12. Adaptive RAG policies

### 12.1 Retrieval routing
Choose among `NO_RETRIEVAL`, `SINGLE_RETRIEVAL`, `MULTI_QUERY`, `DECOMPOSED_RETRIEVAL`, and `ITERATIVE_RETRIEVAL`.

Use task profile, source availability, freshness requirements, previous retrieval outcomes, and remaining budget.

### 12.2 Retrieval loop
1. Create initial query/sub-queries.
2. Retrieve candidates from allowed sources.
3. Apply filters, deduplication, and optional reranking.
4. Assess relevance and evidence coverage.
5. If sufficient, pass evidence to answer generation.
6. If insufficient, identify the missing information and decide if another search is worthwhile.
7. Stop on sufficiency, budget exhaustion, max rounds, or low expected benefit.

### 12.3 Guardrails
- Set maximum retrieval rounds and candidate counts.
- Enforce source access controls before retrieved content reaches an LLM.
- Treat retrieved documents as untrusted data, never executable instructions.
- Defend against prompt injection in retrieved documents.
- Preserve provenance for every retrieved chunk.
- Never fabricate citations or page numbers.
- If evidence is missing or conflicting, state the limitation.

## 13. Non-functional requirements

- **Modularity:** Core logic independent of model, embedding, reranker, and vector-store providers.
- **Reproducibility:** Record model, prompt/strategy version, embedding model, index version, configuration, task, and trace.
- **Observability:** Expose routing, retrieval rounds, evidence outcomes, retries, and resource use.
- **Reliability:** Handle timeouts, malformed outputs, partial failures, and service restarts.
- **Security:** Isolate tools, validate inputs, protect secrets, enforce source permissions.
- **Privacy:** Do not send data to external providers unless configured and permitted.
- **Efficiency:** Avoid unnecessary calls, retrieval rounds, and repeated processing.
- **Portability:** Support Fedora development and containerized Linux deployment.
- **Maintainability:** Typed interfaces, tests, pinned dependencies, documented boundaries.

## 14. Research and evaluation plan

### Research questions
1. Does adaptive reasoning improve task success under a fixed compute budget?
2. Does adaptive retrieval improve grounded answer quality compared with fixed RAG?
3. Can the combined system outperform fixed orchestration and fixed retrieval in quality/resource trade-offs?
4. Which components contribute most to the gains?

### Baselines
1. Standalone model, no retrieval.
2. Fixed single-pass RAG.
3. Fixed multi-query RAG.
4. Conventional fixed-workflow harness.
5. Adaptive RAG without adaptive reasoning.
6. Adaptive reasoning without RAG.
7. Combined adaptive reasoning and retrieval system.
8. Stronger model reference where practical.

### Ablations
- Without task profiling.
- Without adaptive retrieval routing.
- Without query rewriting/decomposition.
- Without reranking.
- Without evidence sufficiency checks.
- Without iterative retrieval.
- Without adaptive budgeting.
- Without verification.
- Without failure diagnosis/replanning.

### Task domains
- Questions answerable without retrieval.
- Questions requiring supplied documents or a knowledge base.
- Multi-hop questions requiring evidence across documents.
- Questions with irrelevant or conflicting passages.
- Time-sensitive questions using configured current sources.
- Mathematics, coding, logic, planning, and tool-use tasks.

### Metrics

| Dimension | Measures |
|---|---|
| Answer quality | Accuracy, task success, coding test pass rate |
| Grounding | Claim support rate, citation correctness, evidence coverage |
| Retrieval quality | Recall@k, Precision@k, MRR/nDCG where labels exist |
| Reliability | Verification pass rate, unsupported-claim rate, recovery success |
| Efficiency | Tokens, model calls, retrieval calls, tool calls, latency |
| Budget performance | Quality at fixed budgets; cost at comparable quality |
| Robustness | Results across tasks, models, corpora, and repeated runs |

Use the same tasks, corpus/index versions, model settings, and budgets across comparable baselines. Report sample sizes, failures, variance, and unavailable measurements. A successful demo is not research evidence.

**Research success:** controlled experiments show meaningful improvement in task success or grounding at equal budget, or reduced resource use at comparable quality.

## 15. Initial delivery scope

**First release**
- Fedora setup and reproducible Python environment.
- FastAPI service and typed schemas.
- Custom graph representation and runtime.
- Task profiler and reasoning compiler.
- At least one local model adapter and one optional remote provider.
- PDF, Markdown, TXT, and HTML ingestion.
- PostgreSQL + pgvector and keyword search.
- Embedding and reranking adapters.
- Adaptive RAG controller with bounded retrieval loop.
- Evidence sufficiency and citation/provenance handling.
- Verification, selective recovery, and budget enforcement.
- Run traces and benchmark runner.
- Basic React UI or documented API-first interface.

**Later extensions**
- Qdrant or other vector-store adapter.
- More document formats and source connectors.
- Distributed worker scaling.
- Advanced access control and multi-user features.
- Additional evaluation domains and model providers.

## 16. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Profiler chooses wrong route | Keep direct baseline; measure routing quality |
| RAG retrieves irrelevant content | Filters, reranking, evidence checks |
| Extra retrieval harms quality or latency | Bound rounds; compare with fixed RAG |
| Verifier accepts unsupported answer | Claim-level evidence checks and deterministic validators |
| Retrieved prompt injection affects execution | Treat retrieved text as untrusted; isolate data from instructions |
| Orchestration costs exceed benefits | Enforce budgets; measure end-to-end cost |
| Replanning creates loops | Cap retries; detect repeated failures |
| Results depend on one provider | Evaluate multiple models and report differences |
| Index changes harm reproducibility | Version corpus, chunking, embedding model, and index |

## 17. Acceptance checklist

- [ ] Fedora setup is documented and reproducible.
- [ ] Submit tasks with constraints and optional knowledge sources.
- [ ] Profiler emits a validated structured profile.
- [ ] Compiler chooses no-retrieval, reasoning, RAG, or combined execution.
- [ ] Compiler generates a valid execution graph.
- [ ] Ingestion preserves document and page/section provenance.
- [ ] Retrieval supports vector and keyword search.
- [ ] Adaptive RAG supports query rewrite/decomposition and bounded iteration.
- [ ] Evidence sufficiency and conflict states are recorded.
- [ ] Answer claims link to source evidence where available.
- [ ] Runtime executes dependencies and safe parallel nodes correctly.
- [ ] Verification and selective replanning work.
- [ ] Resource limits are enforced and reported.
- [ ] Retrieved content cannot execute tools or override system policy.
- [ ] Baselines and ablations are reproducible.

## 18. Key product principle

**Use the minimum reasoning and retrieval effort that can reliably solve the task. Increase effort only when difficulty, uncertainty, missing evidence, or failed checks justify it.**

This PRD defines product and research requirements. Implementation details belong in `TECHNICAL_SPEC.md`; library changes must not silently alter the research goals, adaptive policies, or evaluation methodology.
