# ORION: Orchestrated Reasoning and Intelligent Operations Network

Adaptive Reasoning Compiler with Policy-Driven Adaptive RAG for Language Models.

Research Title: *Compiling Problems into Reasoning Programs: Adaptive Test-Time Computation and Retrieval for Language Models*

---

## What is ORION

ORION is a model-agnostic execution compiler and runtime that transforms user queries into dynamic Directed Acyclic Graphs (DAGs) of discrete reasoning and retrieval steps. Rather than routing all queries through a monolithic pipeline or static chain-of-thought prompt, ORION dynamically compiles an optimal execution topology tailored to the complexity, domain, freshness needs, and uncertainty profile of the task.

The system requires zero fine-tuning or weight modification. It orchestrates test-time compute and retrieval using a custom, dependency-free execution engine, providing provenance-grounded answers with verifiable citations and explicit epistemic uncertainty disclosures.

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
- **Zero Heavy Framework Lock-In**: Implements a standalone topological scheduler without dependency on external orchestration frameworks.

---

## How It Works

ORION processes a task through an end-to-end discrete compilation lifecycle:

1. **Task Profiling**  
   The task profiler analyzes the query using lightweight heuristics and classification signals to estimate task type, complexity, uncertainty, and retrieval necessity, producing a structured profile.

2. **Strategy Routing and DAG Compilation**  
   Based on the profile, the compiler selects an optimal strategy (Direct QA, Reasoning Chain, Adaptive RAG, or Hybrid Decomposed) and generates a validated DAG of typed execution nodes (such as Decompose, Query Rewrite, Retrieve, Rerank, Solve, Compare, Critique, Verify, Replan, and Synthesize).

3. **Asynchronous Topological Execution**  
   The custom DAG engine resolves node dependencies and executes non-conflicting nodes concurrently under strict token, timeout, and call budgets.

4. **Adaptive Retrieval**  
   When external knowledge is required, the retrieval subsystem executes hybrid search (dense embeddings combined with lexical BM25), neural cross-encoder reranking, and evidence sufficiency assessments. If evidence is insufficient, it dynamically triggers targeted iterative retrieval queries.

5. **Multi-Tier Verification and Selective Replanning**  
   Generated outputs pass through tiered verification checks:
   - Tier 1: Deterministic validation (schema, syntax, and assertions).
   - Tier 2: Evidence grounding and claim entailment.
   - Tier 3: Semantic critique for high-uncertainty tasks.  
   If a check fails, the diagnostics engine classifies the failure and the replanner surgically repairs the affected subgraph without invalidating upstream work.

6. **Grounded Synthesis and Provenance Tracking**  
   Retrieved context is filtered for prompt injections before synthesis. The synthesizer attributes factual claims to real source chunks, validates citation tags against retrieved document identifiers, and attaches structured epistemic uncertainty disclosures.

---

## System Architecture

ORION is organized into modular layers:

- **Domain Layer (`adaptive_compiler.domain`)**: Pure Pydantic v2 schemas and enums defining task profiles, execution nodes, DAG definitions, budgets, and evidence models.
- **Model and Storage Adapters (`adaptive_compiler.adapters`)**: Unified gateways for model inference (LiteLLM/Ollama/vLLM), embedding generation, cross-encoder reranking, and persistent vector/lexical storage (PostgreSQL + pgvector).
- **Task Profiler (`adaptive_compiler.profiler`)**: Heuristic and classifier-driven analyzers that estimate task parameters and compute requirements.
- **Reasoning Compiler (`adaptive_compiler.compiler`)**: Dynamic topology builder that translates task profiles into validated DAGs.
- **Adaptive RAG Controller (`adaptive_compiler.rag`)**: Ingestion, hybrid retrieval, query reformulation, cross-encoder reranking, and evidence sufficiency evaluation.
- **Async Runtime Engine (`adaptive_compiler.runtime`)**: Topological scheduler, execution context, and node dispatchers supporting parallel batch execution and budget enforcement.
- **Verification and Recovery (`adaptive_compiler.verifier`, `adaptive_compiler.recovery`)**: Multi-tier verification pipeline, failure diagnostics, and surgical DAG replanner.
- **Final Synthesizer (`adaptive_compiler.synthesizer`)**: Anti-injection filtering, provenance tracking, citation integrity checking, and epistemic uncertainty signaling.
- **Evaluation Suite (`adaptive_compiler.evaluation`)**: Benchmark harness supporting curated task datasets, 8 comparative research baselines, ablation feature toggles, and report generation.

---

## Installation

<!-- To be updated upon project completion -->

---

## Running the Project

<!-- To be updated upon project completion -->
