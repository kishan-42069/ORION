"""Concrete DAG topology builders for the four execution strategies.

Each strategy function accepts a TaskProfile and returns a fully-wired DAG with
correct node types, dependencies, and per-node budgets.
"""

from __future__ import annotations

from adaptive_compiler.domain.enums import NodeType
from adaptive_compiler.domain.models import Budget, TaskProfile
from adaptive_compiler.runtime.graph import DAG, make_node


def _node_budget(profile: TaskProfile, *, token_fraction: float = 1.0) -> Budget:
    """Derive a node-level budget from the task-level allocation."""
    base = profile.budget_allocation
    return Budget(
        max_tokens=max(256, int(base.max_tokens * token_fraction)),
        max_llm_calls=max(1, base.max_llm_calls),
        max_retrieval_rounds=base.max_retrieval_rounds,
        timeout_seconds=base.timeout_seconds,
    )


def build_direct_path(profile: TaskProfile) -> DAG:
    """Strategy 1 — Direct Path.

    Single SOLVE node. Used for low-complexity, zero-retrieval tasks where the
    model or deterministic evaluator can answer directly with minimal latency.

    Graph: SOLVE
    """
    dag = DAG()

    solve_node = make_node(
        NodeType.SOLVE,
        {
            "max_tokens": profile.budget_allocation.max_tokens,
            "max_llm_calls": profile.budget_allocation.max_llm_calls,
            "max_retrieval_rounds": 0,
            "timeout_seconds": profile.budget_allocation.timeout_seconds,
        },
        input_payload={"direct": True},
    )
    dag.add_node(solve_node)

    return dag


def build_reasoning_fast_path(profile: TaskProfile) -> DAG:
    """Fast Reasoning Path — 2-node graph [SOLVE -> VERIFY].

    Used for self-contained math/logic word problems with no retrieval.
    Uses deterministic AST/math verification instead of LLM critique.
    """
    dag = DAG()
    budget = profile.budget_allocation

    solve_node = make_node(
        NodeType.SOLVE,
        {
            "max_tokens": min(budget.max_tokens, 512),
            "max_llm_calls": 1,
            "max_retrieval_rounds": 0,
            "timeout_seconds": budget.timeout_seconds,
        },
        input_payload={"fast_reasoning": True},
    )
    verify_node = make_node(
        NodeType.VERIFY,
        {
            "max_tokens": 256,
            "max_llm_calls": 1,
            "max_retrieval_rounds": 0,
            "timeout_seconds": max(15.0, budget.timeout_seconds * 0.5),
        },
        input_payload={"deterministic_only": True, "max_retries": 1},
    )

    dag.add_node(solve_node)
    dag.add_node(verify_node)
    dag.add_edge(solve_node.node_id, verify_node.node_id)

    return dag


def build_reasoning_chain_path(profile: TaskProfile) -> DAG:
    """Strategy 2 — Reasoning-Only Path.

    Multi-step chain for complex logic, algorithms, or math without retrieval.

    Graph: PROFILE -> DECOMPOSE -> SOLVE (subtasks) -> COMPARE -> VERIFY -> SYNTHESIZE
    All subtask SOLVE nodes run in parallel (they share DECOMPOSE as their sole dep).
    """
    dag = DAG()

    budget = profile.budget_allocation
    # Reserve tokens across the chain: decompose gets 15%, each solve gets 25%, rest to synthesize
    decompose_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.15)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=max(15.0, min(budget.timeout_seconds, budget.timeout_seconds * 0.5)))
    solve_budget = Budget(max_tokens=max(512, int(budget.max_tokens * 0.25)), max_llm_calls=max(1, budget.max_llm_calls - 2), max_retrieval_rounds=0, timeout_seconds=budget.timeout_seconds)
    compare_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.10)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=max(15.0, budget.timeout_seconds * 0.5))
    verify_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.10)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=max(15.0, budget.timeout_seconds * 0.5))
    synth_budget = Budget(max_tokens=max(512, int(budget.max_tokens * 0.20)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=max(20.0, min(budget.timeout_seconds, budget.timeout_seconds * 0.6)))

    profile_node = make_node(NodeType.PROFILE, {"max_tokens": 256, "max_llm_calls": 1, "max_retrieval_rounds": 0, "timeout_seconds": 30.0})
    decompose_node = make_node(NodeType.DECOMPOSE, {"max_tokens": decompose_budget.max_tokens, "max_llm_calls": decompose_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": decompose_budget.timeout_seconds})
    solve_a = make_node(NodeType.SOLVE, {"max_tokens": solve_budget.max_tokens, "max_llm_calls": solve_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": solve_budget.timeout_seconds})
    solve_b = make_node(NodeType.SOLVE, {"max_tokens": solve_budget.max_tokens, "max_llm_calls": solve_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": solve_budget.timeout_seconds})
    compare_node = make_node(NodeType.COMPARE, {"max_tokens": compare_budget.max_tokens, "max_llm_calls": compare_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": compare_budget.timeout_seconds})
    verify_node = make_node(NodeType.VERIFY, {"max_tokens": verify_budget.max_tokens, "max_llm_calls": verify_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": verify_budget.timeout_seconds})
    synthesize_node = make_node(NodeType.SYNTHESIZE, {"max_tokens": synth_budget.max_tokens, "max_llm_calls": synth_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": synth_budget.timeout_seconds})

    for node in [profile_node, decompose_node, solve_a, solve_b, compare_node, verify_node, synthesize_node]:
        dag.add_node(node)

    # PROFILE -> DECOMPOSE
    dag.add_edge(profile_node.node_id, decompose_node.node_id)
    # DECOMPOSE -> SOLVE_A, SOLVE_B (parallel subtasks)
    dag.add_edge(decompose_node.node_id, solve_a.node_id)
    dag.add_edge(decompose_node.node_id, solve_b.node_id)
    # SOLVE_A, SOLVE_B -> COMPARE
    dag.add_edge(solve_a.node_id, compare_node.node_id)
    dag.add_edge(solve_b.node_id, compare_node.node_id)
    # COMPARE -> VERIFY -> SYNTHESIZE
    dag.add_edge(compare_node.node_id, verify_node.node_id)
    dag.add_edge(verify_node.node_id, synthesize_node.node_id)

    return dag


def build_rag_fast_path(profile: TaskProfile) -> DAG:
    """Streamlined 4-node Adaptive RAG Path.

    Eliminates redundant reflection/decomposition overhead on 8B local models:
      1. QUERY_REWRITE (contextualizer — isolates current query)
      2. RETRIEVE      (hybrid BM25 + section-boosted retrieval)
      3. VERIFY        (deterministic relevance gate)
      4. SYNTHESIZE    (strict <context>-only synthesizer or zero-hallucination refusal)
    """
    dag = DAG()
    budget = profile.budget_allocation
    retrieval_rounds = max(1, budget.max_retrieval_rounds)

    qr_node = make_node(
        NodeType.QUERY_REWRITE,
        {
            "max_tokens": 128,
            "max_llm_calls": 1,
            "max_retrieval_rounds": 0,
            "timeout_seconds": max(15.0, budget.timeout_seconds * 0.3),
        },
        input_payload={"contextualize_only": True},
    )
    retrieve_node = make_node(
        NodeType.RETRIEVE,
        {
            "max_tokens": 256,
            "max_llm_calls": 1,
            "max_retrieval_rounds": retrieval_rounds,
            "timeout_seconds": max(20.0, budget.timeout_seconds * 0.4),
        },
        input_payload={"retrieval_route": "multi_query"},
    )
    verify_node = make_node(
        NodeType.VERIFY,
        {
            "max_tokens": 128,
            "max_llm_calls": 1,
            "max_retrieval_rounds": 0,
            "timeout_seconds": max(10.0, budget.timeout_seconds * 0.2),
        },
        input_payload={"relevance_gate": True},
    )
    synthesize_node = make_node(
        NodeType.SYNTHESIZE,
        {
            "max_tokens": max(512, budget.max_tokens),
            "max_llm_calls": 1,
            "max_retrieval_rounds": 0,
            "timeout_seconds": max(30.0, budget.timeout_seconds * 0.6),
        },
        input_payload={"strict_grounding": True},
    )

    for node in [qr_node, retrieve_node, verify_node, synthesize_node]:
        dag.add_node(node)

    dag.add_edge(qr_node.node_id, retrieve_node.node_id)
    dag.add_edge(retrieve_node.node_id, verify_node.node_id)
    dag.add_edge(verify_node.node_id, synthesize_node.node_id)

    return dag


def build_adaptive_rag_path(profile: TaskProfile) -> DAG:
    """Strategy 3 — Adaptive RAG Path.

    For knowledge-dependent queries. Retrieves, reranks, checks sufficiency,
    synthesizes, and grounds the answer.

    Graph: PROFILE -> QUERY_REWRITE -> RETRIEVE -> RERANK
                                                      |
                                                   VERIFY (sufficiency)
                                                      |
                                                SYNTHESIZE -> CRITIQUE
    """
    dag = DAG()

    budget = profile.budget_allocation
    retrieval_rounds = max(1, budget.max_retrieval_rounds)

    qr_budget = Budget(max_tokens=256, max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=10.0)
    retrieve_budget = Budget(max_tokens=256, max_llm_calls=1, max_retrieval_rounds=retrieval_rounds, timeout_seconds=max(30.0, budget.timeout_seconds * 0.5))
    rerank_budget = Budget(max_tokens=128, max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=10.0)
    verify_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.10)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=max(15.0, budget.timeout_seconds * 0.5))
    synth_budget = Budget(max_tokens=max(512, int(budget.max_tokens * 0.50)), max_llm_calls=max(1, budget.max_llm_calls - 3), max_retrieval_rounds=0, timeout_seconds=max(30.0, budget.timeout_seconds * 0.5))
    critique_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.10)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=max(15.0, budget.timeout_seconds * 0.5))

    profile_node = make_node(NodeType.PROFILE, {"max_tokens": 256, "max_llm_calls": 1, "max_retrieval_rounds": 0, "timeout_seconds": 30.0})
    qr_node = make_node(NodeType.QUERY_REWRITE, {"max_tokens": qr_budget.max_tokens, "max_llm_calls": qr_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": qr_budget.timeout_seconds})
    retrieve_node = make_node(NodeType.RETRIEVE, {"max_tokens": retrieve_budget.max_tokens, "max_llm_calls": retrieve_budget.max_llm_calls, "max_retrieval_rounds": retrieve_budget.max_retrieval_rounds, "timeout_seconds": retrieve_budget.timeout_seconds})
    rerank_node = make_node(NodeType.RERANK, {"max_tokens": rerank_budget.max_tokens, "max_llm_calls": rerank_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": rerank_budget.timeout_seconds})
    verify_node = make_node(NodeType.VERIFY, {"max_tokens": verify_budget.max_tokens, "max_llm_calls": verify_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": verify_budget.timeout_seconds})
    synthesize_node = make_node(NodeType.SYNTHESIZE, {"max_tokens": synth_budget.max_tokens, "max_llm_calls": synth_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": synth_budget.timeout_seconds})
    critique_node = make_node(NodeType.CRITIQUE, {"max_tokens": critique_budget.max_tokens, "max_llm_calls": critique_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": critique_budget.timeout_seconds})

    for node in [profile_node, qr_node, retrieve_node, rerank_node, verify_node, synthesize_node, critique_node]:
        dag.add_node(node)

    dag.add_edge(profile_node.node_id, qr_node.node_id)
    dag.add_edge(qr_node.node_id, retrieve_node.node_id)
    dag.add_edge(retrieve_node.node_id, rerank_node.node_id)
    dag.add_edge(rerank_node.node_id, verify_node.node_id)
    dag.add_edge(verify_node.node_id, synthesize_node.node_id)
    dag.add_edge(synthesize_node.node_id, critique_node.node_id)

    return dag


def build_hybrid_decomposed_path(profile: TaskProfile) -> DAG:
    """Strategy 4 — Hybrid Decomposed Path.

    Multi-hop queries requiring parallel sub-graphs: one branch retrieves
    external evidence while the other executes reasoning-only subtasks.
    Both branches converge at SYNTHESIZE.

    Graph:
        PROFILE -> DECOMPOSE
                        |
            ┌───────────┴──────────────┐
            |                          |
         QUERY_REWRITE             SOLVE (reasoning branch)
            |
         RETRIEVE -> RERANK -> VERIFY
            |                          |
            └───────────┬──────────────┘
                   SYNTHESIZE -> CRITIQUE
    """
    dag = DAG()

    budget = profile.budget_allocation
    retrieval_rounds = max(1, budget.max_retrieval_rounds)

    decompose_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.10)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=10.0)
    qr_budget = Budget(max_tokens=256, max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=10.0)
    retrieve_budget = Budget(max_tokens=256, max_llm_calls=1, max_retrieval_rounds=retrieval_rounds, timeout_seconds=min(budget.timeout_seconds * 0.3, 30.0))
    rerank_budget = Budget(max_tokens=128, max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=10.0)
    verify_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.08)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=12.0)
    solve_budget = Budget(max_tokens=max(512, int(budget.max_tokens * 0.25)), max_llm_calls=max(1, budget.max_llm_calls - 4), max_retrieval_rounds=0, timeout_seconds=min(budget.timeout_seconds * 0.4, 40.0))
    synth_budget = Budget(max_tokens=max(512, int(budget.max_tokens * 0.30)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=min(budget.timeout_seconds * 0.3, 30.0))
    critique_budget = Budget(max_tokens=max(256, int(budget.max_tokens * 0.08)), max_llm_calls=1, max_retrieval_rounds=0, timeout_seconds=12.0)

    profile_node = make_node(NodeType.PROFILE, {"max_tokens": 256, "max_llm_calls": 1, "max_retrieval_rounds": 0, "timeout_seconds": 30.0})
    decompose_node = make_node(NodeType.DECOMPOSE, {"max_tokens": decompose_budget.max_tokens, "max_llm_calls": decompose_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": decompose_budget.timeout_seconds})
    # RAG branch
    qr_node = make_node(NodeType.QUERY_REWRITE, {"max_tokens": qr_budget.max_tokens, "max_llm_calls": qr_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": qr_budget.timeout_seconds})
    retrieve_node = make_node(NodeType.RETRIEVE, {"max_tokens": retrieve_budget.max_tokens, "max_llm_calls": retrieve_budget.max_llm_calls, "max_retrieval_rounds": retrieve_budget.max_retrieval_rounds, "timeout_seconds": retrieve_budget.timeout_seconds})
    rerank_node = make_node(NodeType.RERANK, {"max_tokens": rerank_budget.max_tokens, "max_llm_calls": rerank_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": rerank_budget.timeout_seconds})
    verify_node = make_node(NodeType.VERIFY, {"max_tokens": verify_budget.max_tokens, "max_llm_calls": verify_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": verify_budget.timeout_seconds})
    # Reasoning branch
    solve_node = make_node(NodeType.SOLVE, {"max_tokens": solve_budget.max_tokens, "max_llm_calls": solve_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": solve_budget.timeout_seconds})
    # Convergence
    synthesize_node = make_node(NodeType.SYNTHESIZE, {"max_tokens": synth_budget.max_tokens, "max_llm_calls": synth_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": synth_budget.timeout_seconds})
    critique_node = make_node(NodeType.CRITIQUE, {"max_tokens": critique_budget.max_tokens, "max_llm_calls": critique_budget.max_llm_calls, "max_retrieval_rounds": 0, "timeout_seconds": critique_budget.timeout_seconds})

    for node in [profile_node, decompose_node, qr_node, retrieve_node, rerank_node, verify_node, solve_node, synthesize_node, critique_node]:
        dag.add_node(node)

    # Spine
    dag.add_edge(profile_node.node_id, decompose_node.node_id)
    # RAG branch from DECOMPOSE
    dag.add_edge(decompose_node.node_id, qr_node.node_id)
    dag.add_edge(qr_node.node_id, retrieve_node.node_id)
    dag.add_edge(retrieve_node.node_id, rerank_node.node_id)
    dag.add_edge(rerank_node.node_id, verify_node.node_id)
    # Reasoning branch from DECOMPOSE (parallel to RAG branch)
    dag.add_edge(decompose_node.node_id, solve_node.node_id)
    # Convergence: both branches -> SYNTHESIZE
    dag.add_edge(verify_node.node_id, synthesize_node.node_id)
    dag.add_edge(solve_node.node_id, synthesize_node.node_id)
    dag.add_edge(synthesize_node.node_id, critique_node.node_id)

    return dag
