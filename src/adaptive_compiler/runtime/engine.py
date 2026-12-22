"""Async topological DAG execution engine.

Runs the compiled ExecutionGraph by scheduling ready nodes concurrently using
asyncio.TaskGroup and a semaphore-based concurrency gate. Respects per-node
and global timeouts; propagates failures to downstream dependents as SKIPPED.
"""

from __future__ import annotations

import asyncio
import graphlib
import time

from adaptive_compiler.domain.enums import NodeStatus
from adaptive_compiler.domain.models import ExecutionNode, ExecutionTrace, NodeRecord
from adaptive_compiler.runtime.context import ExecutionContext
from adaptive_compiler.runtime.executors import ExecutorServices, NodeResult, dispatch
from adaptive_compiler.runtime.graph import DAG


class ExecutionError(RuntimeError):
    """Raised when the engine encounters an unrecoverable execution failure."""


class AsyncExecutionEngine:
    """Topological async runner for a compiled ExecutionGraph.

    Scheduling loop:
    1. Seed graphlib.TopologicalSorter with the full DAG.
    2. Poll get_ready() for all currently unblocked nodes.
    3. Launch each ready node as an asyncio task (gated by semaphore).
    4. As each task finishes, call done() on the sorter to unblock dependents.
    5. Repeat until no nodes remain.
    6. Return the ExecutionTrace from context.to_trace().
    """

    def __init__(
        self,
        dag: DAG,
        context: ExecutionContext,
        services: ExecutorServices,
        max_workers: int = 4,
        global_timeout_seconds: float = 300.0,
    ) -> None:
        self._dag = dag
        self._context = context
        self._services = services
        self._semaphore = asyncio.Semaphore(max_workers)
        self._global_timeout = global_timeout_seconds

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_downstream(self, failed_node_id: str) -> set[str]:
        """Return all transitive descendants of a failed node."""
        visited: set[str] = set()
        queue = [failed_node_id]
        while queue:
            current = queue.pop()
            for nid, node in self._dag.nodes.items():
                if current in node.dependencies and nid not in visited:
                    visited.add(nid)
                    queue.append(nid)
        return visited

    async def _run_node(
        self,
        node: ExecutionNode,
        sorter: graphlib.TopologicalSorter[str],
        failed_set: set[str],
        skip_set: set[str],
    ) -> None:
        """Execute a single node under the concurrency semaphore.

        Updates node status in the DAG, records output in context,
        and marks the node done in the topological sorter.
        """
        node_id = node.node_id

        # Mark RUNNING
        self._dag.update_node_status(node_id, NodeStatus.RUNNING)
        start = time.monotonic()

        try:
            async with self._semaphore:
                result: NodeResult = await asyncio.wait_for(
                    dispatch(node, self._context, self._services),
                    timeout=node.budget.timeout_seconds,
                )

            # Record output & tokens
            self._context.add_output(node_id, result.output)
            effective_total = (
                result.total_tokens
                if result.total_tokens is not None
                else (result.prompt_tokens + result.completion_tokens)
            )
            if result.prompt_tokens or result.completion_tokens or effective_total:
                self._context.add_tokens(
                    result.prompt_tokens,
                    result.completion_tokens,
                    total=effective_total,
                )

            duration = time.monotonic() - start
            self._dag.update_node_status(node_id, NodeStatus.COMPLETED)
            self._context.record_node(
                NodeRecord(
                    node_id=node_id,
                    node_type=node.node_type,
                    status=NodeStatus.COMPLETED,
                    duration_seconds=duration,
                    token_usage={
                        "prompt": result.prompt_tokens,
                        "completion": result.completion_tokens,
                        "total": max(
                            effective_total,
                            result.prompt_tokens + result.completion_tokens,
                        ),
                    },
                    details=result.trace_details,
                )
            )

        except TimeoutError:
            duration = time.monotonic() - start
            failed_set.add(node_id)
            skip_set.update(self._get_downstream(node_id))
            self._dag.update_node_status(node_id, NodeStatus.FAILED)
            self._context.record_node(
                NodeRecord(
                    node_id=node_id,
                    node_type=node.node_type,
                    status=NodeStatus.FAILED,
                    duration_seconds=duration,
                    error=f"Timeout after {node.budget.timeout_seconds}s",
                )
            )

        except Exception as exc:  # noqa: BLE001
            duration = time.monotonic() - start
            failed_set.add(node_id)
            skip_set.update(self._get_downstream(node_id))
            self._dag.update_node_status(node_id, NodeStatus.FAILED)
            self._context.record_node(
                NodeRecord(
                    node_id=node_id,
                    node_type=node.node_type,
                    status=NodeStatus.FAILED,
                    duration_seconds=duration,
                    error=str(exc),
                )
            )

        finally:
            sorter.done(node_id)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self) -> ExecutionTrace:
        """Execute the full DAG and return the final ExecutionTrace.

        Raises ExecutionError on global timeout.
        """
        start = time.monotonic()
        nodes = self._dag.nodes  # dict[str, ExecutionNode]

        # Build the graphlib sorter from DAG dependency map.
        sorter: graphlib.TopologicalSorter[str] = graphlib.TopologicalSorter(
            {nid: node.dependencies for nid, node in nodes.items()}
        )
        sorter.prepare()

        failed_set: set[str] = set()
        skip_set: set[str] = set()

        async def _run_all() -> None:
            async with asyncio.TaskGroup() as tg:
                while sorter.is_active():
                    for node_id in sorter.get_ready():
                        node = nodes[node_id]

                        if node_id in skip_set or node_id in failed_set:
                            # Mark as SKIPPED and immediately release to sorter.
                            self._dag.update_node_status(
                                node_id, NodeStatus.SKIPPED
                            )
                            self._context.record_node(
                                NodeRecord(
                                    node_id=node_id,
                                    node_type=node.node_type,
                                    status=NodeStatus.SKIPPED,
                                )
                            )
                            sorter.done(node_id)
                            continue

                        tg.create_task(
                            self._run_node(node, sorter, failed_set, skip_set)
                        )

                    # Yield control to let running tasks progress.
                    await asyncio.sleep(0)

        try:
            await asyncio.wait_for(_run_all(), timeout=self._global_timeout)
        except TimeoutError as exc:
            raise ExecutionError(
                f"Global execution timeout after {self._global_timeout}s."
            ) from exc
        except BaseException as exc:
            # TaskGroup wraps node failures in an ExceptionGroup.
            if isinstance(exc, ExceptionGroup):
                raise ExecutionError(str(exc.exceptions[0])) from exc.exceptions[0]
            raise

        total_duration = time.monotonic() - start
        success = len(failed_set) == 0

        return self._context.to_trace(
            graph_snapshot=self._dag.to_model(),
            success=success,
            total_duration_seconds=total_duration,
        )
