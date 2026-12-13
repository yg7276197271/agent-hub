"""Guarded runner for one-shot workflow agents (essay, review, post).

Like `run_turn` in guard.py, but for a graph that takes a form's inputs and ends, not a chat.
Every run counts as one message against the same per-visit and daily limits.
"""
from __future__ import annotations

import logging
from typing import Iterator

from langgraph.errors import GraphRecursionError

from core.config import Settings, get_settings
from core.guard import Guard, RunLimit, get_guard

logger = logging.getLogger("hub.workflow")

Update = tuple[str, dict]  # (node name, what that node returned); "error" for a failure


def merge_update(result: dict, update: dict) -> dict:
    """Fold one node's output into the running result. Lists add up, like the graphs' reducers."""
    for key, value in update.items():
        if isinstance(value, list) and isinstance(result.get(key), list):
            result[key] = result[key] + value
        else:
            result[key] = value
    return result


def _guarded(updates: Iterator[dict]) -> Iterator[Update]:
    try:
        for step in updates:
            for node, update in step.items():
                if update:
                    yield node, update
    except GraphRecursionError:
        yield "error", {"message": "That took more steps than this demo allows. Try something shorter."}
    except Exception as exc:  # never show a trace; log the type only (no visitor text)
        logger.warning("workflow failed: %s", type(exc).__name__)
        yield "error", {"message": "Something went wrong. Please try again in a moment."}


def run_workflow(
    graph,
    *,
    agent: str,
    session_id: str,
    guard_text: str,
    inputs: dict,
    settings: Settings | None = None,
    guard: Guard | None = None,
    run_limit: RunLimit | None = None,
) -> Iterator[Update]:
    """Check the limits on `guard_text` (the visitor's own words), then stream node updates.

    Raises GuardError immediately, before any model call.
    """
    s = settings or get_settings()
    (guard or get_guard()).check_message(session_id, guard_text, run_limit)
    config = {
        "recursion_limit": s.recursion_limit,
        "run_name": f"hub_{agent}_run",
        "tags": [agent],
        "metadata": {"session_id": session_id, "agent": agent},
    }
    return _guarded(graph.stream(inputs, config=config, stream_mode="updates"))
