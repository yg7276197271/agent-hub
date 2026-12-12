"""Human-in-the-loop helpers: find out whether a chat is paused waiting for the visitor's decision."""
from __future__ import annotations

import logging

logger = logging.getLogger("hub.approval")


def pending_approval(graph, thread_id: str) -> dict | None:
    """The approval request a paused chat is waiting on, or None.

    Read from the saved checkpoint, so it also works after a page reload (and, with Postgres, after
    the app restarts).
    """
    try:
        state = graph.get_state({"configurable": {"thread_id": thread_id}})
    except Exception as exc:
        logger.warning("could not read chat state (%s)", type(exc).__name__)
        return None
    for task in state.tasks:
        for item in task.interrupts:
            if isinstance(item.value, dict) and item.value.get("type") == "approval":
                return item.value
    return None
