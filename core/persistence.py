"""The one place a checkpointer is created (AD-3, AD-12).

Phase 1 is in memory: nothing is written to disk and history is gone when the app restarts.
A Postgres saver for phase 2 would be returned from here, so agents never see the driver.
"""
from __future__ import annotations

from langgraph.checkpoint.memory import InMemorySaver

_SAVER = InMemorySaver()


def get_checkpointer() -> InMemorySaver:
    return _SAVER
