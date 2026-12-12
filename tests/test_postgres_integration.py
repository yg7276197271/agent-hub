"""Runs only when TEST_DATABASE_URL points at a disposable Postgres database."""
import os
import uuid

import pytest

URL = os.environ.get("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")


def test_saver_and_store_roundtrip_and_isolation():
    from core.persistence import _connect_postgres
    from core import memory
    from core.config import Settings

    pool, saver, store = _connect_postgres(URL)
    try:
        a, b = uuid.uuid4().hex, uuid.uuid4().hex
        memory.save_facts(store, a, ["Name is Asha"], Settings())
        assert [f for _, f in memory.list_memories(store, a)] == ["Name is Asha"]
        assert memory.list_memories(store, b) == []

        cfg = {"configurable": {"thread_id": f"{a}:rag", "checkpoint_ns": ""}}
        from langgraph.checkpoint.base import empty_checkpoint

        saver.put(cfg, empty_checkpoint(), {"source": "input", "step": 0, "parents": {}}, {})
        assert saver.get_tuple(cfg) is not None
        assert saver.get_tuple({"configurable": {"thread_id": f"{b}:rag", "checkpoint_ns": ""}}) is None
        saver.delete_thread(f"{a}:rag")
        assert saver.get_tuple(cfg) is None
        memory.clear_memories(store, a)
    finally:
        pool.close()
