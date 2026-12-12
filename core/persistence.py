"""The one place checkpointer and store are created (AD-3, AD-12).

With no DATABASE_URL (phase 1) everything is in memory and is gone when the app restarts.
With one, chats (short-term memory) and visitor notes (long-term memory) live in Postgres.
If the database cannot be reached the app falls back to memory instead of failing.
"""
from __future__ import annotations

import logging
import threading
import time

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from core.config import get_settings

logger = logging.getLogger("hub.persistence")

_lock = threading.Lock()
_state: dict = {}
_CLEANUP_EVERY_SECONDS = 6 * 3600


def _connect_postgres(url: str):
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.store.postgres import PostgresStore
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(
        conninfo=url,
        min_size=1,
        max_size=5,
        open=False,
        max_lifetime=600,  # idle hosted databases drop old connections
        check=ConnectionPool.check_connection,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, "connect_timeout": 10},
    )
    pool.open(wait=True, timeout=15)  # a sleeping Neon database wakes in a few seconds
    saver = PostgresSaver(pool)
    saver.setup()
    store = PostgresStore(pool)
    store.setup()
    return pool, saver, store


def _init() -> None:
    with _lock:
        if _state:
            return
        settings = get_settings()
        if settings.database_url:
            try:
                pool, saver, store = _connect_postgres(settings.database_url)
                _state.update(pool=pool, saver=saver, store=store, mode="postgres", cleaned=0.0)
                return
            except Exception as exc:  # never show details; the host may be asleep or misconfigured
                logger.warning("Postgres unavailable (%s); using memory", type(exc).__name__)
        _state.update(pool=None, saver=InMemorySaver(), store=InMemoryStore(), mode="memory", cleaned=0.0)


def get_checkpointer():
    _init()
    return _state["saver"]


def get_store():
    _init()
    return _state["store"]


def mode() -> str:
    """"postgres" when chats and notes are saved, else "memory"."""
    _init()
    return _state["mode"]


def maybe_cleanup() -> None:
    """Delete chats idle past the retention period and notes past theirs (at most every 6 hours)."""
    _init()
    if _state["mode"] != "postgres" or time.time() - _state["cleaned"] < _CLEANUP_EVERY_SECONDS:
        return
    _state["cleaned"] = time.time()
    s = get_settings()
    try:
        with _state["pool"].connection() as conn:
            rows = conn.execute(
                "SELECT thread_id FROM checkpoints GROUP BY thread_id "
                "HAVING max((checkpoint->>'ts')::timestamptz) < now() - make_interval(days => %s)",
                (s.chat_retention_days,),
            ).fetchall()
            conn.execute(
                "DELETE FROM store WHERE updated_at < now() - make_interval(days => %s)",
                (s.memory_retention_days,),
            )
        for row in rows:
            _state["saver"].delete_thread(row["thread_id"])
        if rows:
            logger.info("cleaned %d old chats", len(rows))
    except Exception as exc:
        logger.warning("cleanup failed (%s)", type(exc).__name__)
