"""One background event loop for async-only work (MCP tools, async graphs)."""
from __future__ import annotations

import asyncio
import threading

_LOOP = asyncio.new_event_loop()
_THREAD = threading.Thread(target=_LOOP.run_forever, daemon=True, name="hub-async")
_THREAD.start()


def run_async(coro, timeout: float | None = 60):
    return asyncio.run_coroutine_threadsafe(coro, _LOOP).result(timeout)
