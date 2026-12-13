"""The single choke point for every agent turn (AD-4).

Counters live in process memory and reset when the app sleeps. That is accepted; the spend cap
on the API key's own project is the real backstop.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Callable, Iterator

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from core.aio import run_async
from core.config import Settings, get_settings

logger = logging.getLogger("hub.guard")

Event = tuple[str, str]  # ("text" | "tool", payload)


class GuardError(Exception):
    """A refusal that is safe to show the visitor as-is."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def _utc_today() -> date:
    return datetime.now(timezone.utc).date()


@dataclass(frozen=True)
class RunLimit:
    """Extra caps for an agent whose single run is expensive (AD-13)."""

    name: str
    per_session: int
    per_day: int


class Quota:
    """A daily counter, used for the stock lookups (AD-8)."""

    def __init__(self, limit: int, today: Callable[[], date] = _utc_today):
        self._limit, self._today = limit, today
        self._day, self._used = today(), 0
        self._lock = threading.Lock()

    def try_take(self) -> bool:
        with self._lock:
            if self._today() != self._day:
                self._day, self._used = self._today(), 0
            if self._used >= self._limit:
                return False
            self._used += 1
            return True


class Guard:
    def __init__(self, settings: Settings, today: Callable[[], date] = _utc_today):
        self._s, self._today = settings, today
        self._lock = threading.Lock()
        self._per_session: dict[str, int] = {}
        self._uploads: dict[str, int] = {}
        self._runs: dict[tuple[str, str], int] = {}  # (run name, session id)
        self._day_runs: dict[str, int] = {}
        self._day, self._day_count = today(), 0

    def _roll_day(self) -> None:
        if self._today() != self._day:
            self._day, self._day_count = self._today(), 0
            self._day_runs = {}

    def check_message(self, session_id: str, text: str, run_limit: RunLimit | None = None) -> None:
        if not text or not text.strip():
            raise GuardError("Please type a message.")
        if len(text) > self._s.max_input_chars:
            raise GuardError(
                f"Messages are limited to {self._s.max_input_chars:,} characters. Please shorten it."
            )
        with self._lock:
            self._roll_day()
            if self._per_session.get(session_id, 0) >= self._s.max_messages_per_session:
                raise GuardError(
                    f"This demo allows {self._s.max_messages_per_session} messages per visit. "
                    "Please come back later."
                )
            if self._day_count >= self._s.max_messages_per_day:
                raise GuardError("The demo has reached its daily limit. Please try again tomorrow.")
            if run_limit:  # checked before anything is counted, so a refusal costs nothing
                run_key = (run_limit.name, session_id)
                if self._runs.get(run_key, 0) >= run_limit.per_session:
                    raise GuardError(
                        f"This demo allows {run_limit.per_session} {run_limit.name} per visit. Please come back later."
                    )
                if self._day_runs.get(run_limit.name, 0) >= run_limit.per_day:
                    raise GuardError(f"Today's {run_limit.name} limit is used up. Please try again tomorrow.")
                self._runs[run_key] = self._runs.get(run_key, 0) + 1
                self._day_runs[run_limit.name] = self._day_runs.get(run_limit.name, 0) + 1
            self._per_session[session_id] = self._per_session.get(session_id, 0) + 1
            self._day_count += 1

    def check_upload(self, session_id: str) -> None:
        with self._lock:
            if self._uploads.get(session_id, 0) >= self._s.max_pdf_uploads_per_session:
                raise GuardError(
                    f"This demo allows {self._s.max_pdf_uploads_per_session} PDF uploads per visit."
                )
            self._uploads[session_id] = self._uploads.get(session_id, 0) + 1

    def runs_left(self, session_id: str, limit: RunLimit) -> int:
        with self._lock:
            self._roll_day()
            visit = limit.per_session - self._runs.get((limit.name, session_id), 0)
            day = limit.per_day - self._day_runs.get(limit.name, 0)
            return max(0, min(visit, day))

    def remaining(self, session_id: str) -> int:
        with self._lock:
            return max(0, self._s.max_messages_per_session - self._per_session.get(session_id, 0))


_GUARD: Guard | None = None
_GUARD_LOCK = threading.Lock()


def get_guard() -> Guard:
    global _GUARD
    with _GUARD_LOCK:
        if _GUARD is None:
            _GUARD = Guard(get_settings())
        return _GUARD


def _as_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def _stream_events(graph, payload, config: dict) -> Iterator[Event]:
    for chunk, meta in graph.stream(payload, config=config, stream_mode="messages"):
        if "nostream" in (meta or {}).get("tags", []):
            continue  # helper model calls (notes, summaries) are not part of the visible answer
        if isinstance(chunk, ToolMessage):
            yield ("tool", chunk.name or "tool")
        elif isinstance(chunk, AIMessage):
            piece = _as_text(chunk.content)
            if piece:
                yield ("text", piece)


def _async_events(graph, text: str, config: dict) -> Iterator[Event]:
    result = run_async(
        graph.ainvoke({"messages": [HumanMessage(content=text)]}, config=config), timeout=90
    )
    messages = result["messages"]
    start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    answer = ""
    for message in messages[start + 1 :]:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                yield ("tool", f"{call['name']}({json.dumps(call['args'])})")
            if _as_text(message.content):
                answer = _as_text(message.content)
    if answer:
        yield ("text", answer)


def _guarded(events: Iterator[Event]) -> Iterator[Event]:
    try:
        yield from events
    except GraphRecursionError:
        yield ("text", "I couldn't finish that within the step limit. Try a simpler question.")
    except Exception as exc:  # never show a trace; log the type only (no visitor text)
        logger.warning("turn failed: %s", type(exc).__name__)
        yield ("text", "Something went wrong while answering. Please try again in a moment.")


def run_turn(
    graph,
    *,
    agent: str,
    session_id: str,
    thread_id: str,
    text: str,
    mode: str = "stream",
    visitor_id: str | None = None,
    settings: Settings | None = None,
    guard: Guard | None = None,
    resume: str | None = None,
) -> Iterator[Event]:
    """Check every limit, then return the turn's events. Raises GuardError immediately.

    `resume` ("yes" or "no") continues a turn that paused for the visitor's approval. It was already
    counted when the turn started, so it is not counted again.
    """
    s = settings or get_settings()
    if resume is not None:
        if mode != "stream" or resume not in ("yes", "no"):
            raise ValueError("resume must be 'yes' or 'no' and needs mode='stream'")
        payload = Command(resume=resume)
    else:
        (guard or get_guard()).check_message(session_id, text)
        payload = {"messages": [HumanMessage(content=text)]}
    config = {
        "configurable": {"thread_id": thread_id, "visitor_id": visitor_id},
        "recursion_limit": s.recursion_limit,
        "run_name": f"hub_{agent}_turn",
        "tags": [agent],
        "metadata": {"session_id": session_id, "agent": agent},
    }
    events = _async_events(graph, text, config) if mode == "async" else _stream_events(graph, payload, config)
    return _guarded(events)
