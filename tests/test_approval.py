"""The approval chat: the graph pauses before a practice order and resumes on yes or no (fake model)."""
import uuid
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

import agents.approval.graph as approval_mod
import core.graph_kit as kit
from core.approval import pending_approval
from core.config import Settings
from core.guard import Guard, run_turn

SETTINGS = Settings(openai_api_key="test")


class FakeChat:
    script: list = []
    bind_kwargs: dict = {}

    def __init__(self, **kw):
        pass

    def bind_tools(self, tools, **kw):
        FakeChat.bind_kwargs = kw
        return self

    def with_config(self, **kw):
        return self

    def invoke(self, messages):
        return FakeChat.script.pop(0)


def buy(symbol="AAPL", quantity=5):
    call = {"name": "purchase_stock", "args": {"symbol": symbol, "quantity": quantity}, "id": "c1"}
    return AIMessage(content="", tool_calls=[call])


@pytest.fixture
def graph(monkeypatch):
    monkeypatch.setattr(kit, "ChatOpenAI", FakeChat)
    return approval_mod.build_graph(SETTINGS)


def cfg():
    return {"configurable": {"thread_id": f"t-{uuid.uuid4().hex}"}}


def start(graph, config, *replies):
    FakeChat.script = list(replies)
    return graph.invoke({"messages": [HumanMessage(content="buy")]}, config=config)


def last_tool_message(result):
    return next(m for m in reversed(result["messages"]) if isinstance(m, ToolMessage))


def test_order_pauses_for_approval(graph):
    config = cfg()
    start(graph, config, buy(), AIMessage(content="done"))
    pending = pending_approval(graph, config["configurable"]["thread_id"])
    assert pending["symbol"] == "AAPL" and pending["quantity"] == 5 and pending["type"] == "approval"


def test_approve_places_the_practice_order(graph):
    config = cfg()
    start(graph, config, buy(), AIMessage(content="Order placed."))
    result = graph.invoke(Command(resume="yes"), config=config)
    assert "success" in last_tool_message(result).content
    assert pending_approval(graph, config["configurable"]["thread_id"]) is None


def test_decline_cancels_the_order(graph):
    config = cfg()
    start(graph, config, buy(), AIMessage(content="Okay, cancelled."))
    result = graph.invoke(Command(resume="no"), config=config)
    assert "cancelled" in last_tool_message(result).content


def test_bad_orders_never_ask_for_approval(graph):
    for symbol, qty in (("AAPL", 0), ("AAPL", 5000), ("not a ticker!", 5)):
        config = cfg()
        result = start(graph, config, buy(symbol, qty), AIMessage(content="Sorry."))
        assert pending_approval(graph, config["configurable"]["thread_id"]) is None
        assert "error" in last_tool_message(result).content


def test_one_tool_call_at_a_time(graph):
    assert FakeChat.bind_kwargs == {"parallel_tool_calls": False}


def test_resume_is_not_counted_and_only_accepts_yes_or_no():
    seen = {}

    class Stub:
        def stream(self, payload, config=None, stream_mode=None):
            seen["payload"] = payload
            return iter(())

    guard = Guard(SETTINGS)
    before = guard.remaining("s")
    list(run_turn(Stub(), agent="approval", session_id="s", thread_id="t", text="", resume="yes", settings=SETTINGS, guard=guard))
    assert isinstance(seen["payload"], Command) and seen["payload"].resume == "yes"
    assert guard.remaining("s") == before  # the turn was counted when it started
    with pytest.raises(ValueError):
        run_turn(Stub(), agent="approval", session_id="s", thread_id="t", text="", resume="maybe", settings=SETTINGS, guard=guard)
    with pytest.raises(ValueError):
        run_turn(Stub(), agent="approval", session_id="s", thread_id="t", text="", resume="yes", mode="async", settings=SETTINGS, guard=guard)
