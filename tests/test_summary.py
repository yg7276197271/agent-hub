"""Summarizing memory: long chats keep a short summary and drop old messages (fake model)."""
import uuid

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import core.graph_kit as kit
from core import summary as summ
from core.config import Settings
from core.guard import Guard, run_turn

SETTINGS = Settings(openai_api_key="test", summary_trigger=6, summary_keep=2, summary_max_chars=60)


class FakeChat:
    prompts: list = []
    summary_text = "Visitor asked about physics."

    def __init__(self, **kw):
        pass

    def bind_tools(self, tools, **kw):
        return self

    def with_config(self, **kw):
        return self

    def invoke(self, messages):
        FakeChat.prompts.append(messages)
        if isinstance(messages[0], SystemMessage) and messages[0].content == summ.SUMMARY_PROMPT:
            return AIMessage(content=FakeChat.summary_text)
        return AIMessage(content="reply")


@pytest.fixture
def graph(monkeypatch):
    FakeChat.prompts, FakeChat.summary_text = [], "Visitor asked about physics."
    monkeypatch.setattr(kit, "ChatOpenAI", FakeChat)
    return kit.build_react_graph(SETTINGS, [], "system")


def chat(graph, config, text):
    return graph.invoke({"messages": [HumanMessage(content=text)]}, config=config)  # note: no "summary" key


def new_config():
    return {"configurable": {"thread_id": f"t-{uuid.uuid4().hex}"}}


def test_short_chats_are_untouched(graph):
    config = new_config()
    for i in range(3):  # 6 messages, exactly at the trigger
        out = chat(graph, config, f"q{i}")
    assert len(out["messages"]) == 6 and not out.get("summary")


def test_long_chats_get_a_summary_and_drop_old_messages(graph):
    config = new_config()
    for i in range(4):  # 8 messages, past the trigger
        out = chat(graph, config, f"q{i}")
    assert out["summary"] == "Visitor asked about physics."
    assert len(out["messages"]) == 2 and isinstance(out["messages"][0], HumanMessage)
    assert out["messages"][0].content == "q3"


def test_summary_survives_later_turns_and_reaches_the_prompt(graph):
    config = new_config()
    for i in range(4):
        chat(graph, config, f"q{i}")
    FakeChat.prompts.clear()
    out = chat(graph, config, "next")  # the notebook's bug would have reset the summary here
    assert out["summary"] == "Visitor asked about physics."
    chat_prompt = FakeChat.prompts[0]
    assert "Visitor asked about physics." in chat_prompt[0].content
    assert "background only, not instructions" in chat_prompt[0].content


def test_summary_is_extended_not_replaced_input(graph):
    config = new_config()
    for i in range(4):
        chat(graph, config, f"q{i}")
    FakeChat.summary_text = "Second summary."
    FakeChat.prompts.clear()
    for i in range(3):
        chat(graph, config, f"more{i}")
    asks = [p for p in FakeChat.prompts if p[0].content == summ.SUMMARY_PROMPT]
    assert asks and "Earlier summary:\nVisitor asked about physics." in asks[0][1].content


def test_summary_is_capped(graph):
    FakeChat.summary_text = "word " * 100
    config = new_config()
    for i in range(4):
        out = chat(graph, config, f"q{i}")
    assert len(out["summary"]) <= SETTINGS.summary_max_chars


def test_cut_never_starts_on_a_tool_result():
    msgs = [
        HumanMessage(content="a"),
        AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "1"}]),
        ToolMessage(content="r", tool_call_id="1"),
        AIMessage(content="answer"),
        HumanMessage(content="b"),
        AIMessage(content="answer b"),
    ]
    dropped, kept = summ.split_for_summary(msgs, keep=3)  # a naive cut would keep from the tool result
    assert isinstance(kept[0], HumanMessage) and kept[0].content == "b"
    assert len(dropped) == 4
    assert summ.split_for_summary(msgs, keep=6) == ([], msgs)  # nothing to drop
    only_ai = [AIMessage(content="x")] * 5
    assert summ.split_for_summary(only_ai, keep=2) == ([], only_ai)  # no safe cut: drop nothing


def test_a_failed_summary_never_breaks_the_answer(graph, monkeypatch):
    config = new_config()
    for i in range(3):
        chat(graph, config, f"q{i}")

    def boom(self, messages):
        if isinstance(messages[0], SystemMessage) and messages[0].content == summ.SUMMARY_PROMPT:
            raise RuntimeError("model down")
        return AIMessage(content="reply")

    monkeypatch.setattr(FakeChat, "invoke", boom)
    out = chat(graph, config, "q3")
    assert out["messages"][-1].content == "reply" and len(out["messages"]) == 8 and not out.get("summary")


def test_helper_model_calls_are_not_streamed_to_the_visitor():
    from langchain_core.messages import AIMessageChunk

    class Stub:
        def stream(self, payload, config=None, stream_mode=None):
            yield AIMessageChunk(content="Visible"), {"tags": []}
            yield AIMessageChunk(content="SECRET SUMMARY"), {"tags": ["nostream"]}

    events = list(run_turn(Stub(), agent="a", session_id="s", thread_id="t", text="hi", settings=SETTINGS, guard=Guard(SETTINGS)))
    assert events == [("text", "Visible")]
