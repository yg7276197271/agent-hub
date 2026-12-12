"""The three ported workflow agents, run with a fake model (no network, no key)."""
from types import SimpleNamespace

import pytest

import agents.essay.graph as essay_mod
import agents.post.graph as post_mod
import agents.review.graph as review_mod
from core.config import Settings
from core.guard import Guard, GuardError
from core.workflow import merge_update, run_workflow

SETTINGS = Settings(openai_api_key="test", max_post_rounds=3)


class FakeLLM:
    """Stands in for ChatOpenAI. `structured` maps a schema name to a list of replies, used in order."""

    structured: dict = {}
    calls: list = []

    def __init__(self, **kw):
        self.schema = None

    def with_structured_output(self, schema):
        clone = FakeLLM()
        clone.schema = schema
        return clone

    def invoke(self, prompt):
        FakeLLM.calls.append(self.schema.__name__ if self.schema else "text")
        if self.schema is None:
            return SimpleNamespace(content="plain text")
        replies = FakeLLM.structured[self.schema.__name__]
        return self.schema(**(replies.pop(0) if len(replies) > 1 else replies[0]))


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    FakeLLM.structured, FakeLLM.calls = {}, []
    for mod in (essay_mod, review_mod, post_mod):
        monkeypatch.setattr(mod, "ChatOpenAI", FakeLLM)


def _run(graph, inputs):
    result = {}
    for node, update in run_workflow(
        graph, agent="t", session_id="s", guard_text="x", inputs=inputs, settings=SETTINGS, guard=Guard(SETTINGS)
    ):
        assert node != "error", update
        merge_update(result, update)
    return result


def test_essay_three_scores_are_averaged():
    FakeLLM.structured = {"EvaluationSchema": [{"feedback": "ok", "score": 6}, {"feedback": "ok", "score": 8}, {"feedback": "ok", "score": 10}]}
    out = _run(essay_mod.build_graph(SETTINGS), {"essay": "words"})
    assert sorted(out["individual_scores"]) == [6, 8, 10]
    assert out["avg_score"] == 8 and out["overall_feedback"] == "plain text"
    assert FakeLLM.calls.count("EvaluationSchema") == 3


def test_review_positive_skips_diagnosis():
    FakeLLM.structured = {"SentimentSchema": [{"sentiment": "positive"}]}
    out = _run(review_mod.build_graph(SETTINGS), {"review": "great"})
    assert out["sentiment"] == "positive" and "diagnosis" not in out and out["response"]
    assert "DiagnosisSchema" not in FakeLLM.calls


def test_review_negative_is_diagnosed_first():
    FakeLLM.structured = {
        "SentimentSchema": [{"sentiment": "negative"}],
        "DiagnosisSchema": [{"issue_type": "Bug", "tone": "angry", "urgency": "high"}],
    }
    out = _run(review_mod.build_graph(SETTINGS), {"review": "broken"})
    assert out["diagnosis"]["issue_type"] == "Bug" and out["response"]


def test_post_stops_when_approved():
    FakeLLM.structured = {"TweetEvaluation": [{"evaluation": "approved", "feedback": "good"}]}
    out = _run(post_mod.build_graph(SETTINGS), post_mod.initial_state("trains", SETTINGS))
    assert len(out["tweet_history"]) == 1 and out["evaluation"] == "approved"


def test_post_loop_is_capped():
    FakeLLM.structured = {"TweetEvaluation": [{"evaluation": "needs_improvement", "feedback": "meh"}]}
    out = _run(post_mod.build_graph(SETTINGS), post_mod.initial_state("trains", SETTINGS))
    assert len(out["tweet_history"]) == SETTINGS.max_post_rounds  # 1 draft + 2 rewrites
    assert out["evaluation"] == "needs_improvement"


def test_merge_update_adds_lists_and_replaces_values():
    acc = merge_update({"a": [1], "b": "x"}, {"a": [2], "b": "y", "c": 3})
    assert acc == {"a": [1, 2], "b": "y", "c": 3}


def test_guard_refuses_before_any_model_call():
    with pytest.raises(GuardError):
        run_workflow(object(), agent="t", session_id="s", guard_text="  ", inputs={}, settings=SETTINGS, guard=Guard(SETTINGS))
    with pytest.raises(GuardError):
        run_workflow(object(), agent="t", session_id="s", guard_text="a" * 5000, inputs={}, settings=SETTINGS, guard=Guard(SETTINGS))


def test_failures_become_plain_sentences():
    class Boom:
        def stream(self, *a, **k):
            raise RuntimeError("secret detail")
            yield  # pragma: no cover

    events = list(run_workflow(Boom(), agent="t", session_id="s", guard_text="x", inputs={}, settings=SETTINGS, guard=Guard(SETTINGS)))
    assert events[0][0] == "error" and "secret" not in events[0][1]["message"]


def test_cached_graph_is_keyed_by_agent():
    from core.ui import cached_graph

    a = cached_graph("agent-a", lambda s: object())
    b = cached_graph("agent-b", lambda s: object())
    assert a is not b and cached_graph("agent-a", lambda s: object()) is a
