"""The blog writer, run with a fake model and a fake search (no network, no key)."""
from types import SimpleNamespace

import pytest

import agents.blog.graph as blog
from agents.blog import research
from agents.blog.clean import clean, close_fences, escape_dollars
from core.config import Settings
from core.guard import Guard, GuardError, Quota, RunLimit
from core.workflow import merge_update, run_workflow

SETTINGS = Settings(openai_api_key="test", tavily_api_key="key")
LIMIT = RunLimit("blog", 1, 10)
SOURCE = {"title": "Good [docs]", "url": "https://good.example/a", "snippet": "facts", "published": ""}


class FakeLLM:
    replies: dict = {}
    calls: list = []
    prompts: list = []
    section = "Body [Source](https://good.example/a) and [bad](https://evil.example) ![x](https://evil.example/p.png)"

    def __init__(self, **kw):
        self.schema = None

    def with_structured_output(self, schema):
        clone = FakeLLM()
        clone.schema = schema
        return clone

    def invoke(self, messages):
        FakeLLM.calls.append(self.schema.__name__ if self.schema else "section")
        if self.schema:
            return self.schema(**FakeLLM.replies[self.schema.__name__])
        FakeLLM.prompts.append(messages[0].content)
        return SimpleNamespace(content=FakeLLM.section)


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    FakeLLM.calls, FakeLLM.prompts = [], []
    FakeLLM.replies = {
        "Route": {"needs_research": True, "news": False, "queries": ["a"]},
        "Outline": {"title": "A title", "sections": [{"title": f"S{i}", "goal": "g"} for i in range(8)]},
    }
    monkeypatch.setattr(blog, "ChatOpenAI", FakeLLM)


def _run(graph, guard=None, session="s"):
    result, nodes = {}, []
    for node, update in run_workflow(
        graph, agent="blog", session_id=session, guard_text="topic", inputs=blog.initial_state("topic"),
        settings=SETTINGS, guard=guard or Guard(SETTINGS), run_limit=LIMIT,
    ):
        assert node != "error", update
        nodes.append(node)
        merge_update(result, update)
    return result, nodes


def test_topic_to_markdown_runs_each_step_once():
    result, nodes = _run(blog.build_graph(SETTINGS, search=lambda q, s, news: [SOURCE]))
    assert FakeLLM.calls.count("Route") == 1 and FakeLLM.calls.count("Outline") == 1
    assert FakeLLM.calls.count("section") == SETTINGS.blog_max_sections  # 8 planned, capped at 5
    assert nodes.count("write_section") == 5 and nodes[-1] == "merge"
    final = result["final"]
    assert final.startswith("# A title") and final.index("## S0") < final.index("## S4")
    assert "evil.example" not in final and "![" not in final and "bad" in final
    assert "## Sources" in final and "[Good (docs)](https://good.example/a)" in final


def test_no_research_skips_the_search():
    FakeLLM.replies["Route"] = {"needs_research": False, "news": False, "queries": []}

    def boom(*a, **k):
        raise AssertionError("searched")

    result, nodes = _run(blog.build_graph(SETTINGS, search=boom))
    assert "research" not in nodes and result["final"].startswith("# A title") and not result.get("note")


def test_no_search_key_still_writes_and_says_so():
    result, _ = _run(blog.build_graph(Settings(openai_api_key="test")))
    assert "without web sources" in result["note"] and "## Sources" not in result["final"]


def test_second_blog_in_a_visit_is_refused_without_a_model_call():
    guard, graph = Guard(SETTINGS), blog.build_graph(SETTINGS, search=lambda q, s, news: [])
    _run(graph, guard)
    FakeLLM.calls = []
    with pytest.raises(GuardError, match="per visit"):
        _run(graph, guard)
    assert FakeLLM.calls == []
    assert guard.remaining("s") == SETTINGS.max_messages_per_session - 1  # the refusal cost nothing
    assert guard.runs_left("s", LIMIT) == 0 and guard.runs_left("other", LIMIT) == 1


def test_daily_blog_cap_covers_all_visitors():
    guard, limit = Guard(SETTINGS), RunLimit("blog", 1, 2)
    guard.check_message("a", "t", limit)
    guard.check_message("b", "t", limit)
    with pytest.raises(GuardError, match="Today's blog limit"):
        guard.check_message("c", "t", limit)
    guard.check_message("c", "a normal chat message")


class _Response:
    def __init__(self, results):
        self._results = results

    def raise_for_status(self):
        pass

    def json(self):
        return {"results": self._results}


def test_search_is_capped_deduplicated_and_dated_for_news():
    bodies = []

    def post(url, json, headers, timeout):
        bodies.append(json)
        return _Response([{"title": "T\n2", "url": "https://x.example", "content": "c"}, {"url": "javascript:alert(1)"}])

    found = research.search(["a", "b", "c", "d"], SETTINGS, news=True, post=post, quota=Quota(2))
    assert len(bodies) == 2  # the daily quota stops the third search
    assert bodies[0]["topic"] == "news" and bodies[0]["time_range"] == "week"
    assert [r["url"] for r in found] == ["https://x.example"] and found[0]["title"] == "T 2"


def test_search_failure_gives_no_sources():
    def post(*a, **k):
        raise TimeoutError

    assert research.search(["a"], SETTINGS, post=post, quota=Quota(5)) == []


def test_cleaning_keeps_code_and_allowed_links():
    text = "<script>x</script> see https://evil.example and https://ok.example.\n```py\nList<int> x = a$b  # https://in.code\n```\n[r]: https://evil.example\n<https://evil.example>"
    out = clean(text, {"https://ok.example"})
    assert "evil.example" not in out and "<script>" not in out
    assert "https://ok.example" in out and "List<int> x = a$b  # https://in.code" in out


def test_display_helpers():
    assert close_fences("```py\nx").endswith("```") and close_fences("a") == "a"
    assert escape_dollars("$5 `$HOME`") == "\\$5 `$HOME`"


def test_news_sections_are_told_not_to_write_tutorials():
    FakeLLM.replies["Route"] = {"needs_research": True, "news": True, "queries": ["a"]}
    _run(blog.build_graph(SETTINGS, search=lambda q, s, news: [SOURCE]))
    assert FakeLLM.prompts and all("No tutorials and no code" in p for p in FakeLLM.prompts)
