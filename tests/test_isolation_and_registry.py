import ast
from pathlib import Path

import pytest
from langchain_core.tools import tool

from agents.rag.graph import rag_tool
from agents.rag.ingest import RetrieverStore
from core.session import make_thread_id
from core.tools_registry import get_tools, register

ROOT = Path(__file__).resolve().parent.parent


def test_thread_ids_differ_per_session_and_agent():
    ids = {make_thread_id(s, a) for s in ("s1", "s2") for a in ("rag", "tools")}
    assert len(ids) == 4


def test_retriever_store_isolation_and_lru():
    store = RetrieverStore(max_items=2)
    store.put("a:rag", "ra", {"filename": "a.pdf"})
    store.put("b:rag", "rb", {"filename": "b.pdf"})
    assert store.get("a:rag") == "ra"  # touch a, so b is now the oldest
    store.put("c:rag", "rc", {})
    assert store.get("b:rag") is None and store.get("a:rag") == "ra"
    assert store.get("zzz:rag") is None and store.meta("zzz:rag") == {}


def test_rag_tool_hides_thread_id_from_model():
    assert "config" not in rag_tool.tool_call_schema.model_json_schema()["properties"]


def test_rag_tool_without_document_reports_error():
    out = rag_tool.invoke({"query": "x"}, config={"configurable": {"thread_id": "nobody:rag"}})
    assert "error" in out


def test_registry_rejects_non_read_only():
    @tool
    def delete_everything() -> str:
        """Dangerous."""
        return "no"

    with pytest.raises(ValueError):
        register(delete_everything, read_only=False)
    with pytest.raises(KeyError):
        get_tools("delete_everything")


def _imports(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_layering_rules():
    for f in (ROOT / "agents").rglob("*.py"):
        assert "streamlit" not in _imports(f), f"{f} imports streamlit"
        assert "pages" not in _imports(f), f"{f} imports pages"
    for f in (ROOT / "core").rglob("*.py"):
        assert not ({"agents", "pages"} & _imports(f)), f"{f} imports a higher layer"
