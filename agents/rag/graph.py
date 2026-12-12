"""RAG agent: answers questions about the PDF this visitor uploaded."""
from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from agents.rag.ingest import STORE
from core.config import Settings
from core.graph_kit import build_react_graph
from core.tools_registry import get_tools, register

SPEC = {"name": "rag", "title": "RAG PDF Chat", "tools": ["rag_tool"]}

SYSTEM_PROMPT = (
    "You answer questions about the PDF the visitor uploaded in this chat. Always call "
    "`rag_tool` for document questions and base the answer only on what it returns; mention "
    "page numbers when available. If it reports no document, ask the visitor to upload a PDF. "
    "If the passages do not contain the answer, say so."
)


@tool
def rag_tool(query: str, config: RunnableConfig) -> dict:
    """Retrieve relevant passages from the PDF uploaded in this chat."""
    # The thread id comes from the run config, never from the model, so one visitor
    # can never ask for another visitor's document.
    thread_id = (config or {}).get("configurable", {}).get("thread_id")
    retriever = STORE.get(thread_id)
    if retriever is None:
        return {"error": "No document indexed for this chat. Upload a PDF first.", "query": query}
    found = retriever.invoke(query)
    return {
        "query": query,
        "context": [d.page_content for d in found],
        "pages": [d.metadata.get("page") for d in found],
        "source_file": STORE.meta(thread_id).get("filename"),
    }


register(rag_tool, read_only=True)


def build_graph(settings: Settings):
    return build_react_graph(settings, get_tools("rag_tool"), SYSTEM_PROMPT)
