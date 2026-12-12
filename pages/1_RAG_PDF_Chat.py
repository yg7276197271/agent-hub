import streamlit as st

from agents.rag.graph import build_graph
from agents.rag.ingest import PdfRejected, document_info, ingest_pdf
from core import ui
from core.guard import GuardError, get_guard
from core.session import session_id, thread_id

st.set_page_config(page_title="RAG PDF Chat", page_icon="📄")
settings = ui.bootstrap()


@st.cache_resource
def _graph():
    return build_graph(settings)


st.title("📄 RAG PDF Chat")
st.caption("Upload one PDF (max 5 MB, 60 pages) and ask questions about it.")

tid = thread_id("rag")
status = st.sidebar.empty()
uploaded = st.sidebar.file_uploader("Upload a PDF", type=["pdf"])

if uploaded is not None and st.session_state.get("_rag_file_id") != uploaded.file_id:
    st.session_state["_rag_file_id"] = uploaded.file_id
    try:
        get_guard().check_upload(session_id())
        with st.sidebar.status("Indexing PDF…", expanded=False) as box:
            ingest_pdf(uploaded.getvalue(), tid, uploaded.name, settings)
            box.update(label="✅ PDF indexed", state="complete")
    except (GuardError, PdfRejected) as err:
        st.sidebar.error(getattr(err, "message", None) or str(err))

info = document_info(tid)
if info:
    status.success(f"Using `{info['filename']}` ({info['chunks']} chunks, {info['documents']} pages)")
else:
    status.info("No PDF indexed yet.")

ui.sidebar_info("rag", settings)
ui.render_chat(agent="rag", graph=_graph(), mode="stream", placeholder="Ask about your PDF")
