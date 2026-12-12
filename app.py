import streamlit as st

from core.ui import SLEEP_NOTE

st.set_page_config(page_title="Agent Hub", page_icon="🤖")

st.title("Agent Hub")
st.write("Three small AI agents built with LangGraph. Pick one from the sidebar or the cards below.")

st.page_link("pages/1_RAG_PDF_Chat.py", label="📄 RAG PDF Chat: upload a PDF and ask about it")
st.page_link("pages/2_Tools_Chat.py", label="🔧 Tools Chat: web search, stock price, calculator")
st.page_link("pages/3_MCP_Math_Demo.py", label="🧮 MCP Math Demo: tools served over the Model Context Protocol")

st.info(SLEEP_NOTE)
st.caption(
    "This is a demo with usage limits. Messages are sent to OpenAI to produce answers; "
    "chats are kept only for your visit."
)
