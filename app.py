import streamlit as st

from core.ui import SLEEP_NOTE

st.set_page_config(page_title="Agent Hub", page_icon="🤖")

st.title("Agent Hub")
st.write("Seven small AI agents built with LangGraph. Pick one from the sidebar or the cards below.")

st.page_link("pages/1_RAG_PDF_Chat.py", label="📄 RAG PDF Chat: upload a PDF and ask about it")
st.page_link("pages/2_Tools_Chat.py", label="🔧 Tools Chat: web search, stock price, calculator")
st.page_link("pages/3_MCP_Math_Demo.py", label="🧮 MCP Math Demo: tools served over the Model Context Protocol")

st.page_link("pages/4_Essay_Reviewer.py", label="📝 Essay Reviewer: three reviewers grade in parallel")
st.page_link("pages/5_Review_Reply.py", label="💬 Review Reply Assistant: routes by sentiment, then drafts a reply")
st.page_link("pages/6_Post_Writer.py", label="🐦 Post Writer: a writer and a critic improve a post in a loop")
st.page_link("pages/7_Approval_Chat.py", label="✋ Approval Chat: the assistant pauses for your yes or no before a practice order")

st.info(SLEEP_NOTE)
st.caption(
    "This is a demo with usage limits. Messages are sent to OpenAI to produce answers; "
    "chats are kept only for your visit."
)
