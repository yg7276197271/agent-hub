import streamlit as st

from core.config import get_settings
from core.ui import SLEEP_NOTE

st.set_page_config(page_title="Agent Hub", page_icon="🤖")


def home() -> None:
    st.title("Agent Hub")
    st.write("Eight small AI agents built with LangGraph. Pick one from the sidebar or the cards below.")

    st.page_link("pages/1_RAG_PDF_Chat.py", label="📄 RAG PDF Chat: upload a PDF and ask about it")
    st.page_link("pages/2_Tools_Chat.py", label="🔧 Tools Chat: web search, stock price, calculator")
    st.page_link("pages/3_MCP_Math_Demo.py", label="🧮 MCP Math Demo: tools served over the Model Context Protocol")
    st.page_link("pages/4_Essay_Reviewer.py", label="📝 Essay Reviewer: three reviewers grade in parallel")
    st.page_link("pages/5_Review_Reply.py", label="💬 Review Reply Assistant: routes by sentiment, then drafts a reply")
    st.page_link("pages/6_Post_Writer.py", label="🐦 Post Writer: a writer and a critic improve a post in a loop")
    st.page_link("pages/7_Approval_Chat.py", label="✋ Approval Chat: the assistant pauses for your yes or no before a practice order")
    st.page_link("pages/8_Blog_Writer.py", label="📰 Blog Writer: searches, outlines and writes sections in parallel")

    st.info(SLEEP_NOTE)
    settings = get_settings()
    kept = (
        f"Chats are saved for up to {settings.chat_retention_days} days and notes for "
        f"{settings.memory_retention_days} days, tied to this browser."
        if settings.persistence_enabled
        else "Chats are kept only for your visit."
    )
    st.caption(f"This is a demo with usage limits. Messages are sent to OpenAI to produce answers. {kept}")


# The paths below keep the same page URLs as before; only the Home label changes (it was "app").
pages = [
    st.Page(home, title="Home", icon="🏠", default=True),
    st.Page("pages/1_RAG_PDF_Chat.py", title="RAG PDF Chat", icon="📄", url_path="RAG_PDF_Chat"),
    st.Page("pages/2_Tools_Chat.py", title="Tools Chat", icon="🔧", url_path="Tools_Chat"),
    st.Page("pages/3_MCP_Math_Demo.py", title="MCP Math Demo", icon="🧮", url_path="MCP_Math_Demo"),
    st.Page("pages/4_Essay_Reviewer.py", title="Essay Reviewer", icon="📝", url_path="Essay_Reviewer"),
    st.Page("pages/5_Review_Reply.py", title="Review Reply", icon="💬", url_path="Review_Reply"),
    st.Page("pages/6_Post_Writer.py", title="Post Writer", icon="🐦", url_path="Post_Writer"),
    st.Page("pages/7_Approval_Chat.py", title="Approval Chat", icon="✋", url_path="Approval_Chat"),
    st.Page("pages/8_Blog_Writer.py", title="Blog Writer", icon="📰", url_path="Blog_Writer"),
]
st.navigation(pages).run()
