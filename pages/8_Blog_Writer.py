import io
import re
import zipfile

import streamlit as st

from agents.blog.clean import escape_dollars, split_images
from agents.blog.graph import build_graph, initial_state
from core import ui
from core.guard import RunLimit, get_guard
from core.session import session_id

st.set_page_config(page_title="Blog Writer", page_icon="📰")
settings = ui.bootstrap()
limit = RunLimit("blog", settings.blog_runs_per_session, settings.blog_runs_per_day)


st.title("📰 Blog Writer")
st.caption(
    "Give a topic. The agent decides whether to search the web, plans an outline, writes the sections "
    "in parallel, puts the post together and adds up to "
    f"{settings.blog_max_images} diagrams. It takes about a minute."
)

topic = st.text_input(
    "Topic", placeholder="e.g. How vector databases work", max_chars=settings.blog_max_topic_chars
)
if st.button("Write my blog", type="primary"):
    ui.run_workflow_ui(
        ui.cached_graph("blog", build_graph),
        agent="blog",
        guard_text=topic,
        inputs=initial_state(topic),
        settings=settings,
        run_limit=limit,
        step_labels={
            "route": lambda u: "🧭 " + ("Searching the web first" if u["needs_research"] else "No web search needed"),
            "research": lambda u: f"🔎 Found {len(u['sources'])} source(s)",
            "plan_outline": lambda u: f"🧩 Outline: **{u['title']}**, {len(u['outline'])} sections",
            "write_section": lambda u: f"✍️ Wrote section {u['sections'][0][0] + 1}",
            "merge": lambda u: "📄 Put the post together",
            "illustrate": lambda u: f"🖼️ Added {len(u['images'])} diagram(s)",
        },
    )

result = ui.last_result("blog")
if result and result.get("final"):
    if result.get("note"):
        st.info(result["note"])
    files = result.get("images") or {}
    for kind, value in split_images(result["final"], files):
        if kind == "image":
            st.image(files[value])
        else:
            st.markdown(escape_dollars(value))
    name = re.sub(r"[^a-z0-9]+", "_", str(result.get("title", "")).lower()).strip("_")[:60] or "blog"
    if files:  # the markdown and its images travel together
        bundle = io.BytesIO()
        with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(f"{name}.md", result["final"])
            for path, data in files.items():
                archive.writestr(path, data)
        st.download_button("Download blog with images (zip)", bundle.getvalue(), file_name=f"{name}.zip", mime="application/zip")
    else:
        st.download_button("Download Markdown", result["final"], file_name=f"{name}.md", mime="text/markdown")

st.sidebar.caption(
    f"Blogs left this visit: **{get_guard().runs_left(session_id(), limit)}** of "
    f"{settings.blog_runs_per_session} ({settings.blog_runs_per_day} a day for everyone). "
    "Search queries go to Tavily when the topic needs current facts."
)
ui.workflow_sidebar(settings, settings.blog_max_topic_chars)  # last, so the counters are already up to date
