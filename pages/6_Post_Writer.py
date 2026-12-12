import streamlit as st

from agents.post.graph import build_graph, initial_state
from core import ui

st.set_page_config(page_title="Post Writer", page_icon="🐦")
settings = ui.bootstrap()


st.title("🐦 Post Writer with a Critic")
st.caption(
    f"Give a topic. One model writes a funny post, a critic grades it, and the writer rewrites it "
    f"until the critic approves or {settings.max_post_rounds} rounds are used."
)

topic = st.text_input("Topic", placeholder="e.g. Monday mornings", max_chars=200)
if st.button("Write my post", type="primary"):
    ui.run_workflow_ui(
        ui.cached_graph("post", build_graph),
        agent="post",
        guard_text=topic,
        inputs=initial_state(topic, settings),
        settings=settings,
        step_labels={
            "generate": lambda u: f"✍️ **Draft:** {u['tweet']}",
            "evaluate": lambda u: (
                f"🧐 **Critic: {u['evaluation'].replace('_', ' ')}.** {u['feedback']}"
            ),
            "optimize": lambda u: f"🔁 **Rewrite:** {u['tweet']}",
        },
    )

result = ui.last_result("post")
if result and "tweet" in result:
    st.subheader("Final post")
    st.success(result["tweet"].replace("$", "\\$"))
    verdict = "approved by the critic" if result.get("evaluation") == "approved" else "best after the last round"
    st.caption(f"{len(result.get('tweet_history', []))} version(s) written · {verdict}")

ui.workflow_sidebar(settings)  # last, so the run counter is already up to date
