import streamlit as st

from agents.review.graph import build_graph
from core import ui

st.set_page_config(page_title="Review Reply Assistant", page_icon="💬")
settings = ui.bootstrap()


st.title("💬 Review Reply Assistant")
st.caption(
    "Paste a customer review. Positive reviews get a thank-you. Negative ones are diagnosed first "
    "(issue type, tone, urgency), then answered with a fitting reply."
)

review = st.text_area("Paste a customer review", height=160, max_chars=settings.max_input_chars)
if st.button("Draft a reply", type="primary"):
    ui.run_workflow_ui(
        ui.cached_graph("review", build_graph),
        agent="review",
        guard_text=review,
        inputs={"review": review},
        settings=settings,
        step_labels={
            "find_sentiment": lambda u: f"🧭 Sentiment: **{u['sentiment']}**",
            "run_diagnosis": lambda u: (
                f"🩺 Diagnosis: **{u['diagnosis']['issue_type']}**, tone **{u['diagnosis']['tone']}**, "
                f"urgency **{u['diagnosis']['urgency']}**"
            ),
            "positive_response": lambda u: "✉️ Thank-you drafted",
            "negative_response": lambda u: "✉️ Resolution drafted",
        },
    )

result = ui.last_result("review")
if result and "response" in result:
    st.subheader("Suggested reply")
    st.markdown(result["response"].replace("$", "\\$"))
    if result.get("diagnosis"):
        d = result["diagnosis"]
        st.caption(f"Diagnosis used: {d['issue_type']} · {d['tone']} · {d['urgency']} urgency")

ui.workflow_sidebar(settings)  # last, so the run counter is already up to date
