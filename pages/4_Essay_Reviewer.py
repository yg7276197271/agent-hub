import streamlit as st

from agents.essay.graph import build_graph
from core import ui

st.set_page_config(page_title="Essay Reviewer", page_icon="📝")
settings = ui.bootstrap()


st.title("📝 Essay Reviewer")
st.caption(
    "Three reviewers grade your essay at the same time (language, depth of analysis, clarity of thought). "
    "A final step combines them into one verdict."
)

essay = st.text_area("Paste an essay", height=260, max_chars=settings.max_input_chars)
if st.button("Review my essay", type="primary"):
    ui.run_workflow_ui(
        ui.cached_graph("essay", build_graph),
        agent="essay",
        guard_text=essay,
        inputs={"essay": essay},
        settings=settings,
        step_labels={
            "evaluate_language": lambda u: f"✍️ Language reviewer scored **{u['individual_scores'][0]}/10**",
            "evaluate_analysis": lambda u: f"🔎 Analysis reviewer scored **{u['individual_scores'][0]}/10**",
            "evaluate_thought": lambda u: f"💡 Clarity reviewer scored **{u['individual_scores'][0]}/10**",
            "final_evaluation": lambda u: "🧾 Verdict written",
        },
    )

result = ui.last_result("essay")
if result and "avg_score" in result:
    st.metric("Average score", f"{result['avg_score']:.1f} / 10")
    st.subheader("Overall feedback")
    st.markdown(result["overall_feedback"].replace("$", "\\$"))
    with st.expander("Each reviewer's notes"):
        for title, key in (
            ("Language", "language_feedback"),
            ("Depth of analysis", "analysis_feedback"),
            ("Clarity of thought", "clarity_feedback"),
        ):
            st.markdown(f"**{title}**")
            st.write(result[key].replace("$", "\\$"))

ui.workflow_sidebar(settings)  # last, so the run counter is already up to date
