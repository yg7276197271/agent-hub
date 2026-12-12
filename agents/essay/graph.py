"""Essay reviewer: three evaluators run in parallel, then one verdict.

Ported from langgraph-tutorials-main/5_UPSC_essay_workflow.ipynb. The graph is the same; the model
comes from the hub's settings and the replies are length-capped.
"""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from core.config import Settings


class EvaluationSchema(BaseModel):
    feedback: str = Field(description="Detailed feedback for the essay")
    score: int = Field(description="Score out of 10", ge=0, le=10)


class EssayState(TypedDict, total=False):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    individual_scores: Annotated[list[int], operator.add]
    avg_score: float


def build_graph(settings: Settings):
    model = ChatOpenAI(model=settings.model, api_key=settings.openai_api_key, max_tokens=settings.max_tokens)
    judge = model.with_structured_output(EvaluationSchema)

    def evaluate(aspect: str, feedback_key: str):
        def node(state: EssayState):
            prompt = (
                f"Evaluate the {aspect} of the following essay and provide a feedback and assign a score "
                f"out of 10 \n {state['essay']}"
            )
            out = judge.invoke(prompt)
            return {feedback_key: out.feedback, "individual_scores": [out.score]}

        return node

    def final_evaluation(state: EssayState):
        prompt = (
            "Based on the following feedbacks create a summarized feedback \n "
            f"language feedback - {state['language_feedback']} \n "
            f"depth of analysis feedback - {state['analysis_feedback']} \n "
            f"clarity of thought feedback - {state['clarity_feedback']}"
        )
        scores = state["individual_scores"]
        return {"overall_feedback": model.invoke(prompt).content, "avg_score": sum(scores) / len(scores)}

    graph = StateGraph(EssayState)
    graph.add_node("evaluate_language", evaluate("language quality", "language_feedback"))
    graph.add_node("evaluate_analysis", evaluate("depth of analysis", "analysis_feedback"))
    graph.add_node("evaluate_thought", evaluate("clarity of thought", "clarity_feedback"))
    graph.add_node("final_evaluation", final_evaluation)
    for name in ("evaluate_language", "evaluate_analysis", "evaluate_thought"):
        graph.add_edge(START, name)
        graph.add_edge(name, "final_evaluation")
    graph.add_edge("final_evaluation", END)
    return graph.compile()
