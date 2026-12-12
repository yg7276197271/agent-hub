"""Review reply assistant: route by sentiment, diagnose negatives, then draft the reply.

Ported from langgraph-tutorials-main/7_review_reply_workflow.ipynb. One prompt had a stray quote
and line break in the notebook; it is tidied here, with the same meaning.
"""
from __future__ import annotations

from typing import Literal, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from core.config import Settings


class SentimentSchema(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(description="Sentiment of the review")


class DiagnosisSchema(BaseModel):
    issue_type: Literal["UX", "Performance", "Bug", "Support", "Other"] = Field(
        description="The category of issue mentioned in the review"
    )
    tone: Literal["angry", "frustrated", "disappointed", "calm"] = Field(
        description="The emotional tone expressed by the user"
    )
    urgency: Literal["low", "medium", "high"] = Field(description="How urgent or critical the issue appears to be")


class ReviewState(TypedDict, total=False):
    review: str
    sentiment: Literal["positive", "negative"]
    diagnosis: dict
    response: str


def build_graph(settings: Settings):
    model = ChatOpenAI(model=settings.model, api_key=settings.openai_api_key, max_tokens=settings.max_tokens)
    sentiment_model = model.with_structured_output(SentimentSchema)
    diagnosis_model = model.with_structured_output(DiagnosisSchema)

    def find_sentiment(state: ReviewState):
        prompt = f"For the following review find out the sentiment \n {state['review']}"
        return {"sentiment": sentiment_model.invoke(prompt).sentiment}

    def check_sentiment(state: ReviewState) -> Literal["positive_response", "run_diagnosis"]:
        return "positive_response" if state["sentiment"] == "positive" else "run_diagnosis"

    def positive_response(state: ReviewState):
        prompt = (
            f'Write a warm thank-you message in response to this review:\n\n"{state["review"]}"\n'
            "Also, kindly ask the user to leave feedback on our website."
        )
        return {"response": model.invoke(prompt).content}

    def run_diagnosis(state: ReviewState):
        prompt = f"Diagnose this negative review:\n\n{state['review']}\nReturn issue_type, tone, and urgency."
        return {"diagnosis": diagnosis_model.invoke(prompt).model_dump()}

    def negative_response(state: ReviewState):
        d = state["diagnosis"]
        prompt = (
            "You are a support assistant.\n"
            f"The user had a '{d['issue_type']}' issue, sounded '{d['tone']}', and marked urgency as "
            f"'{d['urgency']}'.\nWrite an empathetic, helpful resolution message."
        )
        return {"response": model.invoke(prompt).content}

    graph = StateGraph(ReviewState)
    graph.add_node("find_sentiment", find_sentiment)
    graph.add_node("positive_response", positive_response)
    graph.add_node("run_diagnosis", run_diagnosis)
    graph.add_node("negative_response", negative_response)
    graph.add_edge(START, "find_sentiment")
    graph.add_conditional_edges("find_sentiment", check_sentiment)
    graph.add_edge("positive_response", END)
    graph.add_edge("run_diagnosis", "negative_response")
    graph.add_edge("negative_response", END)
    return graph.compile()
