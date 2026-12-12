"""Post writer with a critic: generate, evaluate, and rewrite until approved or out of rounds.

Ported from langgraph-tutorials-main/8_X_post_generator.ipynb. The notebook's loop allowed five
rounds; the hub caps it with `settings.max_post_rounds` (default 3) to bound cost.
"""
from __future__ import annotations

import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from core.config import Settings


class TweetEvaluation(BaseModel):
    evaluation: Literal["approved", "needs_improvement"] = Field(..., description="Final evaluation result.")
    feedback: str = Field(..., description="feedback for the tweet.")


class TweetState(TypedDict, total=False):
    topic: str
    tweet: str
    evaluation: Literal["approved", "needs_improvement"]
    feedback: str
    iteration: int
    max_iteration: int
    tweet_history: Annotated[list[str], operator.add]
    feedback_history: Annotated[list[str], operator.add]


def initial_state(topic: str, settings: Settings) -> dict:
    return {"topic": topic, "iteration": 1, "max_iteration": settings.max_post_rounds}


def build_graph(settings: Settings):
    llm = ChatOpenAI(model=settings.model, api_key=settings.openai_api_key, max_tokens=settings.max_tokens)
    critic = llm.with_structured_output(TweetEvaluation)

    def generate_tweet(state: TweetState):
        messages = [
            SystemMessage(content="You are a funny and clever Twitter/X influencer."),
            HumanMessage(
                content=f"""
Write a short, original, and hilarious tweet on the topic: "{state['topic']}".

Rules:
- Do NOT use question-answer format.
- Max 280 characters.
- Use observational humor, irony, sarcasm, or cultural references.
- Think in meme logic, punchlines, or relatable takes.
- Use simple, day to day english
"""
            ),
        ]
        response = llm.invoke(messages).content
        return {"tweet": response, "tweet_history": [response]}

    def evaluate_tweet(state: TweetState):
        messages = [
            SystemMessage(
                content="You are a ruthless, no-laugh-given Twitter critic. You evaluate tweets based on "
                "humor, originality, virality, and tweet format."
            ),
            HumanMessage(
                content=f"""
Evaluate the following tweet:

Tweet: "{state['tweet']}"

Use the criteria below to evaluate the tweet:

1. Originality - Is this fresh, or have you seen it a hundred times before?
2. Humor - Did it genuinely make you smile, laugh, or chuckle?
3. Punchiness - Is it short, sharp, and scroll-stopping?
4. Virality Potential - Would people retweet or share it?
5. Format - Is it a well-formed tweet (not a setup-punchline joke, not a Q&A joke, and under 280 characters)?

Auto-reject if:
- It's written in question-answer format (e.g., "Why did..." or "What happens when...")
- It exceeds 280 characters
- It reads like a traditional setup-punchline joke
- Dont end with generic, throwaway, or deflating lines that weaken the humor

### Respond ONLY in structured format:
- evaluation: "approved" or "needs_improvement"
- feedback: One paragraph explaining the strengths and weaknesses
"""
            ),
        ]
        out = critic.invoke(messages)
        return {"evaluation": out.evaluation, "feedback": out.feedback, "feedback_history": [out.feedback]}

    def optimize_tweet(state: TweetState):
        messages = [
            SystemMessage(content="You punch up tweets for virality and humor based on given feedback."),
            HumanMessage(
                content=f"""
Improve the tweet based on this feedback:
"{state['feedback']}"

Topic: "{state['topic']}"
Original Tweet:
{state['tweet']}

Re-write it as a short, viral-worthy tweet. Avoid Q&A style and stay under 280 characters.
"""
            ),
        ]
        response = llm.invoke(messages).content
        return {"tweet": response, "iteration": state["iteration"] + 1, "tweet_history": [response]}

    def route_evaluation(state: TweetState):
        if state["evaluation"] == "approved" or state["iteration"] >= state["max_iteration"]:
            return "approved"
        return "needs_improvement"

    graph = StateGraph(TweetState)
    graph.add_node("generate", generate_tweet)
    graph.add_node("evaluate", evaluate_tweet)
    graph.add_node("optimize", optimize_tweet)
    graph.add_edge(START, "generate")
    graph.add_edge("generate", "evaluate")
    graph.add_conditional_edges("evaluate", route_evaluation, {"approved": END, "needs_improvement": "optimize"})
    graph.add_edge("optimize", "evaluate")
    return graph.compile()
