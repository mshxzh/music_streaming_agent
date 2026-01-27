"""
Main graph construction for the music agent system.

This module creates and configures the LangGraph workflow.
"""

from __future__ import annotations
import warnings
import os
import json
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables FIRST, before any other imports that depend on them
load_dotenv()
os.environ["TRULENS_OTEL_TRACING"] = "1"

from typing import Literal
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_core.messages import HumanMessage
from langgraph.graph import START, StateGraph, END
from langgraph.types import Command
from langchain.agents import create_agent
from langchain_community.agent_toolkits import create_sql_agent
from trulens.otel.semconv.trace import SpanAttributes
from trulens.core.otel.instrument import instrument

from .state import State, MAX_REPLANS
from .prompts import plan_prompt, executor_prompt, agent_system_prompt
from .tools.database import get_sql_database
from .tools.lyrics import search_lyrics
from .tools.charts import python_repl_tool

# Suppress warnings
warnings.filterwarnings("ignore", message=r"Valid config keys have changed in V2", category=UserWarning)
warnings.filterwarnings("ignore", message=r"WARNING! response_format is not default parameter", category=UserWarning)
warnings.filterwarnings("ignore", message=r"pkg_resources is deprecated as an API.*", category=UserWarning, module=r"^munch$")

# Initialize database and LLMs
db = get_sql_database()
llm = ChatOpenAI(model="gpt-4o")
llm_sql = ChatOpenAI(model="gpt-4o", temperature=0)
reasoning_llm = ChatOpenAI(
    model="o3",
    model_kwargs={"response_format": {"type": "json_object"}},
)

# ============================================================================
# Planner Node
# ============================================================================

def planner_node(state: State) -> Command[Literal['executor']]:
    """Runs the planning LLM and stores the resulting plan in state."""
    llm_reply = reasoning_llm.invoke([plan_prompt(state)])

    try:
        content_str = llm_reply.content if isinstance(llm_reply.content, str) else str(llm_reply.content)
        parsed_plan = json.loads(content_str)
    except json.JSONDecodeError:
        raise ValueError(f"Planner returned invalid JSON:\n{llm_reply.content}")

    replan = state.get("replan_flag", False)
    updated_plan: dict = parsed_plan

    return Command(
        update={
            "plan": updated_plan,
            "messages": [HumanMessage(
                content=llm_reply.content,
                name="replan" if replan else "initial_plan"
            )],
            "user_query": state.get("user_query", state["messages"][0].content),
            "current_step": 1 if not replan else state["current_step"],
            "replan_flag": state.get("replan_flag", False),
            "last_reason": "",
            "enabled_agents": state.get("enabled_agents"),
        },
        goto="executor",
    )


# ============================================================================
# Executor Node
# ============================================================================

def executor_node(
    state: State,
) -> Command[Literal["sql_analyst", "lyrics_rag", "web_researcher", "chart_generator", "synthesizer", "planner"]]:
    plan: dict = state.get("plan", {})
    step: int = state.get("current_step", 1)

    # If we *just* replanned, run the planned agent once before reconsidering.
    if state.get("replan_flag"):
        planned_agent = plan.get(str(step), {}).get("agent")
        return Command(
            update={
                "replan_flag": False,
                "current_step": step + 1,
            },
            goto=planned_agent,
        )

    # Build prompt & call LLM
    llm_reply = reasoning_llm.invoke([executor_prompt(state)])
    try:
        content_str = llm_reply.content if isinstance(llm_reply.content, str) else str(llm_reply.content)
        parsed = json.loads(content_str)
        replan: bool = parsed["replan"]
        goto: str = parsed["goto"]
        reason: str = parsed["reason"]
        query: str = parsed["query"]
    except Exception as exc:
        raise ValueError(f"Invalid executor JSON:\n{llm_reply.content}") from exc

    updates: dict = {
        "messages": [HumanMessage(content=llm_reply.content, name="executor")],
        "last_reason": reason,
        "agent_query": query,
    }

    # Replan accounting
    replans: dict = state.get("replan_attempts", {}) or {}
    step_replans = replans.get(step, 0)

    # Replan decision
    if replan:
        if step_replans < MAX_REPLANS:
            replans[step] = step_replans + 1
            updates.update({
                "replan_attempts": replans,
                "replan_flag": True,
                "current_step": step,
            })
            return Command(update=updates, goto="planner")
        else:
            next_agent = plan.get(str(step + 1), {}).get("agent", "synthesizer")
            updates["current_step"] = step + 1
            return Command(update=updates, goto=next_agent)

    # Happy path: run chosen agent
    planned_agent = plan.get(str(step), {}).get("agent")
    updates["current_step"] = step + 1 if goto == planned_agent else step
    updates["replan_flag"] = False
    return Command(update=updates, goto=goto)


# ============================================================================
# SQL Analyst Agent
# ============================================================================

sql_agent = create_sql_agent(
    llm=llm_sql,
    db=db,
    agent_type="openai-tools",
    verbose=True,
    agent_executor_kwargs={"handle_parsing_errors": True},
)

@instrument(
    span_type=SpanAttributes.SpanType.RETRIEVAL,
    attributes=lambda ret, exception, *args, **kwargs: {
        SpanAttributes.RETRIEVAL.QUERY_TEXT: args[0].get("agent_query") if args[0].get("agent_query") else None,
        SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS: [
            ret.update["messages"][-1].content
        ] if hasattr(ret, "update") else "No tool call",
    },
)
def sql_analyst_node(state: State) -> Command[Literal["executor"]]:
    """Execute SQL queries on music database."""
    agent_query = state.get("agent_query", state.get("user_query", ""))
    try:
        result = sql_agent.invoke({"input": agent_query})
        result_content = result.get("output", str(result))
    except Exception as e:
        result_content = f"SQL query error: {str(e)}"
    
    return Command(
        update={"messages": [HumanMessage(content=result_content, name="sql_analyst")]},
        goto="executor",
    )


# ============================================================================
# Lyrics RAG Agent
# ============================================================================

lyrics_rag_agent = create_agent(
    llm,
    tools=[search_lyrics],
    system_prompt=agent_system_prompt("""
        You are a Lyrics RAG specialist. You search song lyrics semantically to find tracks 
        matching themes, emotions, or topics.
        When you find matching songs, provide:
        1. List of matching tracks with artist names
        2. Brief explanation of why each track matches the query
        3. Relevant lyric excerpts that support the match
        Be concise and focus on the most relevant matches.
    """),
)

@instrument(
    span_type=SpanAttributes.SpanType.RETRIEVAL,
    attributes=lambda ret, exception, *args, **kwargs: {
        SpanAttributes.RETRIEVAL.QUERY_TEXT: args[0].get("agent_query") if args[0].get("agent_query") else None,
        SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS: [
            ret.update["messages"][-1].content
        ] if hasattr(ret, "update") else "No tool call",
    },
)
def lyrics_rag_node(state: State) -> Command[Literal["executor"]]:
    """Search lyrics semantically."""
    agent_query = state.get("agent_query", state.get("user_query", ""))
    result = lyrics_rag_agent.invoke({"messages": agent_query})
    
    result["messages"][-1] = HumanMessage(
        content=result["messages"][-1].content,
        name="lyrics_rag"
    )
    return Command(
        update={"messages": result["messages"]},
        goto="executor",
    )


# ============================================================================
# Web Research Agent
# ============================================================================

tavily_tool = TavilySearch(max_results=5)

web_search_agent = create_agent(
    llm,
    tools=[tavily_tool],
    system_prompt=agent_system_prompt("""
        You are the Researcher. You can ONLY perform research by using the provided search tool (tavily_tool). 
        When you have found the necessary information, end your output.  
        Do NOT attempt to take further actions.
    """),
)

@instrument(
    span_type=SpanAttributes.SpanType.RETRIEVAL,
    attributes=lambda ret, exception, *args, **kwargs: {
        SpanAttributes.RETRIEVAL.QUERY_TEXT: args[0].get("agent_query") if args[0].get("agent_query") else None,
        SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS: [
            ret.update["messages"][-1].content
        ] if hasattr(ret, "update") else "No tool call",
    },
)
def web_research_node(state: State) -> Command[Literal["executor"]]:
    agent_query = state.get("agent_query")
    result = web_search_agent.invoke({"messages": agent_query})
    result["messages"][-1] = HumanMessage(
        content=result["messages"][-1].content, name="web_researcher"
    )
    return Command(
        update={"messages": result["messages"]},
        goto="executor",
    )


# ============================================================================
# Chart Generator Agent
# ============================================================================

chart_agent = create_agent(
    llm,
    tools=[python_repl_tool],
    system_prompt=agent_system_prompt(
        "You can only generate charts. You are working with a researcher colleague. Print the chart first. Then, save the chart to a file in the current working directory and provide the path to the chart_summarizer."
    ),
)

def chart_node(state: State) -> Command[Literal["chart_summarizer"]]:
    result = chart_agent.invoke(state)
    result["messages"][-1] = HumanMessage(
        content=result["messages"][-1].content, name="chart_generator"
    )
    return Command(
        update={"messages": result["messages"]},
        goto="chart_summarizer",
    )


# ============================================================================
# Chart Summary Agent
# ============================================================================

chart_summary_agent = create_agent(
    llm,
    tools=[],
    system_prompt=agent_system_prompt(
        "You can only summarize the chart that was generated by the chart generator to answer the user's question. You are working with a researcher colleague and a chart generator colleague. "
        + "Your task is to generate a standalone, concise summary for the provided chart image saved at a local PATH, where the PATH should be and only be provided by your chart generator colleague. The summary should be no more than 3 sentences and should not mention the chart itself."
    ),
)

def chart_summary_node(state: State) -> Command[Literal[END]]:
    result = chart_summary_agent.invoke(state)
    print(f"Chart summarizer answer: {result['messages'][-1].content}")
    result["messages"][-1] = HumanMessage(
        content=result["messages"][-1].content, name="chart_summarizer"
    )
    return Command(
        update={
            "messages": result["messages"],
            "final_answer": result["messages"][-1].content,
        },
        goto=END,
    )


# ============================================================================
# Synthesizer Agent
# ============================================================================

def synthesizer_node(state: State) -> Command[Literal[END]]:
    """Creates a concise, human-readable summary of the entire interaction."""
    relevant_msgs = [
        m.content for m in state.get("messages", [])
        if getattr(m, "name", None) in ("sql_analyst", "lyrics_rag", "web_researcher", "chart_generator", "chart_summarizer")
    ]

    user_question = state.get("user_query", state.get("messages", [{}])[0].content if state.get("messages") else "")

    synthesis_instructions = (
        "You are the Synthesizer. Use the context below to directly answer the user's question. "
        "Perform any lightweight calculations, comparisons, or inferences required. "
        "Do not invent facts not supported by the context. If data is missing, say what's missing and, if helpful, "
        "offer a clearly labeled best-effort estimate with assumptions.\n\n"
        "Produce a concise response that fully answers the question, with the following guidance:\n"
        "- Start with the direct answer (one short paragraph or a tight bullet list).\n"
        "- Include key figures from any 'Results:' tables (e.g., totals, top items).\n"
        "- If any message contains citations, include them as a brief 'Citations: [...]' line.\n"
        "- Keep the output crisp; avoid meta commentary or tool instructions."
    )

    summary_prompt = [
        HumanMessage(content=(
            f"User question: {user_question}\n\n"
            f"{synthesis_instructions}\n\n"
            f"Context:\n\n" + "\n\n---\n\n".join(relevant_msgs)
        ))
    ]
    llm_reply = llm.invoke(summary_prompt)

    reply_content = llm_reply.content
    if isinstance(reply_content, list):
        reply_text = "".join([c if isinstance(c, str) else str(c) for c in reply_content])
    else:
        reply_text = str(reply_content)
    answer = reply_text.strip()
    print(f"Synthesizer answer: {answer}")

    return Command(
        update={
            "final_answer": answer,
            "messages": [HumanMessage(content=answer, name="synthesizer")],
        },
        goto=END,
    )


# ============================================================================
# Graph Construction
# ============================================================================

def create_music_agent_graph():
    """Create and return the compiled music agent graph."""
    workflow = StateGraph(State)
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("sql_analyst", sql_analyst_node)
    workflow.add_node("lyrics_rag", lyrics_rag_node)
    workflow.add_node("web_researcher", web_research_node)
    workflow.add_node("chart_generator", chart_node)
    workflow.add_node("chart_summarizer", chart_summary_node)
    workflow.add_node("synthesizer", synthesizer_node)
    
    workflow.add_edge(START, "planner")
    
    return workflow.compile()

