"""State definition for the music agent system."""

from typing import Optional, List, Dict, Any
from langgraph.graph import MessagesState


class State(MessagesState):
    """Custom State class with specific keys for the music agent system."""
    enabled_agents: Optional[List[str]]
    # Current plan only: mapping from step number (as string) to step definition
    plan: Optional[Dict[str, Dict[str, Any]]]
    user_query: Optional[str]
    current_step: int
    replan_flag: Optional[bool]
    last_reason: Optional[str]
    # Replan attempts tracked per step number
    replan_attempts: Optional[Dict[int, int]]
    agent_query: Optional[str]
    final_answer: Optional[str]  # Final synthesized answer


MAX_REPLANS = 2

