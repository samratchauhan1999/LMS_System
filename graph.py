from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import time
from datetime import datetime
from agents import *
from state import LearnerState

# --- Routing Logic ---

def route_from_entry(state: LearnerState) -> str:
    """Entry point: Topic setup if fresh, otherwise evaluation."""
    if not state.get("subtopics"):
        return "topic_selector"
    return "evaluation"

def route_to_method(state: LearnerState) -> str:
    """Cycle through diverse learning methods."""
    methods = [
        "feynman", 
        "example_builder", 
        "mistake_detection", 
        "comparison", 
        "scenario", 
        "quiz", 
        "summary_compression"
    ]
    idx = state.get("method_rotation_index", 0)
    return methods[idx % len(methods)]

def route_after_eval(state: LearnerState) -> str:
    """Decide next step based on mastery."""
    # Safety: If evaluation didn't run properly
    if state.get("current_agent") != "evaluation" or state.get("agent_response") is None:
        return "progress"

    chunk_id = state["current_chunk_id"]
    mastery = state["mastery_scores"].get(chunk_id, 0.0)
    
    # If mastery is high enough, check for next topic
    if mastery >= 0.7:
        return "progress"
    
    # Otherwise, reinforce with a DIFFERENT method on same topic
    return "content_agent"

def route_after_progress(state: LearnerState) -> str:
    """Stop at end of curriculum, else continue teaching."""
    if state["current_agent"] == "end_session":
        return END
    return "content_agent"

# --- Graph Assembly ---

def create_lms_graph(llm):
    workflow = StateGraph(LearnerState)
    
    # 1. Topic/Structure
    workflow.add_node("topic_selector", TopicSelectorAgent(llm))
    
    # 2. Delivery
    workflow.add_node("content_agent", ContentAgent(llm))
    
    # 3. Learning Methods
    workflow.add_node("feynman", FeynmanAgent(llm))
    workflow.add_node("example_builder", ExampleBuilderAgent(llm))
    workflow.add_node("mistake_detection", MistakeDetectionAgent(llm))
    workflow.add_node("comparison", ComparisonAgent(llm))
    workflow.add_node("scenario", ScenarioAgent(llm))
    workflow.add_node("quiz", QuizAgent(llm))
    workflow.add_node("summary_compression", SummaryCompressionAgent(llm))
    
    # 4. Evaluation & Management
    workflow.add_node("evaluation", EvaluationAgent(llm))
    workflow.add_node("progress", ProgressAgent(llm))

    # --- Connections ---
    workflow.set_conditional_entry_point(
        route_from_entry,
        {"topic_selector": "topic_selector", "evaluation": "evaluation"}
    )

    workflow.add_edge("topic_selector", "content_agent")
    workflow.add_conditional_edges("content_agent", route_to_method)
    
    # Every method points towards evaluation, but graph stops (END) to wait for input
    # inside each method. LangGraph resumes from THAT node on next call.
    for m in ["feynman", "example_builder", "mistake_detection", "comparison", "scenario", "quiz", "summary_compression"]:
        workflow.add_edge(m, END) 

    workflow.add_conditional_edges("evaluation", route_after_eval)
    workflow.add_conditional_edges("progress", route_after_progress)

    return workflow.compile(checkpointer=MemorySaver())

def initialize_state(user_input: str) -> LearnerState:
    return {
        "topic": "", "subtopics": [], "current_chunk_id": "", "completed_chunks": [],
        "learning_objectives": [], "estimated_level": "beginner", "mastery_scores": {},
        "performance_history": [], "current_content": None, "key_concepts": [],
        "recall_schedule": {}, "current_agent": "topic_selector", "method_rotation_index": 0,
        "loop_count": 0, "needs_simplification": False, "user_input": user_input,
        "agent_response": None, "agent_prompt": None, "total_interactions": 0,
        "session_start": datetime.now().isoformat(), "session_id": f"sess_{int(time.time())}"
    }
