import json
from datetime import datetime
from typing import Dict, Any, List
from langchain_groq import ChatGroq
from state import LearnerState
from prompts import *

class BaseAgent:
    def __init__(self, llm: ChatGroq): self.llm = llm
    def parse_json(self, content: str) -> dict:
        try:
            start, end = content.find('{'), content.rfind('}') + 1
            return json.loads(content[start:end]) if start != -1 else json.loads(content)
        except: return {}

class TopicSelectorAgent(BaseAgent):
    def __call__(self, state: LearnerState) -> dict:
        if state.get("subtopics"): return {"current_agent": "topic_selector", "agent_response": None}
        resp = self.llm.invoke(TOPIC_SELECTOR_PROMPT.format(user_input=state["user_input"]))
        data = self.parse_json(resp.content)
        subs = data.get("subtopics", [])
        return {
            "topic": data.get("topic", "Conceptual Topic"), "subtopics": subs,
            "estimated_level": data.get("estimated_level", "beginner"),
            "current_chunk_id": subs[0] if subs else "", "current_agent": "topic_selector",
            "agent_response": f"### 🗺️ Curriculum Established: **{data.get('topic')}**\n\nI've structured a custom curriculum for you. We will work through these topics sequentially using different learning methods to ensure deep retention."
        }

class ContentAgent(BaseAgent):
    def __call__(self, state: LearnerState) -> dict:
        curr_cid = state.get("current_chunk_id")
        
        # Check if we are re-teaching or picking up a new topic
        is_new_topic = curr_cid not in state.get("completed_chunks", [])
        is_reinforcement = state.get("current_content") is not None
        
        if is_reinforcement and not state.get("needs_simplification") and not is_new_topic:
            return {"current_agent": "content", "agent_response": f"Let's explore **{curr_cid}** from a different angle."}
            
        note = "\n\n(Note: Simplifying the context to help clarify the core mechanics.)" if state.get("needs_simplification") else ""
        resp = self.llm.invoke(CONTENT_AGENT_PROMPT.format(
            subtopic=curr_cid, learner_level=state["estimated_level"], simplification_note=note
        ))
        
        return {
            "current_content": resp.content, 
            "agent_response": f"## 📖 Lesson: {curr_cid}\n\n{resp.content}",
            "key_concepts": [curr_cid], 
            "needs_simplification": False, 
            "current_agent": "content"
        }

# --- Shared Learning Methods ---

class FeynmanAgent(BaseAgent):
    def __call__(self, state: LearnerState) -> dict:
        p = FEYNMAN_REQUEST_PROMPT.format(concept=state["current_chunk_id"])
        return {"agent_prompt": p, "agent_response": f"🧠 **Teach-Back Challenge**:\n{p}", "current_agent": "feynman"}

class ExampleBuilderAgent(BaseAgent):
    def __call__(self, state: LearnerState) -> dict:
        p = f"Can you provide a specific, original example of **{state['current_chunk_id']}** in a real-world context? Avoid using examples I already gave."
        return {"agent_prompt": p, "agent_response": f"🛠️ **Application Challenge**:\n{p}", "current_agent": "example_builder"}

class MistakeDetectionAgent(BaseAgent):
    def __call__(self, state: LearnerState) -> dict:
        resp = self.llm.invoke(MISTAKE_GEN_PROMPT.format(concept=state["current_chunk_id"]))
        data = self.parse_json(resp.content)
        p = f"Identify the subtle error in this statement about **{state['current_chunk_id']}**:\n\n> \"{data.get('flawed_statement')}\"\n\n**How would you correct it?**"
        return {"agent_prompt": p, "agent_response": f"🔍 **Error Correction challenge**:\n{p}", "current_agent": "mistake_detection", "_temp_data": data}

class ComparisonAgent(BaseAgent):
    def __call__(self, state: LearnerState) -> dict:
        others = [s for s in state["subtopics"] if s != state["current_chunk_id"]]
        t = others[0] if others else "related concepts"
        p = f"How exactly does **{state['current_chunk_id']}** differentiate from **{t}**? Focus on the core mechanics."
        return {"agent_prompt": p, "agent_response": f"⚖️ **Comparison Challenge**:\n{p}", "current_agent": "comparison"}

class ScenarioAgent(BaseAgent):
    def __call__(self, state: LearnerState) -> dict:
        resp = self.llm.invoke(SCENARIO_GEN_PROMPT.format(concept=state["current_chunk_id"]))
        data = self.parse_json(resp.content)
        p = f"**Scenario**: {data.get('scenario')}\n\n**Question**: {data.get('question')}"
        return {"agent_prompt": p, "agent_response": f"🎭 **Scenario Challenge**:\n{p}", "current_agent": "scenario", "_temp_data": data}

class QuizAgent(BaseAgent):
    def __call__(self, state: LearnerState) -> dict:
        p = f"Let's do a quick knowledge check on **{state['current_chunk_id']}**. Tell me 'Ready' when you want the questions."
        return {"agent_prompt": p, "agent_response": f"📝 **Quick Quiz**:\n{p}", "current_agent": "quiz"}

class SummaryCompressionAgent(BaseAgent):
    def __call__(self, state: LearnerState) -> dict:
        p = f"In exactly one sentence, summarize the most important rule or mechanic of **{state['current_chunk_id']}**."
        return {"agent_prompt": p, "agent_response": f"📉 **Essence Challenge**:\n{p}", "current_agent": "summary_compression"}

# --- Process Control Nodes ---

class EvaluationAgent(BaseAgent):
    def __call__(self, state: LearnerState) -> dict:
        user_in = state.get("user_input")
        if not user_in: return {"current_agent": "evaluation", "agent_response": None}
        
        resp = self.llm.invoke(UNIFIED_EVAL_PROMPT.format(
            method=state["current_agent"], concept=state["current_chunk_id"], 
            extra_context=f"Context: {state.get('_temp_data', {})}", user_input=user_in
        ))
        data = self.parse_json(resp.content)
        score = data.get("score", 0.5)
        cid = state["current_chunk_id"]
        
        # AGGRESSIVE PROGRESSION: Score > 60% is now a Pass for move-on logic
        passed = score >= 0.6
        status = "✅ **Topic Mastered!**" if score >= 0.75 else "📈 **Understanding confirmed, moving to reinforcement.**" if passed else "🔁 **Let's try a different approach.**"
        
        return {
            "performance_history": [{"agent": state["current_agent"], "score": score, "timestamp": datetime.now().isoformat()}],
            "mastery_scores": {**state["mastery_scores"], cid: score},
            "agent_response": f"### 🎓 Feedback\n{data.get('feedback')}\n\n**Assessment: {score*100:.0f}%** | {status}",
            "needs_simplification": score < 0.4,
            "completed_chunks": [cid] if passed and cid not in state["completed_chunks"] else [],
            "user_input": None,
            "method_rotation_index": state["method_rotation_index"] + 1,
            "current_agent": "evaluation"
        }

class ProgressAgent(BaseAgent):
    def __call__(self, state: LearnerState) -> dict:
        done = set(state["completed_chunks"])
        nt = next((s for s in state["subtopics"] if s not in done), None)
        
        if not nt:
            return {"current_agent": "end_session", "agent_response": "# 🏆 Module Complete!\nYou have demonstrated a strong conceptual grasp of the entire curriculum.", "current_content": None}
            
        return {
            "current_chunk_id": nt, 
            "current_agent": "progress", 
            "agent_response": f"➡️ **Moving to Next Topic**: {nt}", 
            "current_content": None # RESET Content for new topic
        }
