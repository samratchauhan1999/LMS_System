from typing import TypedDict, List, Optional, Dict, Annotated
import operator
from datetime import datetime

class LearnerState(TypedDict):
    """Refined state for a professional TEXT-ONLY LMS."""
    
    # Topic & Curriculum
    topic: str
    subtopics: List[str]
    current_chunk_id: str
    completed_chunks: Annotated[List[str], operator.add]
    learning_objectives: List[str]
    
    # Master & Performance
    estimated_level: str  # beginner/intermediate/advanced
    mastery_scores: Dict[str, float]
    performance_history: Annotated[List[Dict], operator.add]
    
    # Contextual Memory
    current_content: Optional[str]
    key_concepts: List[str]
    recall_schedule: Dict[str, str] # ISO timestamps
    
    # Interaction Logic
    current_agent: str
    method_rotation_index: int
    loop_count: int
    needs_simplification: bool
    
    # Communication
    user_input: Optional[str]
    agent_response: Optional[str]
    agent_prompt: Optional[str]
    
    # Tracking
    total_interactions: int
    session_start: str
