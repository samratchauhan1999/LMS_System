import os
import json
from typing import List, Dict, Optional, Any
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_groq import ChatGroq

# Import your existing logic
from graph import create_lms_graph, initialize_state

# Load environment variables
load_dotenv()

app = FastAPI(
    title="LearnMatrix LMS API",
    description="Backend API for the Agentic Academic Learning Engine",
    version="1.0.0"
)

# Initialize the LLM and Graph
# We initialize it at the module level so it's ready when the server starts
try:
    llm = ChatGroq(
        model="llama-3.3-70b-versatile", 
        temperature=0.5, 
        api_key=os.getenv("GROQ_API_KEY")
    )
    lms_app = create_lms_graph(llm)
except Exception as e:
    print(f"Error initializing LMS Graph: {e}")
    # We'll handle this in the routes if needed, but usually, this should fail early

# --- Models ---

class StartRequest(BaseModel):
    topic: str
    session_id: Optional[str] = None

class ChatRequest(BaseModel):
    session_id: str
    user_input: str

class SessionStatus(BaseModel):
    topic: str
    current_agent: str
    current_chunk_id: str
    completed_chunks: List[str]
    remaining_subtopics: List[str]
    estimated_level: str
    mastery_scores: Dict[str, float]

class InteractionResponse(BaseModel):
    session_id: str
    messages: List[Dict[str, str]]
    status: SessionStatus

# --- Endpoints ---

@app.get("/")
async def root():
    return {"message": "Welcome to LearnMatrix LMS API. Use /docs for documentation."}

@app.post("/session/start", response_model=InteractionResponse)
async def start_session(request: StartRequest):
    """
    Initializes a new learning session with a specific topic.
    Returns the initial curriculum and the first agent message.
    """
    session_id = request.session_id or f"sess_{os.urandom(4).hex()}"
    config = {"configurable": {"thread_id": session_id}}
    
    try:
        # Initialize state with the topic
        initial_state = initialize_state(request.topic)
        
        # Run the graph
        messages = []
        for output in lms_app.stream(initial_state, config=config):
            for node_name, updates in output.items():
                if updates.get("agent_response"):
                    messages.append({
                        "role": "agent",
                        "agent": node_name,
                        "content": updates["agent_response"]
                    })
        
        # Get final state for status
        state = lms_app.get_state(config).values
        
        # Mandatory: Clear user_input in memory to avoid loops
        lms_app.update_state(config, {"user_input": None})
        
        return build_response(session_id, messages, state)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to start session: {str(e)}")

@app.post("/session/chat", response_model=InteractionResponse)
async def chat(request: ChatRequest):
    """
    Handles user interaction within an existing session.
    Returns the agent's feedback and next steps.
    """
    config = {"configurable": {"thread_id": request.session_id}}
    
    # Check if session exists (state is not empty)
    current_state = lms_app.get_state(config).values
    if not current_state:
        raise HTTPException(status_code=404, detail="Session not found. Please start a new session first.")
    
    try:
        messages = []
        # Run the graph with new user input
        # Note: We pass only the delta "user_input"
        for output in lms_app.stream({"user_input": request.user_input}, config=config):
            for node_name, updates in output.items():
                if updates.get("agent_response"):
                    messages.append({
                        "role": "agent",
                        "agent": node_name,
                        "content": updates["agent_response"]
                    })
        
        # Sync final state
        state = lms_app.get_state(config).values
        
        # Mandatory: Clear user_input in memory
        lms_app.update_state(config, {"user_input": None})
        
        return build_response(request.session_id, messages, state)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during interaction: {str(e)}")

@app.get("/session/{session_id}/status", response_model=SessionStatus)
async def get_status(session_id: str):
    """Retrieves the current progress and state of a session."""
    config = {"configurable": {"thread_id": session_id}}
    state = lms_app.get_state(config).values
    
    if not state:
        raise HTTPException(status_code=404, detail="Session not found.")
    
    return build_status(state)

# --- Helpers ---

def build_status(state: Dict[str, Any]) -> SessionStatus:
    subtopics = state.get("subtopics", [])
    completed = state.get("completed_chunks", [])
    remaining = [s for s in subtopics if s not in completed]
    
    return SessionStatus(
        topic=state.get("topic", ""),
        current_agent=state.get("current_agent", "unknown"),
        current_chunk_id=state.get("current_chunk_id", ""),
        completed_chunks=completed,
        remaining_subtopics=remaining,
        estimated_level=state.get("estimated_level", "beginner"),
        mastery_scores=state.get("mastery_scores", {})
    )

def build_response(session_id: str, messages: List[Dict], state: Dict[str, Any]) -> InteractionResponse:
    return InteractionResponse(
        session_id=session_id,
        messages=messages,
        status=build_status(state)
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
