import streamlit as st
import os
import time
from datetime import datetime
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from groq import Groq
from graph import create_lms_graph, initialize_state

# --- Helpers ---
def transcribe_audio(audio_bytes):
    try:
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        transcription = client.audio.transcriptions.create(
            file=("audio.wav", audio_bytes),
            model="whisper-large-v3",
            response_format="text"
        )
        return transcription
    except Exception as e:
        st.error(f"Transcription error: {e}")
        return None

# --- Page Config ---
st.set_page_config(
    page_title="LearnMatrix LMS",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Premium Look ---
st.markdown("""
<style>
    .main { background-color: #0e1117; }
    .stApp { background: radial-gradient(circle at top right, #1a1c23, #0e1117); }
    
    /* Navigation Branding */
    .brand { font-size: 24px; font-weight: 800; color: #00d4ff; margin-bottom: 20px; }
    
    /* Chat Styling */
    .stChatMessage { border-radius: 15px; padding: 10px; margin-bottom: 5px; border: 1px solid rgba(255,255,255,0.05); }
    [data-testid="stChatMessageAssistant"] { background-color: rgba(0, 212, 255, 0.02) !important; border: 1px solid rgba(0, 212, 255, 0.1); }
    
    /* Sidebar Curriculum */
    .subtopic-item { padding: 12px; border-radius: 10px; margin: 8px 0; background: rgba(255, 255, 255, 0.03); border-left: 4px solid transparent; transition: all 0.3s; }
    .subtopic-item.active { background: rgba(0, 212, 255, 0.08); border-left: 4px solid #00d4ff; }
    .subtopic-item.completed { background: rgba(46, 213, 115, 0.05); border-left: 4px solid #2ed573; color: rgba(255,255,255,0.6); }
    
    /* Metrics */
    .metric-card { background: rgba(255,255,255,0.02); padding: 15px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.05); text-align: center; }
</style>
""", unsafe_allow_html=True)

# --- Session initialization ---
if "state" not in st.session_state: st.session_state.state = None
if "app" not in st.session_state: st.session_state.app = None
if "messages" not in st.session_state: st.session_state.messages = []
if "current_agent" not in st.session_state: st.session_state.current_agent = "Start"

def init_app():
    load_dotenv()
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.5, api_key=os.getenv("GROQ_API_KEY"))
    st.session_state.app = create_lms_graph(llm)

def process_interaction(user_response=None):
    if st.session_state.state is None:
        return

    # Update local interaction count and input
    if user_response:
        st.session_state.state["user_input"] = user_response
        interactions = st.session_state.state.get("total_interactions", 0)
        st.session_state.state["total_interactions"] = interactions + 1
    
    try:
        current_sess_id = st.session_state.state.get("session_id", "default_sess")
        config = {"configurable": {"thread_id": current_sess_id}}
        
        # Branching logic for Graph Input
        # If we haven't drafted a curriculum yet, we need the multi-key initialization state.
        if not st.session_state.state.get("subtopics"):
            graph_input = st.session_state.state
        else:
            # We must pass the new user input at the base level for LangGraph to detect it
            graph_input = {"user_input": user_response}
        
        stop_streaming = False
        # The key to fixed the "stop" issue is clearing the messages array only when it's genuinely a new turn
        for output in st.session_state.app.stream(graph_input, config=config):
            if stop_streaming:
                break
            for node_name, updates in output.items():
                # Logging for debug
                # print(f"DEBUG: Node {node_name} yielding updates: {updates.keys()}")
                
                if updates.get("current_agent"):
                    st.session_state.current_agent = updates["current_agent"]
                
                if updates.get("agent_response"):
                    st.session_state.messages.append({
                        "role": "agent",
                        "agent": node_name,
                        "content": updates["agent_response"]
                    })
                    # st.rerun() # Optional: dynamic update
                
                # If an agent defines a prompt, it means it's waiting for user input
                if updates.get("agent_prompt"):
                    stop_streaming = True
                    break
        
        # Final State Sync
        current_graph_state = st.session_state.app.get_state(config).values
        st.session_state.state = dict(current_graph_state) # Break reference
        st.session_state.current_agent = st.session_state.state.get("current_agent", "unknown")
        
        # MANDATORY: Clear user_input in the global graph memory so it's not re-triggered
        st.session_state.app.update_state(config, {"user_input": None})

    except Exception as e:
        import traceback
        st.error(f"Execution Error: {e}")
        st.code(traceback.format_exc())

# --- Sidebar ---
with st.sidebar:
    st.markdown('<div class="brand">🚀 LearnMatrix</div>', unsafe_allow_html=True)
    
    if st.session_state.state:
        st.markdown(f"### 📍 {st.session_state.state.get('topic', 'LMS Session')}")
        st.markdown("---")
        subtopics = st.session_state.state.get("subtopics", [])
        completed = set(st.session_state.state.get("completed_chunks", []))
        current = st.session_state.state.get("current_chunk_id", "")
        
        for sub in subtopics:
            cls = "subtopic-item"
            icon = "⭕"
            if sub == current: 
                cls += " active"
                icon = "⚡"
            elif sub in completed: 
                cls += " completed"
                icon = "✅"
            st.markdown(f'<div class="{cls}">{icon} {sub}</div>', unsafe_allow_html=True)
        
        st.markdown("---")
        if st.button("🔄 Reset Session", type="secondary"):
            st.session_state.state = None
            st.session_state.messages = []
            st.rerun()
    else:
        st.info("Awaiting curriculum generation...")

# --- Main Page ---
st.title("Academic Learning Engine")

if st.session_state.state is None:
    st.markdown("""
    Welcome to the multi-agent academic environment. 
    Enter a complex conceptual topic to begin your structured course.
    """)
    topic_input = st.text_input("Enter Topic (e.g. 'Neural Networks', 'Game Theory')", placeholder="Enter topic...")
    if st.button("Start Learning Journey", use_container_width=True):
        if topic_input:
            with st.spinner("Initializing Curriculum Architects..."):
                if not st.session_state.app: init_app()
                st.session_state.state = initialize_state(topic_input)
                process_interaction()
                st.rerun()
        else:
            st.warning("Please provide a topic.")
else:
    # Header Metrics
    m_cols = st.columns(3)
    with m_cols[0]:
        t_status = "Teaching" if st.session_state.current_agent in ["content_agent", "topic_selector", "progress"] else "Interactive"
        st.metric("Tutor Status", t_status)
    with m_cols[1]:
        done_cnt = len(st.session_state.state.get("completed_chunks", []))
        total_cnt = len(st.session_state.state.get("subtopics", []))
        st.metric("Progress", f"{done_cnt}/{total_cnt}")
    with m_cols[2]:
        st.metric("Level", st.session_state.state.get("estimated_level", "beginner").title())
    
    st.markdown("---")
    
    # Render Chat History
    for msg in st.session_state.messages:
        role = "assistant" if msg["role"] == "agent" else "user"
        avatar = "🤖" if msg["role"] == "agent" else "👤"
        with st.chat_message(role, avatar=avatar):
            if msg["role"] == "agent":
                st.markdown("**UltraLearn Tutor**")
            st.markdown(msg["content"])
            
    # Conditional Input
    if st.session_state.current_agent != "end_session":
        mode = st.radio("Input Mode", ["Text", "Voice"], horizontal=True, label_visibility="collapsed")
        
        if mode == "Text":
            if user_resp := st.chat_input("Submit your explanation or answer..."):
                st.session_state.messages.append({"role": "user", "content": user_resp})
                with st.spinner("Tutor is evaluating..."): 
                    process_interaction(user_resp)
                st.rerun()
        else:
            audio = st.audio_input("Speak your response")
            if audio and st.button("Submit Voice Response", use_container_width=True):
                with st.spinner("Transcribing..."):
                    transcript = transcribe_audio(audio.getvalue())
                    if transcript:
                        st.session_state.messages.append({"role": "user", "content": f"🎤 {transcript}"})
                        process_interaction(transcript)
                        st.rerun()
    else:
        st.success("Module Completed. You have demonstrated mastery of the curriculum.")
        if st.button("Start New Curriculum"):
            st.session_state.state = None
            st.session_state.messages = []
            st.rerun()
