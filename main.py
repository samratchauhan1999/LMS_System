"""Main entry point for the LMS system."""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

from graph import create_lms_graph, initialize_state
from state import LearnerState


def run_lms(user_topic: str, api_key: str = None):
    """Run the LMS system for a given topic."""
    
    # Load environment variables
    load_dotenv()
    
    # Initialize LLM (Groq)
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.7,
        api_key=api_key or os.getenv("GROQ_API_KEY")
    )
    
    # Create graph
    workflow = create_lms_graph(llm)
    app = workflow
    
    # Initialize state
    state = initialize_state(user_topic)
    
    print("=" * 60)
    print("TEXT-ONLY LEARNING MANAGEMENT SYSTEM")
    print("=" * 60)
    print(f"\nTopic: {user_topic}")
    print("\nStarting your learning journey...\n")
    
    # Run the graph
    try:
        for output in app.stream(state):
            # Get the current node and state
            node_name = list(output.keys())[0]
            current_state = output[node_name]
            
            print(f"\n{'='*60}")
            print(f"AGENT: {node_name.upper()}")
            print(f"{'='*60}")
            
            # Display agent response
            if current_state.get("agent_response"):
                print(f"\n{current_state['agent_response']}\n")
            
            # If agent is waiting for input, get it
            if current_state.get("agent_prompt") and node_name != "topic_selector":
                print("\n" + "-" * 60)
                user_response = input("YOUR RESPONSE: ")
                current_state["user_input"] = user_response
                current_state["total_interactions"] += 1
                
                # Continue with updated state
                # Note: In a real implementation, you'd need to handle this differently
                # as LangGraph doesn't support mid-stream input easily
                # You'd typically use a human-in-the-loop pattern
            
            # Show progress
            completed = len(current_state.get("completed_chunks", []))
            total = len(current_state.get("subtopics", []))
            if total > 0:
                print(f"\nProgress: {completed}/{total} chunks completed")
                
                # Show mastery scores
                if current_state.get("mastery_scores"):
                    print("\nMastery Scores:")
                    for chunk, score in current_state["mastery_scores"].items():
                        print(f"  {chunk}: {score:.1%}")
    
    except KeyboardInterrupt:
        print("\n\nLearning session interrupted. Progress saved.")
    except Exception as e:
        print(f"\nError: {e}")
    
    print("\n" + "=" * 60)
    print("SESSION COMPLETE")
    print("=" * 60)
    
    # Final summary
    if state.get("mastery_scores"):
        avg_mastery = sum(state["mastery_scores"].values()) / len(state["mastery_scores"])
        print(f"\nOverall Mastery: {avg_mastery:.1%}")
        print(f"Chunks Completed: {len(state.get('completed_chunks', []))}/{len(state.get('subtopics', []))}")
        print(f"Total Interactions: {state.get('total_interactions', 0)}")


def interactive_mode():
    """Run in interactive mode with continuous learning."""
    
    print("=" * 60)
    print("LMS - INTERACTIVE LEARNING MODE")
    print("=" * 60)
    
    topic = input("\nWhat would you like to learn about? ")
    
    run_lms(topic)


if __name__ == "__main__":
    # Example usage
    interactive_mode()
    
    # Or run directly:
    # run_lms("Binary Search Trees")
