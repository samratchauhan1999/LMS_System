import requests
import json
import time

BASE_URL = "http://127.0.0.1:8000"

def test_lms_flow():
    # 1. Start Session
    print("\n--- Starting Session ---")
    topic = "Quantum Entanglement"
    response = requests.post(f"{BASE_URL}/session/start", json={"topic": topic})
    
    if response.status_code != 200:
        print(f"Error starting session: {response.text}")
        return

    data = response.json()
    session_id = data["session_id"]
    print(f"Session ID: {session_id}")
    print(f"Topic: {data['status']['topic']}")
    for msg in data["messages"]:
        print(f"\n{msg['agent'].upper()}: {msg['content']}")

    # 2. Chat (Simulate user response)
    print("\n--- Sending User Response ---")
    user_input = "I'm ready to learn. Explain the basics."
    response = requests.post(
        f"{BASE_URL}/session/chat", 
        json={"session_id": session_id, "user_input": user_input}
    )

    if response.status_code == 200:
        data = response.json()
        for msg in data["messages"]:
            print(f"\n{msg['agent'].upper()}: {msg['content']}")
        
        print(f"\nProgress: {len(data['status']['completed_chunks'])}/{len(data['status']['remaining_subtopics']) + len(data['status']['completed_chunks'])}")
    else:
        print(f"Error in chat: {response.text}")

if __name__ == "__main__":
    print("Ensure the FastAPI server is running (python app.py) before running this test.")
    try:
        test_lms_flow()
    except Exception as e:
        print(f"Connection failed: {e}")
