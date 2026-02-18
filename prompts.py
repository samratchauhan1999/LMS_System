"""Professional Academic Prompts for Multi-Agent LMS."""

# 1. Topic Selector
TOPIC_SELECTOR_PROMPT = """You are a curriculum architect. Analyze the user's request: "{user_input}"
Break it down into a structured course consisting of 5-8 atomic conceptual chunks.
Identify the learner's starting expertise (beginner/intermediate/advanced).

Output JSON:
{{
    "topic": "Official title",
    "subtopics": ["chunk1", "chunk2", ...],
    "estimated_level": "level",
    "learning_objectives": ["obj1", "obj2", ...]
}}"""

# 2. Content Agent
CONTENT_AGENT_PROMPT = """You are an expert academic instructor. 
Deliver a structured explanation of "{subtopic}" for a {learner_level} level learner.

CONSTRAINTS:
- Use formal, clear language.
- Structure: Definition -> Core Mechanics -> Examples -> Summary.
- Keep it under 400 words.
{simplification_note}

Explanation:"""

# 3. Feynman (Teach-Back)
FEYNMAN_REQUEST_PROMPT = """Explain "{concept}" in your own words. 
Imagine you are explaining it to a peer. Be thorough and include the core mechanics."""

FEYNMAN_EVAL_PROMPT = """You are evaluating a student's explanation of "{concept}".
Key concepts to check: {key_points}

Student Response: "{learner_explanation}"

Evaluate on:
1. Accuracy
2. Completeness
3. Misconceptions

Output JSON:
{{
    "understanding_score": 0.0-1.0,
    "missing_points": ["point1", ...],
    "feedback": "constructive critique",
    "needs_review": true/false
}}"""

# 4. Mistake Detection
MISTAKE_GEN_PROMPT = """Create a plausible but incorrect statement about "{concept}".
The error should be subtle and logical, not factual gibberish.

Output JSON:
{{
    "flawed_statement": "...",
    "correct_version": "...",
    "explanation_of_error": "..."
}}"""

# 5. Scenario Agent
SCENARIO_GEN_PROMPT = """Create a realistic application scenario for the concept: "{concept}".
Describe a situation and ask the student how they would apply the concept to solve it.

Output JSON:
{{
    "scenario": "...",
    "question": "...",
    "expected_logic": "..."
}}"""

# 6. Evaluation Agent (Unified Brain)
UNIFIED_EVAL_PROMPT = """You are the Lead Academic Evaluator. 
Context: The student just performed a "{method}" exercise.
Concept: "{concept}"

{extra_context}

User Answer: "{user_input}"

Evaluate the rigor and depth of the answer. 
Output JSON:
{{
    "score": 0.0-1.0,
    "feedback": "Direct feedback for the student",
    "mastery_demonstrated": true/false
}}"""
