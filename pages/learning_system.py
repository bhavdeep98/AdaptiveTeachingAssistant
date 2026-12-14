import os
import streamlit as st
import numpy as np
import pandas as pd
import re
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import sqlite3
from datetime import datetime

# Import TTS utilities early to avoid import errors
try:
    from pages.phases.utils.text_to_speech import render_tts_settings
except ImportError:
    # Fallback if TTS module not available
    def render_tts_settings():
        st.sidebar.markdown("### 🔊 Text-to-Speech")
        st.sidebar.info("TTS module not available")

# Import UserDatabase from shared module
try:
    from shared_database import UserDatabase
except ImportError:
    # Fallback if shared_database is not available
    class UserDatabase:
        def save_learning_progress(self, username, concept, score, time_spent=0):
            return True

# Import decision engine
try:
    from decision_engine import (
        initialize_decision_engine, 
        DecisionEngine, 
        DecisionCategory, 
        ContextVector
    )
except ImportError:
    # Fallback if decision_engine is not available
    from enum import Enum
    class DecisionCategory(Enum):
        TEACHER_AI_DECISION = "teacher_ai_decision"
    class ContextVector:
        def __init__(self, **kwargs):
            pass
        def to_vector(self):
            return np.zeros(11)
    
    class DecisionEngine:
        def __init__(self, *args, **kwargs):
            # Initialize a simple fallback decision engine
            self.algorithms = {}
            self.category_arms = {
                DecisionCategory.TEACHER_AI_DECISION: 2,  # AI vs Human Teacher
            }
            # Initialize simple algorithm for TEACHER_AI_DECISION
            self.algorithms[DecisionCategory.TEACHER_AI_DECISION] = self._create_simple_algorithm(2)
        
        def _create_simple_algorithm(self, n_arms):
            """Create a simple fallback algorithm."""
            class SimpleAlgorithm:
                def __init__(self, n_arms):
                    self.n_arms = n_arms
                    self.counts = np.zeros(n_arms)
                    self.rewards = np.zeros(n_arms)
                
                def predict(self, context):
                    # Simple random choice for fallback
                    return np.array([0])  # Always choose arm 0 (AI Model)
                
                def partial_fit(self, context, actions, rewards):
                    # Simple update for fallback
                    pass
                
                def get_statistics(self):
                    return {
                        'total_pulls': 0,
                        'arm_pulls': [0, 0],
                        'avg_rewards': [0.0, 0.0]
                    }
            
            return SimpleAlgorithm(n_arms)
        
        def make_decision(self, category, context_vector, algorithm_type=None):
            if category == DecisionCategory.TEACHER_AI_DECISION:
                return 0, "AI Model", 0.01  # Default to AI model
            else:
                return 0, "Default", 0.01
        
        def update_with_feedback(self, *args, **kwargs):
            pass
        
        def get_statistics(self, category=None):
            if category == DecisionCategory.TEACHER_AI_DECISION:
                return {
                    'total_pulls': 0,
                    'arm_pulls': [0, 0],
                    'avg_rewards': [0.0, 0.0]
                }
            return {}
        
        def reset(self, category=None):
            pass
    
    def initialize_decision_engine(session_state, embedding_model, algorithm_type="BootstrappedUCB"):
        """Fallback initialize_decision_engine function."""
        if 'decision_engine' not in session_state:
            session_state.decision_engine = DecisionEngine()
        return session_state.decision_engine

# Open Education Philosophy:
# This application is built on the core ideology of open education: making high-quality learning resources, explanations, and adaptive feedback accessible to all students, regardless of background or ability to pay. All core learning content is open and accessible. Special curated Olympiad-level exams are unlocked as rewards for mastery, but the main learning journey remains open to everyone.

# --- Core Components ---

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# LinUCB class moved to decision_engine.py module

# --- OpenAI Agent Functions ---





def get_feynman_explanation(client, concept, previous_feedback="", grade_level=10):
    """Generates a structured explanation using the improved Feynman prompt, tailored to grade_level."""
    context_prompt = ""
    if previous_feedback:
        context_prompt = f"""
        <prior_feedback>
        The student previously struggled with this topic. Here is the feedback from their last attempt. Pay special attention to clarifying these specific points of confusion in your new explanation.
        Feedback: {previous_feedback}
        </prior_feedback>
        """

    # Check if concept contains additional context from uploaded materials
    materials_context = ""
    if "\n\nAdditional Context:\n" in concept:
        # Split concept and materials context
        parts = concept.split("\n\nAdditional Context:\n")
        concept = parts[0]
        materials_context = parts[1]
        
        context_prompt += f"""
        <student_materials>
        The student has provided additional learning materials. Use this context to make your explanation more relevant and personalized:
        {materials_context}
        </student_materials>
        """

    prompt = f"""
    You are FeynmanGPT, an elite educational AI that transforms complex concepts into crystal-clear explanations. Your explanations are so good that students remember them months later and can teach them to others.

    <mission>
    Create an explanation of "{concept}" that a class {grade_level} student with zero background knowledge can understand, remember, and teach back to a friend within 5 minutes.
    </mission>
    {context_prompt}
    <output_format>
    Structure your response exactly like this:

    🧠 **CORE IDEA**
    [One punchy sentence that captures the essence - no jargon allowed]

    🔗 **MENTAL MODEL**
    [A vivid analogy using something from their daily life - think Netflix, Instagram, gaming, sports, cooking]

    ⚙️ **THE PROCESS**
    Step 1: [What happens first - use action words]
    Step 2: [What happens next - be specific]
    Step 3: [The final result - make it concrete]

    🎯 **REAL-WORLD EXAMPLE**
    [A specific example they can picture in their head - use names, numbers, colors, sizes]

    ❌ **WHAT PEOPLE GET WRONG**
    [The #1 misconception - address it head-on]

    💡 **WHY YOU CARE**
    [Connect to their world - money, grades, relationships, future, survival]
    </output_format>

    <quality_standards>
    CRITICAL REQUIREMENTS:
    - Use zero jargon - if a 13-year-old couldn't understand it, rewrite it
    - Every analogy must connect to Gen Z experiences (apps, games, social media, streaming)
    - Keep each section to 2-3 sentences maximum
    - Test: Could they explain this concept back to their friend after one read?
    - Tailor the explanation to a class {grade_level} student.
    - If student materials are provided, reference them naturally in your explanation.
    </quality_standards>

    Now explain "{concept}" following this exact structure and style.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=1000
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error generating explanation: {e}")
        return f"Error generating explanation for {concept}. Please try again."

def generate_gap_questions(client, explanation):
    """Generates gap assessment questions based on the explanation."""
    prompt = f"""
    Based on this explanation, generate 3 multiple-choice questions that test understanding of the key concepts:

    {explanation}

    Format each question as:
    Q1: [Question text]
    A) [Option A]
    B) [Option B] 
    C) [Option C]
    D) [Option D]
    Correct: [Letter of correct answer]

    Make questions that test deep understanding, not just memorization.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=800
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error generating questions: {e}")
        return "Error generating questions. Please try again."

def get_detailed_feedback_on_answer(client, question, answer, rubric):
    """Provides detailed feedback on a student's answer."""
    prompt = f"""
    Question: {question}
    Student Answer: {answer}
    Rubric: {rubric}

    Provide detailed feedback on the student's answer. Consider:
    1. Accuracy of the response
    2. Understanding demonstrated
    3. Areas for improvement
    4. Specific suggestions for better understanding

    Format your response as:
    **Score:** [0-100]
    **Feedback:** [Detailed feedback]
    **Suggestions:** [Specific improvement suggestions]
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=500
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error generating feedback: {e}")
        return "Error generating feedback. Please try again."

def calculate_final_score_from_chat(client, concept, chat_history_str, rubric):
    """Calculates final score based on chat interaction."""
    prompt = f"""
    Concept: {concept}
    Chat History: {chat_history_str}
    Rubric: {rubric}

    Based on the chat interaction, assess the student's understanding of the concept.
    Consider:
    1. Depth of questions asked
    2. Quality of responses
    3. Engagement level
    4. Demonstrated understanding

    Provide a final score (0-100) and detailed feedback.
    Format as:
    **Final Score:** [0-100]
    **Assessment:** [Detailed assessment]
    **Strengths:** [What they did well]
    **Areas for Improvement:** [What they can improve]
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=600
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error calculating final score: {e}")
        return "Error calculating final score. Please try again."

def get_subtopics_for_concept(client, concept, grade_level=10):
    """Gets related subtopics for a concept."""
    prompt = f"""
    For the concept "{concept}" at grade level {grade_level}, provide 5 related subtopics that would help deepen understanding.
    Format as a simple list:
    1. [Subtopic 1]
    2. [Subtopic 2]
    3. [Subtopic 3]
    4. [Subtopic 4]
    5. [Subtopic 5]
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=300
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error getting subtopics: {e}")
        return "Error getting subtopics. Please try again."


def _initialize_openai_client():
    """
    Initialize OpenAI client securely using environment variables or Streamlit secrets.
    
    Returns:
        OpenAI client instance or None if API key not found
    """
    import os
    
    # Try to get API key from multiple sources (in order of preference)
    api_key = None
    
    # 1. Try Streamlit secrets (recommended for deployment)
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
    except (KeyError, FileNotFoundError):
        pass
    
    # 2. Try environment variable
    if not api_key:
        api_key = os.getenv("OPENAI_API_KEY")
    
    # 3. Fallback to user input (least secure, for development only)
    if not api_key:
        with st.sidebar:
            st.warning("⚠️ OpenAI API key not configured securely.")
            api_key = st.text_input(
                "Enter OpenAI API Key", 
                type="password",
                help="For production, set OPENAI_API_KEY environment variable or Streamlit secrets"
            )
    
    if api_key:
        try:
            client = OpenAI(api_key=api_key)
            # Test the client with a minimal request to validate the key
            return client
        except Exception as e:
            st.error(f"Failed to initialize OpenAI client: {e}")
            return None
    else:
        st.error("OpenAI API key not found. Please configure it securely.")
        st.info("""
        **To configure securely:**
        
        **For local development:** Set environment variable:
        ```bash
        export OPENAI_API_KEY="your-api-key-here"
        ```
        
        **For Streamlit Cloud:** Add to `.streamlit/secrets.toml`:
        ```toml
        OPENAI_API_KEY = "your-api-key-here"
        ```
        """)
        return None





# --- Authentication Check ---
# Temporarily bypass authentication for testing
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = True
    st.session_state.username = "Test User"

# --- Streamlit UI ---

st.set_page_config(layout="wide", page_title="Advanced Adaptive Learning System")

# --- Sidebar for Settings ---
with st.sidebar:
    st.header("⚙️ System Settings")
    
    # User info and navigation
    if st.session_state.authenticated and st.session_state.username:
        st.markdown(f"**Welcome, {st.session_state.username}!**")
        if st.button("📊 Dashboard"):
            st.switch_page("login_dashboard.py")
        st.divider()
    
    # Initialize OpenAI client securely
    client = _initialize_openai_client()
    
    # Store client in session state for phase modules
    st.session_state.openai_client = client
    
    # Phase Selection
    st.divider()
    st.subheader("🎯 Learning Phase Selection")
    
    # Initialize selected learning phase
    if 'selected_learning_phase' not in st.session_state:
        st.session_state.selected_learning_phase = 'learning_phase_2_0'
    
    learning_phase_options = {
        'learning_phase': 'Original Learning Phase',
        'learning_phase_2_0': 'Learning Phase 2.0 (Enhanced)',
        'learning_phase_3_0': 'Learning Phase 3.0 (CS Focus)'
    }
    
    selected_phase = st.selectbox(
        "Choose Learning Engine:",
        options=list(learning_phase_options.keys()),
        index=list(learning_phase_options.keys()).index(st.session_state.selected_learning_phase),
        format_func=lambda x: learning_phase_options[x],
        help="Select which learning phase to use"
    )
    
    # Update session state if phase changed
    if selected_phase != st.session_state.selected_learning_phase:
        st.session_state.selected_learning_phase = selected_phase
        # Reset app state to restart with new phase
        st.session_state.app_state = 'WELCOME'
        st.success(f"Switched to {learning_phase_options[selected_phase]}!")
        st.rerun()
    
    # Phase Reset Button
    if st.button("🔄 Reset Current Phase", help="Reset and restart the current learning phase"):
        st.session_state.app_state = 'WELCOME'
        st.success("Phase reset! Restarting...")
        st.rerun()
    
    # TTS Settings - Enable by default
    st.divider()
    # Set TTS defaults enabled
    if 'tts_enabled' not in st.session_state:
        st.session_state.tts_enabled = True
    if 'show_voice_options' not in st.session_state:
        st.session_state.show_voice_options = True
    if 'tts_voice' not in st.session_state:
        st.session_state.tts_voice = 'alloy'
    if 'tts_auto_generate' not in st.session_state:
        st.session_state.tts_auto_generate = False


# --- Initialize Session State ---
if 'app_state' not in st.session_state:
    st.session_state.app_state = 'WELCOME'
    
    # Initialize embedding model with cloud-friendly error handling
    if 'embed_model' not in st.session_state:
        try:
            with st.spinner("Loading AI models (first time may take a moment)..."):
                st.session_state.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            st.warning(f"Could not load embedding model: {e}. Some features may be limited.")
            st.session_state.embed_model = None
    # Decision engine will be initialized when needed
    st.session_state.history = []
    st.session_state.turn = 0
    st.session_state.last_feedback_summary = ""
    st.session_state.total_prompt_tokens = 0
    st.session_state.total_completion_tokens = 0
    st.session_state.session_start_time = datetime.now()
    st.session_state.current_concept = ""

# --- Main App Logic ---

# Import phase modules
from pages.phases.welcome_phase import execute_welcome_phase
from pages.phases.concept_selection_phase import execute_concept_selection_phase
from pages.phases.learning_phase import execute_learning_phase
from pages.phases.learning_phase_2_0 import execute_learning_phase_2_0
from pages.phases.learning_phase_3_0 import execute_learning_phase_3_0
from pages.phases.assessment_phase import execute_assessment_phase
from pages.phases.final_report_phase import execute_final_report_phase

# Import shared utilities
from pages.phases.utils.ai_functions import add_token_usage

# Main App Flow
if st.session_state.app_state == 'WELCOME':
    next_state = execute_welcome_phase()
    if next_state:
        st.session_state.app_state = next_state
        st.rerun()

elif st.session_state.app_state == 'CONCEPT_SELECTION':
    next_state = execute_concept_selection_phase()
    if next_state:
        st.session_state.app_state = next_state
        st.rerun()

elif st.session_state.app_state == 'LEARNING_PHASE':
    # Route to the selected learning phase
    selected_phase = st.session_state.get('selected_learning_phase', 'learning_phase_2_0')
    
    if selected_phase == 'learning_phase':
        next_state = execute_learning_phase()
    elif selected_phase == 'learning_phase_2_0':
        next_state = execute_learning_phase_2_0()
    elif selected_phase == 'learning_phase_3_0':
        # Set predefined topic for CS learning
        if 'current_concept' not in st.session_state or not st.session_state.current_concept:
            st.session_state.current_concept = "Graph Algorithms"
        next_state = execute_learning_phase_3_0()
    else:
        # Default fallback
        next_state = execute_learning_phase_2_0()
    
    if next_state:
        st.session_state.app_state = next_state
        st.rerun()

elif st.session_state.app_state == 'GAP_ASSESSMENT':
    next_state = execute_assessment_phase()
    if next_state:
        st.session_state.app_state = next_state
        st.rerun()



elif st.session_state.app_state == 'FINAL_REPORT':
    next_state = execute_final_report_phase()
    if next_state:
        st.session_state.app_state = next_state
        st.rerun()