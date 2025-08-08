"""
Session state management utilities for the learning system.
Contains functions for initializing and managing session variables across phases.
"""

import streamlit as st
from datetime import datetime
from sentence_transformers import SentenceTransformer


def initialize_session_variables():
    """Initialize session state variables needed for the learning phase."""
    
    # Core session variables (if not already initialized)
    if 'embed_model' not in st.session_state:
        try:
            # Try to load the model with progress indicator for Streamlit Cloud
            with st.spinner("Loading AI models (first time may take a moment)..."):
                st.session_state.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            st.warning(f"Could not load embedding model: {e}. Some features may be limited.")
            st.session_state.embed_model = None
    
    if 'history' not in st.session_state:
        st.session_state.history = []
    
    if 'turn' not in st.session_state:
        st.session_state.turn = 0
    
    if 'last_feedback_summary' not in st.session_state:
        st.session_state.last_feedback_summary = ""
    
    if 'total_prompt_tokens' not in st.session_state:
        st.session_state.total_prompt_tokens = 0
    
    if 'total_completion_tokens' not in st.session_state:
        st.session_state.total_completion_tokens = 0
    
    if 'session_start_time' not in st.session_state:
        st.session_state.session_start_time = datetime.now()
    
    # Learning phase specific variables
    if 'learning_messages' not in st.session_state:
        st.session_state.learning_messages = []
    
    if 'conversation_started' not in st.session_state:
        st.session_state.conversation_started = False
    
    if 'conversation_id' not in st.session_state:
        concept = st.session_state.get('current_concept', 'unknown')
        st.session_state.conversation_id = f"{concept}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Initialize decision engines with persistence
    if 'learning_decision_engine' not in st.session_state:
        try:
            from decision_engine import DecisionEngine, DecisionCategory
            embed_model = st.session_state.get('embed_model')
            if embed_model:
                st.session_state.learning_decision_engine = DecisionEngine(
                    embedding_model=embed_model,
                    context_dim=11,
                    algorithm_type="LinUCB"
                )
                # Load persisted state if user is authenticated
                if st.session_state.get('authenticated') and st.session_state.get('username'):
                    try:
                        from shared_database import UserDatabase
                        db = UserDatabase()
                        subject = st.session_state.get('current_subject', 'General')
                        concept = st.session_state.get('current_concept', '')
                        if concept:
                            st.session_state.learning_engine_loaded = st.session_state.learning_decision_engine.load_algorithm_state_from_db(
                                db, st.session_state.username, subject, concept, DecisionCategory.TEACHER_AI_DECISION
                            )
                    except Exception as e:
                        st.warning(f"Could not load persisted decision engine state: {e}")
            else:
                st.session_state.learning_decision_engine = None
        except Exception as e:
            st.warning(f"Could not initialize decision engine: {e}")
            st.session_state.learning_decision_engine = None
    
    # Assessment decision engine
    if 'assessment_decision_engine' not in st.session_state:
        try:
            from decision_engine import DecisionEngine, DecisionCategory
            embed_model = st.session_state.get('embed_model')
            if embed_model:
                st.session_state.assessment_decision_engine = DecisionEngine(
                    embedding_model=embed_model,
                    context_dim=11,
                    algorithm_type="LinUCB"
                )
                # Load persisted state if user is authenticated
                if st.session_state.get('authenticated') and st.session_state.get('username'):
                    try:
                        from shared_database import UserDatabase
                        db = UserDatabase()
                        subject = st.session_state.get('current_subject', 'General')
                        concept = st.session_state.get('current_concept', '')
                        if concept:
                            st.session_state.assessment_engine_loaded = st.session_state.assessment_decision_engine.load_algorithm_state_from_db(
                                db, st.session_state.username, subject, concept, DecisionCategory.ASSESSMENT_TYPE
                            )
                    except Exception as e:
                        st.warning(f"Could not load persisted assessment engine state: {e}")
            else:
                st.session_state.assessment_decision_engine = None
        except Exception as e:
            st.warning(f"Could not initialize assessment decision engine: {e}")
            st.session_state.assessment_decision_engine = None
    
    # Learning decisions history
    if 'learning_decisions' not in st.session_state:
        st.session_state.learning_decisions = []
    
    # Learning strategy tracking
    if 'learning_strategy' not in st.session_state:
        st.session_state.learning_strategy = 'unknown'
    
    # Current focus subtopic tracking
    if 'current_focus_subtopic' not in st.session_state:
        st.session_state.current_focus_subtopic = ''


def reset_learning_session():
    """Reset learning-specific session variables for a new learning session."""
    if 'learning_messages' in st.session_state:
        del st.session_state.learning_messages
    
    if 'conversation_started' in st.session_state:
        del st.session_state.conversation_started
    
    if 'conversation_id' in st.session_state:
        del st.session_state.conversation_id
    
    # Reset token counters for new session
    st.session_state.total_prompt_tokens = 0
    st.session_state.total_completion_tokens = 0
    st.session_state.session_start_time = datetime.now()


def get_session_stats():
    """Get current session statistics."""
    return {
        'total_prompt_tokens': st.session_state.get('total_prompt_tokens', 0),
        'total_completion_tokens': st.session_state.get('total_completion_tokens', 0),
        'session_duration': (datetime.now() - st.session_state.get('session_start_time', datetime.now())).total_seconds() / 60,
        'messages_count': len(st.session_state.get('learning_messages', [])),
        'conversation_started': st.session_state.get('conversation_started', False)
    }


def initialize_assessment_session():
    """Initialize session state variables needed for the assessment phase."""
    if 'assessment_messages' not in st.session_state:
        st.session_state.assessment_messages = []
    
    if 'assessment_started' not in st.session_state:
        st.session_state.assessment_started = False


def initialize_final_report_session():
    """Initialize session state variables needed for the final report phase."""
    if 'final_score' not in st.session_state:
        st.session_state.final_score = 0
    
    if 'final_feedback' not in st.session_state:
        st.session_state.final_feedback = ""


def cleanup_phase_sessions():
    """Clean up session variables when moving between major phases."""
    phase_variables = [
        'learning_messages', 'conversation_started', 'conversation_id',
        'assessment_messages', 'assessment_started',
        'final_score', 'final_feedback'
    ]
    
    for var in phase_variables:
        if var in st.session_state:
            del st.session_state[var]