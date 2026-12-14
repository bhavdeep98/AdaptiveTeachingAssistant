import streamlit as st
from pages.utils.logging_config import get_phase_logger

def execute_welcome_phase():
    """
    Execute the welcome phase of the learning system.
    
    Returns:
        str: Next state name ('CONCEPT_SELECTION' if user clicks start, None otherwise)
    """
    logger = get_phase_logger('welcome')
    logger.info("Entering welcome phase")
    
    try:
        st.title("🚀 Welcome to the Adaptive Learning System")
        st.markdown("### An AI-powered tutor that learns how to teach you best.")
        
        # Show selected learning phase
        selected_phase = st.session_state.get('selected_learning_phase', 'learning_phase_2_0')
        phase_names = {
            'learning_phase': 'Original Learning Phase',
            'learning_phase_2_0': 'Learning Phase 2.0 (Enhanced)',
            'learning_phase_3_0': 'Learning Phase 3.0 (CS Focus)'
        }
        
        st.info(f"""
        **Current Learning Engine:** {phase_names.get(selected_phase, 'Unknown')}
        
        This application is an intelligent tutoring system designed to optimize your learning experience. It features a smart decision engine that chooses the best way to teach you a concept—either by using a powerful AI agent or by requesting help from a human teacher. It then tests your knowledge, identifies gaps in your understanding, and provides a personalized feedback loop to help you master any topic.
        
        You can change the learning phase using the sidebar selector.
        """)
        
        # Dynamic button text based on selected phase
        button_text = "▶️ Start Learning!"
        if selected_phase == 'learning_phase_3_0':
            button_text = "▶️ Start CS Learning (Graph Algorithms)!"
        elif selected_phase == 'learning_phase_2_0':
            button_text = "▶️ Start Enhanced Learning!"
        
        if st.button(button_text, type="primary"):
            logger.info(f"User clicked 'Start Learning' button - transitioning to learning phase ({selected_phase})")
            # Route to concept selection for non-CS phases
            if selected_phase == 'learning_phase_3_0':
                return 'LEARNING_PHASE'
            else:
                return 'CONCEPT_SELECTION'
        
        logger.info("Welcome phase completed - waiting for user action")
        return None
        
    except Exception as e:
        logger.error(f"Error in welcome phase: {e}")
        st.error("An error occurred in the welcome phase. Please refresh the page.")
        return None 