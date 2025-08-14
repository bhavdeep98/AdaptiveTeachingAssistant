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
        
        st.info("""
        This application is an intelligent tutoring system designed to optimize your learning experience. It features a smart decision engine that chooses the best way to teach you a concept—either by using a powerful AI agent or by requesting help from a human teacher. It then tests your knowledge, identifies gaps in your understanding, and provides a personalized feedback loop to help you master any topic.
        """)
        
        if st.button("▶️ Start Learning!", type="primary"):
            logger.info("User clicked 'Start Learning' button - transitioning to learning phase")
            return 'LEARNING_PHASE'
        
        logger.info("Welcome phase completed - waiting for user action")
        return None
        
    except Exception as e:
        logger.error(f"Error in welcome phase: {e}")
        st.error("An error occurred in the welcome phase. Please refresh the page.")
        return None 