"""
Concept Selection Phase Module
Main orchestration for concept selection including curated topics and material uploads.
"""

import streamlit as st
from typing import Optional, Dict, Any
from pages.utils.logging_config import get_phase_logger
from pages.phases.concept_categories import get_concept_categories, get_subject_names, get_topics_for_subject
# Temporarily commented out material upload functionality
# from pages.phases.material_upload import handle_material_upload

def execute_concept_selection_phase() -> Optional[str]:
    """
    Execute the concept selection phase.
    
    Returns:
        Optional[str]: Next state name ('LEARNING_PHASE' if concept selected, None otherwise)
    """
    logger = get_phase_logger('concept_selection')
    logger.info("Entering concept selection phase")
    
    try:
        st.header("1. Choose a Concept to Learn")
        
        # Initialize session state for concept materials
        if 'concept_materials' not in st.session_state:
            st.session_state.concept_materials = {
                'uploaded_files': [],
                'web_links': [],
                'selected_concept': None
            }
        
        # Temporarily removed material upload tabs - showing only curated concepts
        # Original tabs: tab1, tab2 = st.tabs(["📚 Curated Concepts", "📁 Upload Materials"])
        
        # Curated concepts section (was previously tab1)
        logger.info("Displaying curated concepts")
        st.subheader("Select from Curated Learning Topics")
        
        # Get concept categories
        concept_categories = get_concept_categories()
        
        # Display concept selection
        selected_category = st.selectbox("Choose a subject area:", get_subject_names())
        
        if selected_category:
            logger.info(f"User selected category: {selected_category}")
            topics = get_topics_for_subject(selected_category)
            
            selected_concept = st.selectbox(
                f"Select a {selected_category} topic:",
                topics
            )
            
            if selected_concept:
                st.session_state.concept_materials['selected_concept'] = selected_concept
                # Track current subject for persistence across phases
                st.session_state.current_subject = selected_category
                st.success(f"✅ Selected: {selected_concept}")
                logger.info(f"User selected concept: {selected_concept}")
        
        # Temporarily commented out material upload tab
        # with tab2:
        #     logger.info("Displaying material upload tab")
        #     uploaded_files = handle_material_upload()
        #     
        #     if uploaded_files:
        #         st.session_state.concept_materials['uploaded_files'] = uploaded_files
        
        # Start learning button
        if st.session_state.concept_materials['selected_concept']:
            if st.button("🚀 Start Learning Session", type="primary"):
                # Set the current concept
                st.session_state.current_concept = st.session_state.concept_materials['selected_concept']
                # Ensure current subject is set
                if 'current_subject' not in st.session_state and selected_category:
                    st.session_state.current_subject = selected_category
                
                logger.info(f"User clicked 'Start Learning Session' - transitioning to learning phase with concept: {st.session_state.current_concept}")
                return 'LEARNING_PHASE'
        
        logger.info("Concept selection phase completed - waiting for user action")
        return None
        
    except Exception as e:
        logger.error(f"Error in concept selection phase: {e}")
        st.error("An error occurred in the concept selection phase. Please refresh the page.")
        return None 