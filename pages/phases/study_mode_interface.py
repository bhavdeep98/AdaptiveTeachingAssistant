"""
Study Mode Interface for Adaptive Teaching Assistant
==================================================

This module implements a ChatGPT Study Mode equivalent interface following
OpenAI Academy best practices for K-12 education. It provides:

1. Study Mode toolbar with 7 modes (Explain, Quiz, Flashcards, Practice Test, Review, Summarize, Plan)
2. Context-aware mode selection using decision engine
3. Integration with agentic planning workflow
4. Adaptive content delivery based on student vectors and mastery data

Following OpenAI Academy guidelines for Custom GPTs and prompt mastery.
"""

import streamlit as st
import numpy as np
from typing import Dict, Any, List, Optional
from datetime import datetime
import logging

# Import our core systems
from pages.utils.context_builder import ContextBuilder, build_study_mode_context
from pages.phases.utils.agentic_planner import AgenticPlanner, create_study_mode_prompt
from decision_engine import DecisionEngine, DecisionCategory

logger = logging.getLogger(__name__)

class StudyModeInterface:
    """
    Study Mode interface implementing ChatGPT Study Mode patterns with 
    contextual bandits for personalized mode selection.
    """
    
    def __init__(self, db, embedding_model=None):
        self.db = db
        self.embedding_model = embedding_model
        self.context_builder = ContextBuilder()
        self.planner = AgenticPlanner(db, embedding_model)
        
        # Study modes following ChatGPT Study Mode
        self.study_modes = {
            "explain": {
                "name": "📖 Explain",
                "description": "Get clear explanations with examples",
                "icon": "📖",
                "prompt_template": "explain_mode"
            },
            "quiz": {
                "name": "❓ Quiz me",
                "description": "Test your knowledge with questions",
                "icon": "❓",
                "prompt_template": "quiz_mode"
            },
            "flashcards": {
                "name": "🗂️ Flashcards",
                "description": "Review key concepts quickly",
                "icon": "🗂️",
                "prompt_template": "flashcard_mode"
            },
            "practice_test": {
                "name": "📋 Practice test",
                "description": "Take a comprehensive assessment",
                "icon": "📋",
                "prompt_template": "practice_mode"
            },
            "review_mistakes": {
                "name": "🔍 Review mistakes",
                "description": "Learn from errors and misconceptions",
                "icon": "🔍",
                "prompt_template": "review_mode"
            },
            "summarize": {
                "name": "📊 Summarize",
                "description": "Get organized summaries of topics",
                "icon": "📊",
                "prompt_template": "summarize_mode"
            },
            "plan": {
                "name": "🎯 Plan lesson",
                "description": "Create lesson plans (teacher mode)",
                "icon": "🎯",
                "prompt_template": "planning_mode"
            }
        }
        
        # Mode-specific system prompts following OpenAI Academy prompt mastery
        self.mode_prompts = {
            "explain": """You are an expert tutor in explain mode. Provide clear, structured explanations using:
- Visual examples and analogies when helpful
- Step-by-step breakdowns for complex concepts  
- Real-world connections and applications
- Multiple representations (visual, verbal, mathematical)
- Check for understanding with simple questions""",
            
            "quiz": """You are a formative assessment specialist. Create engaging quizzes that:
- Match the student's current mastery level
- Provide immediate, constructive feedback
- Include varied question types (multiple choice, short answer, application)
- Focus on understanding over memorization
- Adapt difficulty based on responses""",
            
            "flashcards": """You are a spaced retrieval expert. Generate flashcards that:
- Focus on key vocabulary and concepts
- Use active recall techniques
- Include visual cues when appropriate
- Progress from recognition to application
- Space reviews based on difficulty""",
            
            "practice_test": """You are an assessment designer. Create comprehensive practice tests that:
- Align with learning objectives
- Include varied difficulty levels
- Provide detailed explanations for answers
- Cover both breadth and depth of knowledge
- Simulate authentic assessment conditions""",
            
            "review_mistakes": """You are an error analysis expert. Help students by:
- Identifying patterns in misconceptions
- Providing targeted remediation
- Using mistake analysis as learning opportunities
- Building confidence through growth mindset language
- Creating personalized improvement plans""",
            
            "summarize": """You are a knowledge organizer. Create summaries that:
- Use hierarchical structure (main ideas → details)
- Include key vocabulary and definitions
- Show relationships between concepts
- Provide visual organization when helpful
- Adapt complexity to student level""",
            
            "plan": """You are an instructional planning specialist. Follow the ASK → WAIT pattern:
- Ask specific questions about learning goals → WAIT
- Inquire about student context and needs → WAIT  
- Generate evidence-based lesson plans
- Provide clear rationale for pedagogical choices
- Include assessment and differentiation strategies"""
        }
    
    def render_study_mode_toolbar(self, current_mode: str = "explain") -> str:
        """
        Render the Study Mode toolbar with intelligent mode suggestions.
        
        Args:
            current_mode: Currently active study mode
            
        Returns:
            Selected mode
        """
        st.markdown("### 🎓 Study Mode")
        
        # Get student context for mode suggestions
        username = st.session_state.get('username', 'student')
        subject = st.session_state.get('current_subject', 'General')
        topic = st.session_state.get('current_concept', 'Learning')
        
        # Load context for intelligent suggestions
        try:
            student_data = self.db.get_student_vector(username) or {}
            mastery_data = self.db.get_mastery(username, subject, topic, "") or {}
            turn_data = {"turn_number": st.session_state.get('conversation_turn', 1),
                        "engagement": st.session_state.get('engagement_level', 0.5)}
            
            # Build context for mode recommendation
            context = build_study_mode_context(current_mode, student_data, mastery_data, turn_data)
            suggested_mode = self._suggest_optimal_mode(context)
            
        except Exception as e:
            logger.warning(f"Could not load context for mode suggestion: {e}")
            suggested_mode = current_mode
        
        # Create mode selection interface
        col1, col2, col3, col4 = st.columns(4)
        
        selected_mode = current_mode
        
        with col1:
            if st.button(self.study_modes["explain"]["name"], 
                        key="explain_mode", 
                        help=self.study_modes["explain"]["description"],
                        type="primary" if current_mode == "explain" else "secondary"):
                selected_mode = "explain"
            
            if st.button(self.study_modes["quiz"]["name"], 
                        key="quiz_mode",
                        help=self.study_modes["quiz"]["description"],
                        type="primary" if current_mode == "quiz" else "secondary"):
                selected_mode = "quiz"
        
        with col2:
            if st.button(self.study_modes["flashcards"]["name"], 
                        key="flashcard_mode",
                        help=self.study_modes["flashcards"]["description"],
                        type="primary" if current_mode == "flashcards" else "secondary"):
                selected_mode = "flashcards"
                
            if st.button(self.study_modes["practice_test"]["name"], 
                        key="practice_mode",
                        help=self.study_modes["practice_test"]["description"],
                        type="primary" if current_mode == "practice_test" else "secondary"):
                selected_mode = "practice_test"
        
        with col3:
            if st.button(self.study_modes["review_mistakes"]["name"], 
                        key="review_mode",
                        help=self.study_modes["review_mistakes"]["description"],
                        type="primary" if current_mode == "review_mistakes" else "secondary"):
                selected_mode = "review_mistakes"
                
            if st.button(self.study_modes["summarize"]["name"], 
                        key="summarize_mode",
                        help=self.study_modes["summarize"]["description"],
                        type="primary" if current_mode == "summarize" else "secondary"):
                selected_mode = "summarize"
        
        with col4:
            if st.button(self.study_modes["plan"]["name"], 
                        key="plan_mode",
                        help=self.study_modes["plan"]["description"],
                        type="primary" if current_mode == "plan" else "secondary"):
                selected_mode = "plan"
        
        # Show intelligent suggestion if different from current
        if suggested_mode != current_mode and suggested_mode in self.study_modes:
            with st.expander("💡 AI Suggestion", expanded=False):
                st.info(f"Based on your progress, **{self.study_modes[suggested_mode]['name']}** might be helpful right now.")
                if st.button(f"Switch to {suggested_mode.replace('_', ' ').title()}", key=f"suggest_{suggested_mode}"):
                    selected_mode = suggested_mode
        
        # Display current mode info
        if selected_mode in self.study_modes:
            st.markdown(f"**Current:** {self.study_modes[selected_mode]['name']} - {self.study_modes[selected_mode]['description']}")
        
        return selected_mode
    
    def _suggest_optimal_mode(self, context: Dict[str, Any]) -> str:
        """Use decision engine to suggest optimal study mode."""
        try:
            # Create decision engine if not exists
            if 'study_mode_decision_engine' not in st.session_state:
                embed_model = st.session_state.get('embed_model')
                if embed_model:
                    st.session_state.study_mode_decision_engine = DecisionEngine(
                        embedding_model=embed_model,
                        context_dim=23,  # Base context size without embedding
                        algorithm_type="LinUCB"
                    )
                else:
                    return "explain"  # Default fallback
            
            decision_engine = st.session_state.study_mode_decision_engine
            
            # Build context vector for mode selection
            username = st.session_state.get('username', 'student')
            student_data = self.db.get_student_vector(username) or {}
            mastery_data = context.get('mastery_data', {})
            turn_data = {"turn_number": context.get('session_length', 1),
                        "engagement": context.get('engagement_level', 0.5),
                        "response_length": 100,
                        "phase_id": 1}
            
            context_vector = self.context_builder.build_context_vector(
                student_data, mastery_data, turn_data, include_embedding=False
            )
            
            # Make decision
            arm_index, decision_name, cost = decision_engine.make_decision(
                DecisionCategory.STUDY_MODE_SELECTION,
                context_vector
            )
            
            # Map arm index to mode
            mode_list = list(self.study_modes.keys())
            suggested_mode = mode_list[arm_index % len(mode_list)]
            
            return suggested_mode
            
        except Exception as e:
            logger.error(f"Error suggesting optimal mode: {e}")
            return "explain"  # Safe default
    
    def handle_study_mode_interaction(self, mode: str, user_input: str, 
                                    context: Dict[str, Any]) -> str:
        """
        Handle user interaction in specific study mode.
        
        Args:
            mode: Current study mode
            user_input: User's input/question
            context: Current learning context
            
        Returns:
            AI response tailored to the mode
        """
        # Special handling for planning mode
        if mode == "plan":
            return self._handle_planning_mode(user_input, context)
        
        # Generate mode-specific prompt
        mode_prompt = create_study_mode_prompt(mode, context)
        system_prompt = self.mode_prompts.get(mode, self.mode_prompts["explain"])
        
        # Create full prompt following OpenAI Academy prompt mastery
        full_prompt = f"""
{system_prompt}

**Current Context:**
- Topic: {context.get('topic', 'General learning')}
- Student Level: {context.get('readiness_band', 'on-level')}
- Mastery: {context.get('current_mastery', 0.5):.0%}
- Learning Preferences: {', '.join(context.get('student_preferences', ['visual']))}

**Mode-Specific Instructions:**
{mode_prompt}

**Student Input:** {user_input}

Provide a helpful response that follows this mode's approach while being encouraging and educational.
"""
        
        return full_prompt  # In practice, this would be sent to the LLM
    
    def _handle_planning_mode(self, user_input: str, context: Dict[str, Any]) -> str:
        """Handle planning mode with agentic planner."""
        try:
            username = st.session_state.get('username', 'student')
            
            # Initialize or get planning conversation
            if 'planning_conversation' not in st.session_state:
                st.session_state.planning_conversation = []
                # Start planning session
                initial_response = self.planner.start_planning_session(username)
                st.session_state.planning_conversation.append({
                    "role": "assistant", 
                    "content": initial_response
                })
                return initial_response
            
            # Process user input based on planner state
            planner_state = self.planner.planning_state
            
            if planner_state == "scoping":
                response = self.planner.process_scoping_response(user_input, username)
            elif planner_state == "prior_knowledge":
                response = self.planner.process_prior_knowledge_response(user_input, username)
            elif planner_state == "confirming":
                result = self.planner.finalize_plan(user_input)
                if result.get("ready_for_session"):
                    response = f"✅ {result.get('summary', 'Lesson plan created successfully!')}\n\nYou can now switch to other Study Modes to begin the lesson."
                    # Reset planning mode
                    st.session_state.planning_conversation = []
                else:
                    response = "❌ Error finalizing plan. Please try again or contact support."
            else:
                response = "I'm ready to help you plan! What topic would you like to create a lesson for?"
            
            # Store conversation
            st.session_state.planning_conversation.append({
                "role": "user",
                "content": user_input
            })
            st.session_state.planning_conversation.append({
                "role": "assistant", 
                "content": response
            })
            
            return response
            
        except Exception as e:
            logger.error(f"Error in planning mode: {e}")
            return "I encountered an error in planning mode. Let me help you with explanations instead!"
    
    def render_mode_specific_features(self, mode: str, context: Dict[str, Any]):
        """Render additional features specific to each mode."""
        
        if mode == "quiz":
            # Quiz mode features
            col1, col2 = st.columns(2)
            with col1:
                difficulty = st.selectbox("Quiz Difficulty", ["Easy", "Medium", "Hard"], index=1)
            with col2:
                question_count = st.number_input("Number of Questions", min_value=3, max_value=15, value=5)
            
            context.update({"difficulty": difficulty.lower(), "question_count": question_count})
        
        elif mode == "flashcards":
            # Flashcard mode features
            col1, col2 = st.columns(2)
            with col1:
                card_type = st.selectbox("Card Type", ["Definitions", "Examples", "Mixed"], index=2)
            with col2:
                spaced_repetition = st.checkbox("Use Spaced Repetition", value=True)
            
            context.update({"card_type": card_type.lower(), "spaced_repetition": spaced_repetition})
        
        elif mode == "practice_test":
            # Practice test features
            col1, col2, col3 = st.columns(3)
            with col1:
                test_length = st.selectbox("Test Length", ["Short (15 min)", "Medium (30 min)", "Long (60 min)"], index=1)
            with col2:
                include_explanations = st.checkbox("Include Explanations", value=True)
            with col3:
                timed_mode = st.checkbox("Timed Mode", value=False)
            
            context.update({
                "test_length": test_length.lower(),
                "include_explanations": include_explanations,
                "timed_mode": timed_mode
            })
        
        elif mode == "plan":
            # Planning mode features
            if 'planning_conversation' in st.session_state and st.session_state.planning_conversation:
                st.info("🎯 **Planning Mode Active** - Follow the step-by-step process to create your lesson plan.")
                
                # Show planning progress
                state_map = {
                    "scoping": "Step 1: Learning Goals",
                    "prior_knowledge": "Step 2: Prior Knowledge", 
                    "planning": "Step 3: Plan Generation",
                    "confirming": "Step 4: Review & Finalize"
                }
                
                current_state = getattr(self.planner, 'planning_state', 'scoping')
                if current_state in state_map:
                    st.progress(list(state_map.keys()).index(current_state) / len(state_map))
                    st.write(f"**Current Step:** {state_map[current_state]}")
    
    def track_mode_effectiveness(self, mode: str, user_input: str, 
                               response: str, context: Dict[str, Any]):
        """Track effectiveness of different study modes for continual learning."""
        try:
            username = st.session_state.get('username', 'student')
            
            # Simple effectiveness heuristics
            engagement_score = min(len(user_input) / 100.0, 1.0)  # Longer inputs suggest engagement
            response_quality = min(len(response) / 500.0, 1.0)   # Quality proxy
            
            # Mode-specific effectiveness metrics
            mode_effectiveness = {
                "explain": engagement_score * 0.8 + response_quality * 0.2,
                "quiz": engagement_score * 0.9 + response_quality * 0.1,  # Quiz participation is key
                "flashcards": engagement_score * 0.85 + response_quality * 0.15,
                "practice_test": engagement_score * 0.7 + response_quality * 0.3,
                "review_mistakes": engagement_score * 0.6 + response_quality * 0.4,
                "summarize": engagement_score * 0.5 + response_quality * 0.5,
                "plan": engagement_score * 0.4 + response_quality * 0.6  # Planning needs detail
            }
            
            effectiveness = mode_effectiveness.get(mode, 0.5)
            
            # Update technique effectiveness in database
            technique_updates = [{
                "technique_id": f"study_mode_{mode}",
                "name": f"Study Mode: {mode.replace('_', ' ').title()}",
                "new_effectiveness": effectiveness,
                "confidence": "medium"
            }]
            
            self.db.update_technique_effectiveness(username, technique_updates)
            
            # Store mode transition data
            if 'last_study_mode' in st.session_state:
                st.session_state.mode_transitions = st.session_state.get('mode_transitions', [])
                st.session_state.mode_transitions.append({
                    "from_mode": st.session_state.last_study_mode,
                    "to_mode": mode,
                    "effectiveness": effectiveness,
                    "timestamp": datetime.now().isoformat()
                })
            
            st.session_state.last_study_mode = mode
            
        except Exception as e:
            logger.error(f"Error tracking mode effectiveness: {e}")

def integrate_study_mode_with_learning_phase():
    """Integration function to add Study Mode to existing learning phases."""
    
    # Initialize Study Mode interface
    if 'study_mode_interface' not in st.session_state:
        db = st.session_state.get('user_db')
        embed_model = st.session_state.get('embed_model')
        st.session_state.study_mode_interface = StudyModeInterface(db, embed_model)
    
    interface = st.session_state.study_mode_interface
    
    # Get current mode
    current_mode = st.session_state.get('study_mode', 'explain')
    
    # Render toolbar and get selected mode
    selected_mode = interface.render_study_mode_toolbar(current_mode)
    
    # Update mode if changed
    if selected_mode != current_mode:
        st.session_state.study_mode = selected_mode
        st.rerun()
    
    # Prepare context for mode interaction
    username = st.session_state.get('username', 'student')
    subject = st.session_state.get('current_subject', 'General')
    topic = st.session_state.get('current_concept', 'Learning')
    
    # Load context data
    student_data = interface.db.get_student_vector(username) or {}
    mastery_data = interface.db.get_mastery(username, subject, topic, "") or {}
    
    context = {
        "topic": topic,
        "subject": subject,
        "student_preferences": student_data.get('modality_preferences', ['visual']),
        "current_mastery": mastery_data.get('knowledge_score', 50) / 100.0,
        "readiness_band": "on-level" if mastery_data.get('knowledge_score', 50) > 40 else "pre-requisite"
    }
    
    # Render mode-specific features
    interface.render_mode_specific_features(selected_mode, context)
    
    return interface, selected_mode, context


