import streamlit as st
import pandas as pd
from datetime import datetime

# Import utilities
from pages.utils.logging_config import get_phase_logger
from pages.phases.utils.scoring_utils import (
    get_sigil_for_score, 
    get_level_and_features, 
    calculate_final_score_from_chat,
    extract_score_from_assessment,
    calculate_session_metrics,
    display_cost_breakdown,
    get_improvement_tips,
    highlight_rubric_score
)
from pages.phases.utils.session_utils import initialize_final_report_session

# Import decision engine and database
try:
    from decision_engine import DecisionCategory, ContextVector
    from shared_database import UserDatabase
except ImportError:
    # Fallback imports are handled in main file
    pass

def execute_final_report_phase():
    """
    Execute the final report phase of the learning system.
    
    Returns:
        str: Next state name ('WELCOME' for new concept, 'LEARNING_PHASE' for retry, None otherwise)
    """
    logger = get_phase_logger('final_report')
    logger.info("Entering final report phase")
    
    try:
        st.header("5. 📊 Final Report")
        
        # Get OpenAI client from session state
        client = st.session_state.get('openai_client')
        if not client:
            st.error("Please enter your OpenAI API key in the sidebar to continue.")
            st.stop()
        
        concept = st.session_state.current_concept
        logger.info(f"Final report phase for concept: {concept}")
        
        # Initialize final report session variables
        initialize_final_report_session()
        
        # Get rubric and acceptable score from session state (set in sidebar)
        rubric = st.session_state.get('rubric', "100: All concepts are fully understood and can be explained with nuance.\n80: Core concepts are correct, minor details might be shaky.\n60: Some key misunderstandings remain.\n<50: Major concepts are still unclear.")
        acceptable_score = st.session_state.get('acceptable_score', 90)
        
        # Calculate final score if not already done
        if 'final_score' not in st.session_state or 'final_feedback' not in st.session_state:
            score, final_assessment = _calculate_final_assessment(client, concept, rubric)
            st.session_state.final_score = score
            st.session_state.final_feedback = final_assessment
        else:
            score = st.session_state.final_score
            final_assessment = st.session_state.final_feedback
        
        # Update decision engine with feedback
        _update_decision_engine_feedback(score)
        
        # Display achievement and level information
        _display_achievement_section(score)
        
        # Display final evaluation summary
        st.subheader("Final Evaluation Summary")
        st.info(final_assessment)
        
        # Display rubric analysis
        _display_rubric_analysis(rubric, score)
        
        # Save learning progress
        _save_learning_progress(concept, score)
        
        # Display improvement tips
        st.subheader("💡 Tips to Improve")
        improvement_tip = get_improvement_tips(score)
        if score >= 100:
            st.success(improvement_tip)
        elif score >= 80:
            st.info(improvement_tip)
        elif score >= 60:
            st.warning(improvement_tip)
        else:
            st.error(improvement_tip)
        
        # Display cost metrics
        _display_cost_metrics()
        
        # Action buttons
        next_action = _display_action_buttons(score, acceptable_score)
        if next_action:
            logger.info(f"Final report phase completed - next action: {next_action}")
            return next_action
        
        # Display decision history
        _display_decision_history()
        
        return None
        
    except Exception as e:
        logger.error(f"Error in final report phase: {e}")
        st.error("An error occurred in the final report phase. Please refresh the page.")
        return None


def _calculate_final_assessment(client, concept, rubric):
    """Calculate the final assessment score and feedback."""
    # Compile all conversations from learning and assessment phases
    all_conversations = []
    
    if st.session_state.get('learning_messages'):
        all_conversations.extend([f"Learning: {m['role']}: {m['content']}" for m in st.session_state.learning_messages])
    
    if st.session_state.get('assessment_messages'):
        all_conversations.extend([f"Assessment: {m['role']}: {m['content']}" for m in st.session_state.assessment_messages])
    
    chat_history = "\n".join(all_conversations)
    
    with st.spinner("Calculating final assessment..."):
        final_assessment = calculate_final_score_from_chat(client, concept, chat_history, rubric)
    
    # Extract score from assessment
    score = extract_score_from_assessment(final_assessment)
    
    return score, final_assessment


def _update_decision_engine_feedback(score):
    """Update the decision engine with learning outcomes."""
    if 'decision_engine' in st.session_state and st.session_state.get('history'):
        try:
            # Get the last decision from history
            last_decision = st.session_state.history[-1]
            arm_index = last_decision.get('Arm_Index', 0)
            
            # Calculate time spent
            time_spent = st.session_state.get('session_start_time', 0)
            if time_spent:
                time_spent = int((datetime.now() - time_spent).total_seconds() / 60)
            else:
                time_spent = 0
            
            # Create proper context vector for decision engine
            context_vector = ContextVector(
                gpa=st.session_state.get('student_gpa', 3.0),
                past_grades_subject=st.session_state.get('past_grades_subject', 75.0),
                past_grades_category=st.session_state.get('past_grades_category', 75.0),
                consecutive_days_study=st.session_state.get('consecutive_days_study', 0),
                total_study_time=st.session_state.get('total_study_time', 0.0),
                preferred_learning_style=st.session_state.get('preferred_learning_style', 'visual'),
                attention_span=st.session_state.get('attention_span', 30),
                previous_success_rate=st.session_state.get('previous_success_rate', 0.75),
                motivation_level=st.session_state.get('motivation_level', 7),
                time_of_day=datetime.now().hour,
                day_of_week=datetime.now().weekday()
            )
            
            # Update decision engine with feedback
            st.session_state.decision_engine.update_with_feedback(
                category=DecisionCategory.TEACHER_AI_DECISION,
                arm_index=arm_index,
                context_vector=context_vector,
                learning_score=score,
                cost=last_decision.get('Cost', 0.01),
                time_spent=time_spent,
                student_satisfaction=1.0,  # You can make this dynamic based on user feedback
                engagement_level=1.0  # You can make this dynamic based on user feedback
            )
            
            st.success("🤖 Decision engine updated with your learning outcomes!")
            
        except Exception as e:
            st.warning(f"Could not update decision engine: {e}")


def _display_achievement_section(score):
    """Display sigil, level, and achievement information."""
    sigil_icon, sigil_name, sigil_desc = get_sigil_for_score(score)
    level, level_name, unlocked_features = get_level_and_features(score)
    
    st.markdown(f"# {sigil_icon} {sigil_name}")
    st.info(sigil_desc)
    st.caption(f"(You earned this for your performance on this concept. Score: {score}%)")

    st.subheader(f"🎮 Your Level: {level} — {level_name}")
    st.markdown("**Unlocked Features:**")
    for feat in unlocked_features:
        st.markdown(f"- {feat}")
    st.caption("Unlock higher levels by mastering more concepts!")

    # Olympiad Level Exams unlock
    if level >= 3:
        st.success("🎯 You have unlocked access to curated, manually verified Olympiad Level Exams!")
        st.button("View Olympiad Level Exams (Coming Soon)", disabled=True)
    else:
        st.info("Reach Silver level or higher to unlock access to curated Olympiad Level Exams!")


def _display_rubric_analysis(rubric, score):
    """Display rubric explanation with highlighted score band."""
    st.subheader("📝 Evaluation Rubric & Analysis")
    st.markdown("Your answers are evaluated using the following rubric. The feedback and score you receive are based on these criteria:")
    
    highlighted_lines = highlight_rubric_score(rubric, score)
    
    for line in highlighted_lines:
        st.markdown(line, unsafe_allow_html=True)
    
    st.caption("The highlighted band above shows where your score fits in the rubric.")


def _save_learning_progress(concept, score):
    """Save learning progress to the database."""
    if st.session_state.get('authenticated') and st.session_state.get('username'):
        try:
            db = UserDatabase()
            time_spent = st.session_state.get('session_start_time', 0)
            if time_spent:
                time_spent = int((datetime.now() - time_spent).total_seconds() / 60)
            else:
                time_spent = 0
            
            success = db.save_learning_progress(
                st.session_state.username, 
                concept, 
                score, 
                time_spent
            )
            if success:
                st.success("✅ Your learning progress has been saved!")
            else:
                st.warning("⚠️ Could not save progress. Please try again.")
        except Exception as e:
            st.error(f"Error saving progress: {e}")


def _display_cost_metrics():
    """Display cost metrics and token usage."""
    st.subheader("💰 Cost Metrics for This Session")
    
    metrics = calculate_session_metrics()
    
    # Display decision engine costs
    if st.session_state.get('history'):
        st.metric("Total Cost (Model Reward System)", f"${metrics['total_decision_cost']:.2f}")
        display_cost_breakdown()

    # Display OpenAI API costs
    st.markdown(f"**OpenAI API Token Usage:**  ")
    st.markdown(f"- Prompt tokens: `{metrics['prompt_tokens']}`  ")
    st.markdown(f"- Completion tokens: `{metrics['completion_tokens']}`  ")
    st.metric("OpenAI API Cost (gpt-4-turbo)", f"${metrics['openai_cost']:.4f}")
    st.caption("Pricing: $0.01/1K prompt tokens, $0.03/1K completion tokens (gpt-4-turbo, June 2024)")


def _display_action_buttons(score, acceptable_score):
    """Display action buttons and return next state."""
    if score < acceptable_score:
        if st.button("Continue Learning This Concept"):
            return 'LEARNING_PHASE'  # Loop back to refine

    if st.button("Learn a New Concept"):
        st.session_state.last_feedback_summary = ""
        return 'WELCOME'
    
    return None


def _display_decision_history():
    """Display decision engine history."""
    st.divider()
    st.subheader("Decision History")
    if st.session_state.get('history'):
        df = pd.DataFrame(st.session_state.history).set_index('Turn')
        st.dataframe(df)