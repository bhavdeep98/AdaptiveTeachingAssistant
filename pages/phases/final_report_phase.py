import streamlit as st
from datetime import datetime
from openai import OpenAI

# Import utilities
from pages.utils.logging_config import get_phase_logger
from pages.phases.utils.ai_functions import add_token_usage
from pages.phases.utils.session_utils import initialize_final_report_session

def execute_final_report_phase():
    """
    Execute the final report phase of the learning system.
    
    Returns:
        str: Next state name ('WELCOME' for new concept, None otherwise)
    """
    logger = get_phase_logger('final_report')
    logger.info("Entering final report phase")
    
    try:
        st.header("4. 📋 Learning Summary & Flashcards")
        
        # Get OpenAI client from session state
        client = st.session_state.get('openai_client')
        if not client:
            st.error("Please enter your OpenAI API key in the sidebar to continue.")
            st.stop()
        
        concept = st.session_state.current_concept
        logger.info(f"Final report phase for concept: {concept}")
        
        # Initialize final report session variables
        initialize_final_report_session()
        
        # Generate session summary and flashcards if not already done
        if 'session_summary' not in st.session_state or 'flashcards' not in st.session_state:
            summary, flashcards = _generate_session_summary_and_flashcards(client, concept)
            st.session_state.session_summary = summary
            st.session_state.flashcards = flashcards
        else:
            summary = st.session_state.session_summary
            flashcards = st.session_state.flashcards
        
        # Display session summary
        _display_session_summary(concept, summary)
        
        # Display flashcards
        _display_flashcards(flashcards)
        
        # Display session statistics
        _display_session_stats()
        
        # Action buttons
        next_action = _display_action_buttons()
        if next_action:
            logger.info(f"Final report phase completed - next action: {next_action}")
            return next_action
        
        return None
        
    except Exception as e:
        logger.error(f"Error in final report phase: {e}")
        st.error("An error occurred in the final report phase. Please refresh the page.")
        return None


def _generate_session_summary_and_flashcards(client, concept):
    """Generate session summary and flashcards from the learning conversation."""
    # Compile all conversations from learning and assessment phases
    all_conversations = []
    
    if st.session_state.get('learning_messages'):
        all_conversations.extend([f"Learning: {m['role']}: {m['content']}" for m in st.session_state.learning_messages])
    
    if st.session_state.get('assessment_conversation'):
        all_conversations.extend([f"Assessment: {m['role']}: {m['content']}" for m in st.session_state.assessment_conversation])
    
    chat_history = "\n".join(all_conversations)
    
    # Generate session summary
    with st.spinner("Generating your learning summary..."):
        summary = _generate_summary(client, concept, chat_history)
    
    # Generate flashcards
    with st.spinner("Creating flashcards for better retention..."):
        flashcards = _generate_flashcards(client, concept, chat_history)
    
    return summary, flashcards


def _generate_summary(client, concept, chat_history):
    """Generate a concise summary of the learning session."""
    system_prompt = f"""You are an educational assistant creating a learning session summary.

Based on the conversation about {concept}, create a brief, engaging summary that covers:
1. Key concepts that were discussed
2. Important insights or "aha" moments
3. Areas where the student showed good understanding
4. Any misconceptions that were cleared up

Keep it positive, encouraging, and focused on what was learned. Use a friendly, conversational tone.
Make it 3-4 sentences maximum."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Conversation history:\n{chat_history}\n\nCreate a summary of this learning session about {concept}."}
            ],
            temperature=0.7,
            max_tokens=200
        )
        
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        return f"Had a great learning session about {concept}! We covered key concepts and explored different aspects through questions and discussion."


def _generate_flashcards(client, concept, chat_history):
    """Generate flashcards from the learning conversation."""
    system_prompt = f"""You are an educational assistant creating flashcards for retention.

Based on the conversation about {concept}, create 5-7 flashcards covering the most important concepts, definitions, or insights that came up.

Format each flashcard as:
FRONT: [Question or prompt]
BACK: [Answer or explanation]

Focus on:
- Key definitions that were discussed
- Important concepts that were explained
- Practical examples that were mentioned
- "Why" or "how" questions that test understanding

Make the fronts concise questions and the backs clear, helpful answers."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Conversation history:\n{chat_history}\n\nCreate flashcards from this learning session about {concept}."}
            ],
            temperature=0.7,
            max_tokens=600
        )
        
        add_token_usage(response)
        flashcard_text = response.choices[0].message.content
        
        # Parse flashcards into list of dictionaries
        flashcards = []
        lines = flashcard_text.split('\n')
        current_front = ""
        current_back = ""
        
        for line in lines:
            line = line.strip()
            if line.startswith("FRONT:"):
                current_front = line.replace("FRONT:", "").strip()
            elif line.startswith("BACK:"):
                current_back = line.replace("BACK:", "").strip()
                if current_front and current_back:
                    flashcards.append({"front": current_front, "back": current_back})
                    current_front = ""
                    current_back = ""
        
        return flashcards
        
    except Exception as e:
        # Fallback flashcards
        return [
            {"front": f"What is {concept}?", "back": f"A key concept we explored in today's learning session."},
            {"front": f"Why is {concept} important?", "back": "We discussed its relevance and applications during our conversation."}
        ]


def _display_session_summary(concept, summary):
    """Display the session summary."""
    st.subheader("📝 Session Summary")
    st.success(f"**{concept} - Learning Session Complete!**")
    st.info(summary)


def _display_flashcards(flashcards):
    """Display flashcards for review."""
    st.subheader("🎴 Flashcards for Review")
    st.markdown("Review these key concepts to help remember what you learned:")
    
    if not flashcards:
        st.info("No flashcards generated from this session.")
        return
    
    # Initialize flashcard state
    if 'current_flashcard' not in st.session_state:
        st.session_state.current_flashcard = 0
    if 'show_answer' not in st.session_state:
        st.session_state.show_answer = False
    
    # Display current flashcard
    current_card = flashcards[st.session_state.current_flashcard]
    
    st.markdown(f"**Card {st.session_state.current_flashcard + 1} of {len(flashcards)}**")
    
    # Card container
    with st.container():
        st.markdown("### Question:")
        st.markdown(f"**{current_card['front']}**")
        
        if st.session_state.show_answer:
            st.markdown("### Answer:")
            st.info(current_card['back'])
        
        # Card controls
        col1, col2, col3, col4 = st.columns([1, 1, 1, 2])
        
        with col1:
            if st.button("⬅️ Previous") and st.session_state.current_flashcard > 0:
                st.session_state.current_flashcard -= 1
                st.session_state.show_answer = False
                st.rerun()
        
        with col2:
            if st.button("Show Answer" if not st.session_state.show_answer else "Hide Answer"):
                st.session_state.show_answer = not st.session_state.show_answer
                st.rerun()
        
        with col3:
            if st.button("➡️ Next") and st.session_state.current_flashcard < len(flashcards) - 1:
                st.session_state.current_flashcard += 1
                st.session_state.show_answer = False
                st.rerun()
        
        with col4:
            st.markdown(f"*{len(flashcards)} cards total*")


def _display_session_stats():
    """Display basic session statistics."""
    st.subheader("📊 Session Statistics")
    
    # Calculate basic stats
    learning_messages = len([msg for msg in st.session_state.get('learning_messages', []) if msg['role'] == 'user'])
    assessment_messages = len([msg for msg in st.session_state.get('assessment_conversation', []) if msg['role'] == 'user'])
    
    # Get assessment extension info
    extensions_used = 0
    total_questions = 0
    if 'debate_state' in st.session_state:
        extensions_used = st.session_state.debate_state.get('extensions_count', 0)
        total_questions = st.session_state.debate_state.get('current_turn', 0)
    
    # Display stats
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Learning Questions", learning_messages)
    
    with col2:
        st.metric("Assessment Questions", total_questions)
        if extensions_used > 0:
            st.caption(f"Extended {extensions_used} time(s)")
    
    with col3:
        # Calculate session duration
        session_start = st.session_state.get('session_start_time')
        if session_start:
            duration_minutes = int((datetime.now() - session_start).total_seconds() / 60)
            st.metric("Session Duration", f"{duration_minutes} min")
        else:
            st.metric("Session Duration", "N/A")


def _display_action_buttons():
    """Display action buttons and return next state."""
    st.markdown("---")
    st.subheader("What's Next?")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🎯 Learn a New Concept", type="primary", use_container_width=True):
            # Clean up session state for new concept
            for key in ['learning_messages', 'assessment_conversation', 'debate_state', 
                       'session_summary', 'flashcards', 'current_flashcard', 'show_answer']:
                if key in st.session_state:
                    del st.session_state[key]
            return 'WELCOME'
    
    with col2:
        st.markdown("*More features coming soon!*")
    
    return None