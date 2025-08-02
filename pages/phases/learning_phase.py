import streamlit as st
from datetime import datetime
from openai import OpenAI

# Import utilities
from pages.utils.logging_config import get_phase_logger
from pages.phases.utils.ai_functions import process_learning_materials, add_token_usage, save_conversation_to_file
from pages.phases.utils.session_utils import initialize_session_variables

# Import database
try:
    from shared_database import UserDatabase
except ImportError:
    # Fallback imports are handled in main file
    pass

def execute_learning_phase():
    """
    Execute the learning phase of the learning system.
    
    Returns:
        str: Next state name ('GAP_ASSESSMENT' if ready for assessment, None otherwise)
    """
    logger = get_phase_logger('learning')
    logger.info("Entering learning phase")
    
    try:
        st.header("2. 🎓 Learning Phase")
        
        # Get OpenAI client from session state (initialized in main file)
        client = st.session_state.get('openai_client')
        if not client:
            st.error("Please enter your OpenAI API key in the sidebar to continue.")
            st.stop()
        
        concept = st.session_state.current_concept
        logger.info(f"Learning phase for concept: {concept}")
        
        # Initialize session variables for learning phase
        initialize_session_variables()
        
        # Process uploaded materials and web links for context
        materials_context = ""
        if 'concept_materials' in st.session_state:
            with st.spinner("Processing your learning materials..."):
                materials_context = process_learning_materials(client, st.session_state.concept_materials)
        
        # Display materials analysis if available
        if materials_context and materials_context != "No additional materials provided.":
            with st.expander("📁 Your Learning Materials Analysis", expanded=True):
                st.markdown(materials_context)
        

        
        # Initialize learning chat session
        if "learning_messages" not in st.session_state:
            st.session_state.learning_messages = []
            st.session_state.conversation_started = False
            st.session_state.conversation_id = f"{concept}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Enhanced explanation with materials context
        enhanced_concept = concept
        if materials_context and materials_context != "No additional materials provided.":
            enhanced_concept = f"{concept}\n\nAdditional Context:\n{materials_context}"
        
        # Start conversation if not already started
        if not st.session_state.conversation_started:
            with st.spinner("Preparing your personalized learning session..."):
                teacher_intro = _generate_teacher_introduction(concept, materials_context)
                st.session_state.learning_messages.append({"role": "assistant", "content": teacher_intro})
                st.session_state.conversation_started = True
                logger.info("Learning conversation started")
        
        # Display chat interface
        st.markdown("### 💬 Chat with Your Teacher")
        
        # Display chat history
        for message in st.session_state.learning_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Share your thoughts, ask questions, or let me know how you're feeling..."):
            st.session_state.learning_messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            
            logger.info(f"User input: {prompt[:100]}...")
            
            # Get AI response focused on student's materials
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    response_content = _generate_ai_response(client, concept, prompt)
                    st.markdown(response_content)
            
            st.session_state.learning_messages.append({"role": "assistant", "content": response_content})
            logger.info("AI response generated and added to conversation")
        
        # Add some space before the assessment option
        st.markdown("---")
        
        # Assessment option at bottom (less prominent but accessible)
        message_count = len([msg for msg in st.session_state.learning_messages if msg["role"] == "user"])
        
        if message_count == 0:
            st.info("💬 Start by asking a question or sharing your thoughts about the concept above!")
        else:
            # Show progress and next step
            col1, col2 = st.columns([3, 1])
            
            with col1:
                if message_count == 1:
                    st.info("👍 Great start! Feel free to ask more questions or click below when ready.")
                else:
                    st.success(f"🎯 You've asked {message_count} questions and engaged well with the material!")
            
            with col2:
                if st.button("Continue to Assessment", type="secondary", help="Move to the assessment phase"):
                    # Save conversation before moving to assessment
                    if st.session_state.learning_messages:
                        username = st.session_state.username if st.session_state.authenticated else ""
                        saved_file = save_conversation_to_file(
                            st.session_state.conversation_id,
                            concept,
                            st.session_state.learning_messages,
                            username
                        )
                        if saved_file:
                            st.success(f"💾 Conversation saved to {saved_file}")
                            logger.info(f"Conversation saved to {saved_file}")
                    
                    logger.info("Learning phase completed - transitioning to assessment")
                    return 'GAP_ASSESSMENT'
        
        return None
        
    except Exception as e:
        logger.error(f"Error in learning phase: {e}")
        st.error("An error occurred in the learning phase. Please refresh the page.")
        return None



def _generate_teacher_introduction(concept, materials_context):
    """Generate the initial teacher introduction message."""
    if materials_context and materials_context != "No additional materials provided.":
        teacher_intro = f"""Hey! 👋 I'm here to help you understand **{concept}**. I can see you've uploaded some materials - that's great! 

Let me start with a simple example to get us going. Think of this like we're just chatting about something you're curious about.

What's one thing about {concept} that you'd like to understand better? Or should I start with a basic example? 😊"""
    else:
        # For curated concepts without uploaded materials
        teacher_intro = f"""Hey! 👋 I'm here to help you understand **{concept}**. 

Let me start with a simple example to get us going. Think of this like we're just chatting about something you're curious about.

What's one thing about {concept} that you'd like to understand better? Or should I start with a basic example? 😊"""
    
    return teacher_intro


def _generate_ai_response(client, concept, user_prompt):
    """Generate AI response for the learning conversation."""
    # Create system prompt for natural, step-by-step teaching
    system_prompt = f"""You are a friendly teacher who knows this student personally. You're not giving a lecture - you're having a natural conversation to help them understand {concept}.

Your teaching style:
- Start with simple examples, not complex explanations
- Ask questions to understand what they know
- Build understanding step by step
- Use everyday language, not academic jargon
- Reference their uploaded materials naturally if they have any
- Keep responses short and conversational
- Adapt your explanation based on their responses

Think of this as a casual chat where you're helping a friend understand something. Don't overwhelm them with information - start simple and go deeper only if they're ready."""
    
    response = client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            *[{"role": m["role"], "content": m["content"]} for m in st.session_state.learning_messages]
        ],
        temperature=0.7,
        max_tokens=400
    )
    
    add_token_usage(response)
    return response.choices[0].message.content