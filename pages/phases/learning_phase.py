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
        
        # Initialize conversation state but don't start automatically
        if not st.session_state.conversation_started:
            # Display learning strategy options before starting conversation
            _display_learning_strategy_options(client, concept, materials_context, logger)
        
        # Display chat interface only if conversation has started
        if st.session_state.conversation_started:
            st.markdown(f"### 💬 Chat with Your Teacher on {concept}")
            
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
        
        # Assessment option only shows if conversation has started
        if st.session_state.conversation_started:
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
                                if saved_file == "session_storage":
                                    st.success("💾 Conversation saved to session storage")
                                    logger.info("Conversation saved to session storage")
                                else:
                                    st.success(f"💾 Conversation saved to {saved_file}")
                                    logger.info(f"Conversation saved to {saved_file}")
                        
                        logger.info("Learning phase completed - transitioning to assessment")
                        return 'GAP_ASSESSMENT'
        
        return None
        
    except Exception as e:
        logger.error(f"Error in learning phase: {e}")
        st.error("An error occurred in the learning phase. Please refresh the page.")
        return None



def _display_learning_strategy_options(client, concept, materials_context, logger):
    """Display learning strategy options for the student to choose from."""
    st.markdown(f"### 🎯 How would you like to learn about {concept}?")
    st.markdown("Choose your preferred learning approach:")
    
    # Create three columns for the options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📋 Create Study Plan", type="primary", help="I'll help you create a structured study plan and guide you through it step by step"):
            _start_conversation_with_strategy(client, concept, materials_context, "study_plan", logger)
            st.rerun()
    
    with col2:
        if st.button("🔍 Dive Deep", type="primary", help="I'll start with explanations and dive deep into the topic step by step"):
            _start_conversation_with_strategy(client, concept, materials_context, "deep_dive", logger)
            st.rerun()
    
    with col3:
        if st.button("❓ Ask Questions", type="secondary", help="Start by asking me any question about the topic"):
            _start_conversation_with_strategy(client, concept, materials_context, "question_mode", logger)
            st.rerun()
    
    st.markdown("---")
    st.info("💡 **Tip:** Choose 'Create Study Plan' for structured learning, 'Dive Deep' for comprehensive explanations, or 'Ask Questions' to start with your own curiosity!")


def _start_conversation_with_strategy(client, concept, materials_context, strategy, logger):
    """Start the conversation with the selected learning strategy."""
    if strategy == "study_plan":
        # Generate a study plan approach
        teacher_intro = _generate_study_plan_intro(client, concept, materials_context)
    elif strategy == "deep_dive":
        # Generate a deep dive explanation approach
        teacher_intro = _generate_deep_dive_intro(client, concept, materials_context)
    elif strategy == "question_mode":
        # Generate a question-prompting approach
        teacher_intro = _generate_question_mode_intro(concept, materials_context)
    
    # Add the introduction to messages and start conversation
    st.session_state.learning_messages.append({"role": "assistant", "content": teacher_intro})
    st.session_state.conversation_started = True
    logger.info(f"Learning conversation started with strategy: {strategy}")


def _generate_study_plan_intro(client, concept, materials_context):
    """Generate introduction for study plan strategy."""
    system_prompt = f"""You are a friendly teacher creating a personalized study plan for a student wanting to learn {concept}.

Create a structured study plan that:
- Breaks down {concept} into logical, manageable sections
- Suggests a learning sequence (what to learn first, second, etc.)
- Includes practical exercises or examples for each section
- Takes into account any uploaded materials they have
- Is encouraging and not overwhelming

Keep it conversational and friendly. End by asking which part they'd like to start with."""

    materials_context_prompt = ""
    if materials_context and materials_context != "No additional materials provided.":
        materials_context_prompt = f"\n\nThe student has provided these materials: {materials_context}\nIncorporate insights from their materials into the study plan."

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Create a study plan for learning {concept}.{materials_context_prompt}"}
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        add_token_usage(response)
        return response.choices[0].message.content
        
    except Exception as e:
        # Fallback if AI generation fails
        return f"""Great choice! Let's create a study plan for **{concept}**! 📋

Here's how I suggest we break this down:

**Phase 1:** Understanding the Basics
**Phase 2:** Core Concepts & Examples  
**Phase 3:** Practical Applications
**Phase 4:** Advanced Topics & Practice

Which phase would you like to start with? Or do you have any specific areas you're most curious about? 😊"""


def _generate_deep_dive_intro(client, concept, materials_context):
    """Generate introduction for deep dive strategy."""
    system_prompt = f"""You are a friendly teacher starting a comprehensive explanation of {concept}.

Begin with a deep, engaging explanation that:
- Starts with the fundamental concepts
- Uses clear, relatable examples
- Builds understanding step by step
- Is detailed but not overwhelming
- Encourages questions and interaction

Keep it conversational and engaging. This should feel like the start of a thorough but friendly lesson."""

    materials_context_prompt = ""
    if materials_context and materials_context != "No additional materials provided.":
        materials_context_prompt = f"\n\nThe student has provided these materials: {materials_context}\nReference their materials naturally in your explanation."

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Start a comprehensive explanation of {concept}.{materials_context_prompt}"}
            ],
            temperature=0.7,
            max_tokens=500
        )
        
        add_token_usage(response)
        return response.choices[0].message.content
        
    except Exception as e:
        # Fallback if AI generation fails
        return f"""Perfect! Let's dive deep into **{concept}**! 🔍

Let me start by explaining the fundamental concepts behind {concept}...

*[This would normally contain a detailed AI-generated explanation, but I'm having trouble generating one right now. Feel free to ask me any specific questions about {concept} and I'll do my best to give you thorough answers!]*

What aspect would you like me to explain first? 😊"""


def _generate_question_mode_intro(concept, materials_context):
    """Generate introduction for question-driven learning."""
    materials_note = ""
    if materials_context and materials_context != "No additional materials provided.":
        materials_note = "I can see you've uploaded some materials, so I can reference those in my answers too! "
    
    return f"""Hey! 👋 Ready to explore **{concept}** together!

{materials_note}I'm here to answer any questions you have - no question is too basic or too complex!

What would you like to know about {concept}? Ask me anything that comes to mind! 🤔

Some ideas to get you started:
• What exactly is {concept}?
• How does {concept} work in practice?
• What are some real-world examples?
• What's the most important thing to understand about {concept}?

What's your first question? 😊"""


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