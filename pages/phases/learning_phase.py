import streamlit as st
from datetime import datetime
from openai import OpenAI
import numpy as np

# Import utilities
from pages.utils.logging_config import get_phase_logger
from pages.phases.utils.ai_functions import process_learning_materials, add_token_usage, save_conversation_to_file
from pages.phases.utils.session_utils import initialize_session_variables
from pages.phases.utils.text_to_speech import add_simple_tts_button, render_tts_settings, auto_generate_tts_if_enabled

# Import components
from pages.phases.utils.topic_adherence_system import TopicAdherenceSystem
# Use the main decision engine instead of the utils one
from decision_engine import DecisionEngine, DecisionCategory, ContextVector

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
        
        # Initialize new component systems
        if 'topic_adherence_system' not in st.session_state:
            try:
                st.session_state.topic_adherence_system = TopicAdherenceSystem(
                    main_topic=concept,
                    lookback_window=5,  # Look back 5 messages for context
                    drift_threshold=0.6,
                    steering_threshold=0.4,
                    auto_steer=True
                )
            except Exception as e:
                logger.error(f"Failed to initialize TopicAdherenceSystem: {e}")
                st.session_state.topic_adherence_system = None
        
        if 'learning_decision_engine' not in st.session_state:
            # Create decision engine for learning using the main decision engine
            embed_model = st.session_state.get('embed_model')
            if embed_model:
                engine = DecisionEngine(
                    embedding_model=embed_model,
                    context_dim=11,  # Based on ContextVector dimensions
                    algorithm_type="LinUCB"
                )
                st.session_state.learning_decision_engine = engine
            else:
                st.session_state.learning_decision_engine = None
        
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
            # Two-column layout for learning interface
            col1, col2 = st.columns([2, 1])
            
            with col1:
                _render_learning_interface(client, concept, logger)
            
            with col2:
                _render_teaching_panel(client, concept, logger)
        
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
    system_prompt = f"""You are a professional teacher creating a structured study plan for a student learning {concept}.

Teaching approach:
- Present a clear, organized learning plan
- Break content into logical learning sequences
- Use academic but accessible language
- Structure information professionally
- Provide educational guidance
- Be encouraging but maintain teacher authority

IMPORTANT: Keep your response to exactly 120-150 words. End with a complete sentence. Stay within this limit to avoid being cut off."""

    materials_context_prompt = ""
    if materials_context and materials_context != "No additional materials provided.":
        materials_context_prompt = f"\n\nThe student has provided these materials: {materials_context}\nReference them naturally."

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Create a structured study plan for learning {concept}.{materials_context_prompt}"}
            ],
            temperature=0.7,
            max_tokens=180
        )
        
        add_token_usage(response)
        return response.choices[0].message.content
        
    except Exception as e:
        # Fallback if AI generation fails
        return f"""Let's create a structured learning plan for **{concept}**.

Here's the recommended learning sequence:
1. Foundational concepts and definitions
2. Core principles and mechanisms
3. Practical applications and examples
4. Advanced topics and problem-solving

Which section would you like to begin with?"""


def _generate_deep_dive_intro(client, concept, materials_context):
    """Generate introduction for deep dive strategy."""
    system_prompt = f"""You are a knowledgeable teacher beginning a comprehensive lesson on {concept}.

Teaching approach:
- Start with fundamental concepts and clear definitions
- Build understanding systematically
- Use relevant examples to illustrate key points
- Maintain professional but engaging tone
- Provide thorough explanations
- Check for student understanding

IMPORTANT: Keep your response to exactly 120-150 words. End with a complete sentence. Stay within this limit to avoid being cut off."""

    materials_context_prompt = ""
    if materials_context and materials_context != "No additional materials provided.":
        materials_context_prompt = f"\n\nThe student has provided these materials: {materials_context}\nReference them naturally."

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Begin comprehensive instruction on {concept}.{materials_context_prompt}"}
            ],
            temperature=0.7,
            max_tokens=180
        )
        
        add_token_usage(response)
        return response.choices[0].message.content
        
    except Exception as e:
        # Fallback if AI generation fails
        return f"""Let's begin our comprehensive study of **{concept}**.

I'll start by explaining the fundamental concepts and then build upon them systematically.

*[I'm currently unable to generate the full explanation, but I'm ready to provide detailed instruction on any specific aspect you'd like to explore.]*

What particular aspect of {concept} would you like to focus on first?"""


def _generate_question_mode_intro(concept, materials_context):
    """Generate introduction for question-driven learning."""
    materials_note = ""
    if materials_context and materials_context != "No additional materials provided.":
        materials_note = "I see you've provided learning materials - I'll incorporate them into our discussion as appropriate. "
    
    return f"""Welcome to our question-driven learning session on **{concept}**.

{materials_note}This approach allows you to guide our discussion based on your curiosity and learning needs. Please feel free to ask any questions, from basic concepts to advanced applications.

What would you like to know about {concept}?

Some possible starting points:
• What is {concept} and why is it important?
• How does {concept} work in practice?
• What are the key principles underlying {concept}?
• What real-world applications does {concept} have?

What questions do you have?"""


def _generate_teacher_introduction(concept, materials_context):
    """Generate the initial teacher introduction message."""
    if materials_context and materials_context != "No additional materials provided.":
        teacher_intro = f"""Welcome to our learning session on **{concept}**. I've reviewed the materials you provided and will incorporate them into our instruction as appropriate.

I'm here to guide your understanding through structured teaching approaches tailored to your learning needs.

What aspect of {concept} would you like to focus on first, or would you prefer me to begin with fundamental concepts?"""
    else:
        # For curated concepts without uploaded materials
        teacher_intro = f"""Welcome to our learning session on **{concept}**.

I'm here to provide comprehensive instruction using various teaching methods to ensure you develop a strong understanding of this topic.

What would you like to learn about {concept} first, or shall I begin with the foundational concepts?"""
    
    return teacher_intro


def _render_learning_interface(client, concept, logger):
    """Render the left column learning interface."""
    st.markdown(f"### 💬 Learning Session: {concept}")
    
    # Display chat history
    for i, message in enumerate(st.session_state.learning_messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Add TTS button for assistant messages
            if message["role"] == "assistant":
                unique_key = f"learning_history_{i}_{hash(message['content'][:50])}"
                add_simple_tts_button(message["content"], client, unique_key)
    
    # Chat input
    if prompt := st.chat_input("Ask questions, share thoughts, or tell me what you'd like to learn..."):
        st.session_state.learning_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        logger.info(f"Student input: {prompt[:100]}...")
        
        # Use new component systems
        topic_system = st.session_state.get('topic_adherence_system')
        decision_engine = st.session_state.learning_decision_engine
        
        # Analyze topic adherence (with error handling)
        topic_analysis = None
        should_steer = False
        if topic_system:
            try:
                topic_analysis = topic_system.analyze_message_relevance(prompt, client)
                drift_analysis = topic_system.detect_topic_drift()
                should_steer = topic_system.should_auto_steer(topic_analysis, drift_analysis)
            except Exception as e:
                logger.error(f"Error in topic adherence analysis: {e}")
                # Create a default topic analysis
                topic_analysis = type('TopicAnalysis', (), {
                    'is_on_topic': True,
                    'relevance_score': 0.8,
                    'confidence': 0.5,
                    'analysis_method': 'fallback',
                    'timestamp': datetime.now(),
                    'context_window_used': 0
                })()
                should_steer = False
        else:
            # Create a default topic analysis when topic system is not available
            topic_analysis = type('TopicAnalysis', (), {
                'is_on_topic': True,
                'relevance_score': 0.8,
                'confidence': 0.5,
                'analysis_method': 'fallback',
                'timestamp': datetime.now(),
                'context_window_used': 0
            })()
            should_steer = False
        
        # Generate AI response
        with st.chat_message("assistant"):
            with st.spinner("Teaching..."):
                if should_steer and topic_system:
                    # Auto-steer back to topic
                    try:
                        response_content = topic_system.generate_steering_response(client, prompt)
                    except Exception as e:
                        logger.error(f"Error generating steering response: {e}")
                        response_content = f"I'd like to get back to {concept}. What would you like to know about it?"
                elif should_steer and not topic_system:
                    # Fallback steering response
                    response_content = f"I'd like to get back to {concept}. What would you like to know about it?"
                else:
                    # Make teaching decision using the main decision engine
                    if decision_engine:
                        # Create context vector for learning
                        context_vector = ContextVector(
                            gpa=3.0,  # Default values
                            past_grades_subject=75.0,
                            past_grades_category=75.0,
                            consecutive_days_study=1,
                            total_study_time=1.0,
                            preferred_learning_style="mixed",
                            attention_span=30,
                            previous_success_rate=0.75,
                            motivation_level=7,
                            time_of_day=datetime.now().hour,
                            day_of_week=datetime.now().weekday()
                        )
                        
                        # Make decision using the teaching category
                        arm_index, decision_name, cost = decision_engine.make_decision(
                            DecisionCategory.TEACHER_AI_DECISION,  # Use this category for teaching decisions
                            context_vector
                        )
                        
                        # Generate response based on decision
                        if arm_index == 0:
                            response_content = _generate_direct_teaching_response(client, concept, prompt)
                        else:
                            response_content = _generate_indirect_teaching_response(client, concept, prompt)
                        
                        # Store decision for reward feedback later
                        st.session_state._last_learning_decision = {
                            "arm_index": arm_index,
                            "decision_name": decision_name,
                            "cost": cost
                        }
                    else:
                        # Fallback response
                        response_content = _generate_direct_teaching_response(client, concept, prompt)
                
                st.markdown(response_content)
                
                # Add TTS button for the response
                message_count = len(st.session_state.learning_messages)
                unique_key = f"learning_msg_{message_count}_{hash(response_content[:50])}"
                add_simple_tts_button(response_content, client, unique_key)
        
        st.session_state.learning_messages.append({"role": "assistant", "content": response_content})
        logger.info("Teaching response generated and added to conversation")
        st.rerun()


def _render_teaching_panel(client, concept, logger):
    """Render the right column teaching analysis panel using new components."""
    # Create a scrollable container for the teaching analysis
    with st.container(height=600):
        st.markdown("### 🎓 Teaching Analysis")
        
        # Get systems from session state
        decision_engine = st.session_state.get('learning_decision_engine')
        topic_system = st.session_state.get('topic_adherence_system')
        
        # Show latest decision if available (simplified for main decision engine)
        if decision_engine:
            # Get the last decision from session state
            last_decision = st.session_state.get('_last_learning_decision')
            if last_decision:
                with st.container():
                    st.markdown("#### 🧠 Latest Teaching Decision")
                    
                    st.markdown("**Method Chosen:**")
                    method_name = "Direct Teaching" if last_decision["arm_index"] == 0 else "Indirect Teaching"
                    st.markdown(f"🎯 {method_name}")
                    
                    st.markdown("**Decision Name:**")
                    st.markdown(f"📊 {last_decision['decision_name']}")
                    
                    st.markdown("**Cost:**")
                    st.markdown(f"💰 ${last_decision['cost']:.3f}")
            else:
                st.info("No recent teaching decisions available")
        
        # Show decision engine analytics (simplified for main decision engine)
        if decision_engine:
            st.markdown("#### 🎯 Decision Engine")
            try:
                # Try to get statistics from the main decision engine
                stats = decision_engine.get_statistics(DecisionCategory.TEACHER_AI_DECISION)
                if stats:
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Decisions", stats.get('total_pulls', 0))
                    with col2:
                        st.metric("AI Model Usage", stats.get('arm_pulls', [0, 0])[0] if 'arm_pulls' in stats else 0)
                    with col3:
                        st.metric("Teacher Usage", stats.get('arm_pulls', [0, 0])[1] if 'arm_pulls' in stats else 0)
                else:
                    st.info("Decision engine statistics not available")
            except Exception as e:
                st.info("Decision engine analytics not available")
        
        # Show topic adherence using new system
        if topic_system:
            try:
                topic_system.render_adherence_dashboard()
            except Exception as e:
                logger.error(f"Error rendering topic adherence dashboard: {e}")
                st.info("Topic adherence analytics not available")
        else:
            st.info("Topic adherence system not available")


# These functions are no longer needed since we're using the main decision engine


# Legacy functions removed - now using new component systems


def _generate_direct_teaching_response(client, concept, student_input):
    """Generate direct teaching response (lectures, storytelling, discussions)."""
    system_prompt = f"""You are a knowledgeable teacher providing direct instruction about {concept}.

Use direct teaching methods:
- Give clear explanations and lectures about {concept} ONLY
- Use storytelling to illustrate {concept} concepts
- Provide comprehensive information related to {concept}
- Structure your response logically around {concept}
- Use examples to clarify {concept} points
- Be authoritative but approachable
- STAY FOCUSED ON {concept} - do not discuss unrelated topics

IMPORTANT: Keep your response to exactly 100-120 words. End with a complete sentence. Stay within this limit to avoid being cut off."""
    
    response = client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Student question about {concept}: {student_input}"}
        ],
        temperature=0.7,
        max_tokens=150
    )
    
    add_token_usage(response)
    return response.choices[0].message.content


def _generate_indirect_teaching_response(client, concept, student_input):
    """Generate indirect teaching response (step-by-step problem solving, student-led)."""
    system_prompt = f"""You are a teacher using guided discovery for {concept}.

Use indirect teaching methods:
- Guide students through step-by-step problem solving for {concept}
- Let the student lead the discovery process about {concept}
- Ask probing questions to guide thinking about {concept}
- Provide hints rather than direct answers about {concept}
- Use real-life situations and coding examples related to {concept}
- Encourage student to think through {concept} problems
- STAY FOCUSED ON {concept} - do not explore unrelated topics

IMPORTANT: Keep your response to exactly 60-80 words. End with a complete question. Stay within this limit to avoid being cut off."""
    
    response = client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Student input about {concept}: {student_input}"}
        ],
        temperature=0.7,
        max_tokens=100
    )
    
    add_token_usage(response)
    return response.choices[0].message.content


def _generate_ai_response(client, concept, user_prompt):
    """Legacy function - now uses new component systems with error handling."""
    topic_system = st.session_state.get('topic_adherence_system')
    decision_engine = st.session_state.get('learning_decision_engine')
    
    if not topic_system or not decision_engine:
        # Fallback to simple response
        return f"Let me help you understand {concept} better. What specific aspect would you like to explore?"
    
    try:
        # Analyze topic adherence
        topic_analysis = topic_system.analyze_message_relevance(user_prompt, client)
        
        # Check if we need auto-steering
        drift_analysis = topic_system.detect_topic_drift()
        should_steer = topic_system.should_auto_steer(topic_analysis, drift_analysis)
        
        if should_steer:
            return topic_system.generate_steering_response(client, user_prompt)
        else:
            # Make teaching decision using the main decision engine
            context_vector = ContextVector(
                gpa=3.0,  # Default values
                past_grades_subject=75.0,
                past_grades_category=75.0,
                consecutive_days_study=1,
                total_study_time=1.0,
                preferred_learning_style="mixed",
                attention_span=30,
                previous_success_rate=0.75,
                motivation_level=7,
                time_of_day=datetime.now().hour,
                day_of_week=datetime.now().weekday()
            )
            
            # Make decision using the teaching category
            arm_index, decision_name, cost = decision_engine.make_decision(
                DecisionCategory.TEACHER_AI_DECISION,  # Use this category for teaching decisions
                context_vector
            )
            
            # Generate response based on decision
            if arm_index == 0:
                return _generate_direct_teaching_response(client, concept, user_prompt)
            else:
                return _generate_indirect_teaching_response(client, concept, user_prompt)
    except Exception as e:
        # Fallback response if any error occurs
        return f"Let me help you understand {concept} better. What specific aspect would you like to explore?"