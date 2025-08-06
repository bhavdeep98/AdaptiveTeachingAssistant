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
from pages.phases.utils.decision_engine import DecisionEngine, Arm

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
            st.session_state.topic_adherence_system = TopicAdherenceSystem(
                main_topic=concept,
                lookback_window=5,  # Look back 5 messages for context
                drift_threshold=0.6,
                steering_threshold=0.4,
                auto_steer=True
            )
        
        if 'learning_decision_engine' not in st.session_state:
            # Create decision engine with context features
            engine = DecisionEngine("learning_engine", "LinUCB", {"n_features": 8})
            
            # Register learning arms
            learning_arms = [
                Arm("direct_teaching", "Direct Teaching", 
                    "Provide direct instruction through lectures and explanations"),
                Arm("indirect_teaching", "Indirect Teaching", 
                    "Guide student through discovery and problem-solving")
            ]
            engine.register_arms(learning_arms)
            
            # Register context generator
            engine.register_context_generator("learning_context", _generate_learning_context)
            
            # Register reward function
            engine.register_reward_function("engagement_reward", _calculate_engagement_reward)
            
            st.session_state.learning_decision_engine = engine
        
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
        topic_system = st.session_state.topic_adherence_system
        decision_engine = st.session_state.learning_decision_engine
        
        # Analyze topic adherence
        topic_analysis = topic_system.analyze_message_relevance(prompt, client)
        
        # Check if we need auto-steering
        drift_analysis = topic_system.detect_topic_drift()
        should_steer = topic_system.should_auto_steer(topic_analysis, drift_analysis)
        
        # Generate AI response
        with st.chat_message("assistant"):
            with st.spinner("Teaching..."):
                if should_steer:
                    # Auto-steer back to topic
                    response_content = topic_system.generate_steering_response(client, prompt)
                else:
                    # Make teaching decision and generate response
                    decision = decision_engine.make_decision(
                        context_data={"student_input": prompt, "concept": concept, "topic_analysis": topic_analysis},
                        context_generator="learning_context"
                    )
                    
                    response_content = _generate_teaching_response_new(client, concept, prompt, decision)
                    
                    # Simulate reward (in real use, this would be based on student engagement)
                    reward = decision_engine.calculate_reward(decision, {"response_length": len(prompt)}, "engagement_reward")
                    decision_engine.provide_reward(decision, reward)
                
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
        
        # Show latest decision if available
        if decision_engine and decision_engine.decisions:
            latest_decision = decision_engine.decisions[-1]
            
            with st.container():
                st.markdown("#### 🧠 Latest Teaching Decision")
                
                st.markdown("**Method Chosen:**")
                st.markdown(f"🎯 {latest_decision.chosen_arm.name}")
                
                st.markdown("**Confidence:**")
                st.progress(latest_decision.confidence, text=f"{latest_decision.confidence:.1%}")
                
                st.markdown("**Exploration Factor:**")
                exploration_text = "Exploring" if latest_decision.exploration_factor > 0.5 else "Exploiting"
                st.markdown(f"📊 {exploration_text} ({latest_decision.exploration_factor:.2f})")
        
        # Show decision engine analytics
        if decision_engine:
            st.markdown("#### 🎯 Decision Engine")
            decision_engine.render_analytics_dashboard()
        
        # Show topic adherence using new system
        if topic_system:
            topic_system.render_adherence_dashboard()


def _generate_learning_context(context_data):
    """Generate context vector for learning decisions."""
    student_input = context_data.get("student_input", "")
    concept = context_data.get("concept", "")
    topic_analysis = context_data.get("topic_analysis")
    
    # Create feature vector
    features = [
        len(student_input.split()),  # Word count
        1.0 if any(q in student_input.lower() for q in ["how", "why", "what"]) else 0.0,  # Question words
        1.0 if any(req in student_input.lower() for req in ["example", "show me", "practice"]) else 0.0,  # Request examples
        topic_analysis.relevance_score if topic_analysis else 0.7,  # Topic relevance
        len(st.session_state.get('learning_messages', [])) / 10.0,  # Conversation progress
        1.0 if len(student_input) > 50 else 0.0,  # Long response
        1.0 if "confused" in student_input.lower() or "don't understand" in student_input.lower() else 0.0,  # Confusion
        np.random.normal(0, 0.1)  # Small random component
    ]
    
    return np.array(features)


def _calculate_engagement_reward(decision, outcome_data):
    """Calculate reward based on student engagement indicators."""
    response_length = outcome_data.get("response_length", 0)
    
    # Simple reward based on response length (proxy for engagement)
    if response_length > 20:
        return 1.0  # High engagement
    elif response_length > 5:
        return 0.7  # Medium engagement  
    else:
        return 0.3  # Low engagement


def _generate_teaching_response_new(client, concept, student_input, decision):
    """Generate teaching response using new decision system."""
    method = decision.chosen_arm.id
    
    if method == "direct_teaching":
        return _generate_direct_teaching_response(client, concept, student_input)
    else:
        return _generate_indirect_teaching_response(client, concept, student_input)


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
    """Legacy function - now uses new component systems."""
    topic_system = st.session_state.get('topic_adherence_system')
    decision_engine = st.session_state.get('learning_decision_engine')
    
    if not topic_system or not decision_engine:
        # Fallback to simple response
        return f"Let me help you understand {concept} better. What specific aspect would you like to explore?"
    
    # Analyze topic adherence
    topic_analysis = topic_system.analyze_message_relevance(user_prompt, client)
    
    # Check if we need auto-steering
    drift_analysis = topic_system.detect_topic_drift()
    should_steer = topic_system.should_auto_steer(topic_analysis, drift_analysis)
    
    if should_steer:
        return topic_system.generate_steering_response(client, user_prompt)
    else:
        # Make teaching decision
        decision = decision_engine.make_decision(
            context_data={"student_input": user_prompt, "concept": concept, "topic_analysis": topic_analysis},
            context_generator="learning_context"
        )
        
        response = _generate_teaching_response_new(client, concept, user_prompt, decision)
        
        # Provide reward feedback
        reward = decision_engine.calculate_reward(decision, {"response_length": len(user_prompt)}, "engagement_reward")
        decision_engine.provide_reward(decision, reward)
        
        return response