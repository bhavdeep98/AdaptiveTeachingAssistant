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
        
        # Initialize learning bandit state
        if 'learning_bandit_state' not in st.session_state:
            st.session_state.learning_bandit_state = {
                "actions": ["Direct Teaching", "Indirect Teaching"],
                "decisions": [],
                "reasoning": [],
                "current_method": None,
                "topic_adherence": [],
                "off_topic_count": 0,
                "redirections": []
            }
        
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
    for message in st.session_state.learning_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask questions, share thoughts, or tell me what you'd like to learn..."):
        st.session_state.learning_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        logger.info(f"Student input: {prompt[:100]}...")
        
        # Check topic adherence first
        topic_check = _check_topic_adherence(client, concept, prompt)
        
        # Get teaching decision (includes topic adherence)
        teaching_decision = _get_teaching_decision(client, concept, prompt, topic_check)
        
        # Generate AI response based on teaching method
        with st.chat_message("assistant"):
            with st.spinner("Teaching..."):
                response_content = _generate_teaching_response(client, concept, prompt, teaching_decision, topic_check)
                st.markdown(response_content)
        
        st.session_state.learning_messages.append({"role": "assistant", "content": response_content})
        logger.info("Teaching response generated and added to conversation")
        st.rerun()


def _render_teaching_panel(client, concept, logger):
    """Render the right column teaching analysis panel."""
    # Create a scrollable container for the teaching analysis
    with st.container(height=600):
        st.markdown("### 🎓 Teaching Analysis")
        
        bandit_state = st.session_state.learning_bandit_state
        
        # Show current teaching decision if available
        if bandit_state["reasoning"]:
            with st.container():
                st.markdown("#### 🧠 Teaching Decision")
                latest_reasoning = bandit_state["reasoning"][-1]
                
                st.markdown("**Student Analysis:**")
                st.markdown(latest_reasoning.get("student_analysis", "Analyzing student needs..."))
                
                st.markdown("**Teaching Method:**")
                st.markdown(f"🎯 {latest_reasoning.get('method', 'Deciding approach...')}")
                
                st.markdown("**Reasoning:**")
                st.markdown(latest_reasoning.get("reasoning", "Processing..."))
        
        # Show learning progress
        st.markdown("#### 📊 Learning Progress")
        
        # Message count
        message_count = len([msg for msg in st.session_state.learning_messages if msg["role"] == "user"])
        st.progress(min(message_count / 10, 1.0), text=f"Messages: {message_count}")
        
        # Teaching methods used
        if bandit_state["decisions"]:
            methods_used = bandit_state["decisions"]
            direct_count = methods_used.count("Direct Teaching")
            indirect_count = methods_used.count("Indirect Teaching")
            
            st.markdown("**Teaching Methods Used:**")
            st.markdown(f"• Direct Teaching: {direct_count}")
            st.markdown(f"• Indirect Teaching: {indirect_count}")
        
        # Topic adherence tracking
        st.markdown("#### 🎯 Topic Focus")
        
        if bandit_state["topic_adherence"]:
            on_topic_count = bandit_state["topic_adherence"].count(True)
            total_checks = len(bandit_state["topic_adherence"])
            adherence_rate = on_topic_count / total_checks if total_checks > 0 else 1.0
            
            st.progress(adherence_rate, text=f"On-topic: {adherence_rate:.0%}")
            st.markdown(f"**Off-topic attempts:** {bandit_state['off_topic_count']}")
            
            if bandit_state["redirections"]:
                st.markdown(f"**Redirections made:** {len(bandit_state['redirections'])}")
        else:
            st.markdown("Topic tracking will begin with first message.")


def _check_topic_adherence(client, concept, student_input):
    """Check if student input is related to the main topic."""
    try:
        system_prompt = f"""You are analyzing whether a student's input is related to the topic: {concept}.

Respond with only 'ON_TOPIC' or 'OFF_TOPIC' followed by a confidence score (0.0-1.0).

Consider related if the input:
- Directly asks about {concept}
- Discusses applications of {concept}
- Asks for examples or clarification about {concept}
- Mentions related concepts or subtopics
- Asks follow-up questions about the lesson

Consider off-topic if the input:
- Asks about completely unrelated subjects
- Personal questions not related to learning
- Random topics or casual conversation

Student input: {student_input}

Format: ON_TOPIC 0.9 or OFF_TOPIC 0.8"""

        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": student_input}
            ],
            temperature=0.3,
            max_tokens=20
        )
        
        add_token_usage(response)
        result = response.choices[0].message.content.strip()
        
        if "ON_TOPIC" in result:
            return {"is_on_topic": True, "confidence": 0.9}
        else:
            return {"is_on_topic": False, "confidence": 0.8}
            
    except Exception as e:
        # Default to on-topic if checking fails
        return {"is_on_topic": True, "confidence": 0.5}


def _get_teaching_decision(client, concept, student_input, topic_check):
    """Get teaching method decision using heuristics and topic adherence."""
    bandit_state = st.session_state.learning_bandit_state
    message_count = len([msg for msg in st.session_state.learning_messages if msg["role"] == "user"])
    
    # Record topic adherence
    bandit_state["topic_adherence"].append(topic_check["is_on_topic"])
    if not topic_check["is_on_topic"]:
        bandit_state["off_topic_count"] += 1
    
    # Simple heuristics for teaching method selection
    word_count = len(student_input.split())
    
    # Determine teaching method based on topic adherence
    if not topic_check["is_on_topic"]:
        method = "Direct Teaching"
        reasoning = f"Student went off-topic from {concept}. Redirecting back to main subject with direct instruction."
        bandit_state["redirections"].append({
            "turn": message_count,
            "input": student_input[:50] + "...",
            "timestamp": datetime.now()
        })
    elif message_count <= 2:
        method = "Direct Teaching"
        reasoning = f"Early learning stage for {concept}. Student needs foundational understanding through direct instruction."
    elif "how" in student_input.lower() or "why" in student_input.lower():
        method = "Direct Teaching"
        reasoning = f"Student asking conceptual questions about {concept}. Direct explanation will be most effective."
    elif "can you show me" in student_input.lower() or "example" in student_input.lower() or "practice" in student_input.lower():
        method = "Indirect Teaching"
        reasoning = f"Student requesting examples or practice with {concept}. Guided problem-solving approach will be more engaging."
    elif word_count > 20:
        method = "Indirect Teaching"
        reasoning = f"Detailed student response shows readiness for interactive learning. Using step-by-step problem solving."
    else:
        method = "Direct Teaching"
        reasoning = f"Brief student response indicates need for clear, direct instruction on {concept}."
    
    teaching_reasoning = {
        "student_analysis": f"Message {message_count}: {word_count} words, {'on-topic' if topic_check['is_on_topic'] else 'OFF-TOPIC'}, learning {concept}",
        "method": method,
        "reasoning": reasoning,
        "topic_adherence": topic_check,
        "timestamp": datetime.now()
    }
    
    # Store the decision
    bandit_state["decisions"].append(method)
    bandit_state["reasoning"].append(teaching_reasoning)
    bandit_state["current_method"] = method
    
    return teaching_reasoning


def _generate_teaching_response(client, concept, student_input, teaching_decision, topic_check):
    """Generate teaching response based on selected method and topic adherence."""
    method = teaching_decision["method"]
    
    # If off-topic, generate redirection response
    if not topic_check["is_on_topic"]:
        return _generate_topic_redirection_response(client, concept, student_input)
    
    if method == "Direct Teaching":
        return _generate_direct_teaching_response(client, concept, student_input)
    else:
        return _generate_indirect_teaching_response(client, concept, student_input)


def _generate_topic_redirection_response(client, concept, student_input):
    """Generate response to redirect student back to the main topic."""
    system_prompt = f"""You are a teacher redirecting a student back to the main topic: {concept}.

The student has gone off-topic. Politely redirect them back to {concept} while:
- Acknowledging their input briefly
- Clearly stating we need to focus on {concept}
- Asking a specific question about {concept} to re-engage them
- Being firm but supportive about staying on topic

IMPORTANT: Keep your response to exactly 60-80 words. End with a question about {concept}. Stay within this limit to avoid being cut off.

Student's off-topic input: {student_input}"""

    response = client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Redirect student back to {concept} from: {student_input}"}
        ],
        temperature=0.7,
        max_tokens=100
    )
    
    add_token_usage(response)
    return response.choices[0].message.content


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
    """Legacy function - now redirects to teaching decision system."""
    # Check topic adherence
    topic_check = _check_topic_adherence(client, concept, user_prompt)
    
    # Get teaching decision
    teaching_decision = _get_teaching_decision(client, concept, user_prompt, topic_check)
    
    # Generate response based on teaching method
    return _generate_teaching_response(client, concept, user_prompt, teaching_decision, topic_check)