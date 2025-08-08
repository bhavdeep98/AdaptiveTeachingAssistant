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
        subject = st.session_state.get('current_subject', 'General')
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
        
        # Debug logging for decision engine
        decision_engine = st.session_state.get('learning_decision_engine')
        logger.info(f"Learning phase - Decision engine exists: {decision_engine is not None}")
        if decision_engine:
            logger.info(f"Learning phase - Decision engine algorithms: {list(decision_engine.algorithms.keys())}")
        
        # Ensure decision engine is initialized (should be done in session_utils)
        if 'learning_decision_engine' not in st.session_state:
            logger.warning("Decision engine not found in session state - this should be initialized in session_utils")
            # Fallback initialization
            embed_model = st.session_state.get('embed_model')
            if embed_model:
                engine = DecisionEngine(
                    embedding_model=embed_model,
                    context_dim=11,  # Based on ContextVector dimensions
                    algorithm_type="LinUCB"
                )
                st.session_state.learning_decision_engine = engine
                logger.info("Fallback decision engine initialization completed")
            else:
                st.session_state.learning_decision_engine = None
                logger.error("No embedding model available for decision engine")
        
        # Ensure required algorithm category is present
        if st.session_state.learning_decision_engine:
            try:
                if DecisionCategory.TEACHER_AI_DECISION not in st.session_state.learning_decision_engine.algorithms:
                    logger.warning("TEACHER_AI_DECISION not found in algorithms, resetting")
                    st.session_state.learning_decision_engine.reset()
            except Exception as e:
                logger.error(f"Error ensuring algorithm category: {e}")
                # Best effort recovery
                pass

        # Warm start decision engine from persisted events (best-effort)
        try:
            from shared_database import UserDatabase
            if st.session_state.get('authenticated') and st.session_state.get('username') and st.session_state.learning_decision_engine:
                db = UserDatabase()
                
                # Load algorithm state first
                st.session_state.learning_decision_engine.load_algorithm_state_from_db(
                    db, st.session_state.username, subject, concept, DecisionCategory.TEACHER_AI_DECISION
                )
                
                # Then load historical events for additional context
                events = db.load_policy_events(
                    username=st.session_state.username,
                    subject=subject,
                    topic=concept,
                    category=DecisionCategory.TEACHER_AI_DECISION.value,
                    limit=500
                )
                if events:
                    # Replay events to update algorithm
                    for evt in events:
                        ctx_fields = evt.get('context_fields', {})
                        context_vector = ContextVector(
                            gpa=ctx_fields.get('gpa', 3.0),
                            past_grades_subject=ctx_fields.get('past_grades_subject', 75.0),
                            past_grades_category=ctx_fields.get('past_grades_category', 75.0),
                            consecutive_days_study=ctx_fields.get('consecutive_days_study', 1),
                            total_study_time=ctx_fields.get('total_study_time', 1.0),
                            preferred_learning_style=ctx_fields.get('preferred_learning_style', 'mixed'),
                            attention_span=ctx_fields.get('attention_span', 30),
                            previous_success_rate=ctx_fields.get('previous_success_rate', 0.75),
                            motivation_level=ctx_fields.get('motivation_level', 7),
                            time_of_day=ctx_fields.get('time_of_day', 12),
                            day_of_week=ctx_fields.get('day_of_week', 1)
                        )
                        reward = evt.get('reward')
                        if reward is not None:
                            st.session_state.learning_decision_engine.update_with_feedback(
                                DecisionCategory.TEACHER_AI_DECISION,
                                evt['arm_index'],
                                context_vector,
                                evt.get('learning_score', 70.0),
                                evt.get('cost', 0.01),
                                evt.get('time_spent', 1.0)
                            )
                    logger.info(f"Warm-started decision engine with {len(events)} historical events")
        except Exception as e:
            logger.error(f"Error during warm start: {e}")
        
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
            # Suggest resume point based on least explored subtopic (if any)
            try:
                subject = st.session_state.get('current_subject', 'General')
                if st.session_state.get('authenticated') and st.session_state.get('username'):
                    db = UserDatabase()
                    subtopic_stats = db.get_subtopic_progress(st.session_state.username, subject, concept)
                    if subtopic_stats:
                        # Choose least explored by (knowledge_score asc, time_spent asc)
                        def score_item(item):
                            s = item[1]
                            return (s.get('knowledge_score', 0.0), s.get('time_spent', 0.0))
                        least = sorted(subtopic_stats.items(), key=score_item)[0]
                        st.info(f"📌 Resume from least explored subtopic: {least[0]}")
                        if st.button("Resume here", key="resume_least_explored"):
                            st.session_state.resume_subtopic = least[0]
                            # Prefer deep dive for resuming
                            _start_conversation_with_strategy(client, concept, materials_context, "deep_dive", logger)
                            st.rerun()
            except Exception:
                pass
            # Display learning strategy options before starting conversation
            _display_learning_strategy_options(client, concept, materials_context, logger)
        
        # Display chat interface only if conversation has started
        if st.session_state.conversation_started:
            # Initialize learning tracking system
            if 'learning_tracking_system' not in st.session_state:
                from pages.utils.learning_tracking_system import LearningTrackingSystem
                st.session_state.learning_tracking_system = LearningTrackingSystem()
                
                # Add sample data for demonstration if no real data exists
                if not st.session_state.get('authenticated') or not st.session_state.get('username'):
                    # Add sample data for demonstration
                    sample_data = {
                        "Basic Concepts": {
                            'knowledge_score': 85.0,
                            'time_spent': 20.0,
                            'interactions': 12,
                            'last_updated': '2024-01-15T10:30:00Z'
                        },
                        "Advanced Topics": {
                            'knowledge_score': 45.0,
                            'time_spent': 8.0,
                            'interactions': 5,
                            'last_updated': '2024-01-15T09:00:00Z'
                        },
                        "Practical Applications": {
                            'knowledge_score': 70.0,
                            'time_spent': 15.0,
                            'interactions': 8,
                            'last_updated': '2024-01-15T11:00:00Z'
                        }
                    }
                    
                    for subtopic, data in sample_data.items():
                        st.session_state.learning_tracking_system.update_progress(subtopic, data)
                    
                    logger.info("Added sample data for demonstration")
            
            # Load existing progress data
            try:
                if st.session_state.get('authenticated') and st.session_state.get('username'):
                    from shared_database import UserDatabase
                    db = UserDatabase()
                    subject = st.session_state.get('current_subject', 'General')
                    subtopic_stats = db.get_subtopic_progress(st.session_state.username, subject, concept)
                    
                    # Update learning tracking system with existing data
                    for subtopic, stats in subtopic_stats.items():
                        st.session_state.learning_tracking_system.update_progress(subtopic, stats)
                    
                    # Debug: Log the number of subtopics loaded
                    logger.info(f"Loaded {len(subtopic_stats)} subtopics for learning tracking system")
                else:
                    logger.info("User not authenticated, skipping progress loading")
            except Exception as e:
                logger.error(f"Error loading existing progress: {e}")
            
            # Two-column layout with tabs for right panel
            col1, col2 = st.columns([2, 1])
            
            with col1:
                _render_learning_interface(client, concept, logger)
            
            with col2:
                # Right panel with tabs for teaching analysis and mind map
                tab1, tab2 = st.tabs(["🎓 Teaching Analysis", "🧠 Learning Mind Map"])
                
                with tab1:
                    # Original teaching analysis panel
                    _render_teaching_panel(client, concept, logger)
                
                with tab2:
                    # New mind map panel
                    from pages.utils.mind_map_panel import MindMapPanel
                    mind_map_panel = MindMapPanel(st.session_state.learning_tracking_system)
                    mind_map_panel.render()
        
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
        focus_note = ""
        if st.session_state.get('resume_subtopic'):
            focus_note = f"\n\nFocus first on subtopic: {st.session_state.resume_subtopic}"
        teacher_intro = _generate_deep_dive_intro(client, concept + focus_note, materials_context)
        # Set current focus subtopic for progress tracking
        if st.session_state.get('resume_subtopic'):
            st.session_state.current_focus_subtopic = st.session_state.resume_subtopic
        # When entering deep dive, load subtopics learned so far and display mind map
        try:
            subject = st.session_state.get('current_subject', 'General')
            if st.session_state.get('authenticated') and st.session_state.get('username'):
                db = UserDatabase()
                subtopic_stats = db.get_subtopic_progress(st.session_state.username, subject, concept)
                if subtopic_stats:
                    # Update learning tracking system with existing data
                    if 'learning_tracking_system' in st.session_state:
                        for subtopic, stats in subtopic_stats.items():
                            st.session_state.learning_tracking_system.update_progress(subtopic, stats)
                    
                    with st.expander("🧭 Mind Map • Subtopics Progress", expanded=True):
                        # Simple textual mind map listing by progress
                        st.caption("Tracked by time, interactions, and knowledge score")
                        for sub, stats in subtopic_stats.items():
                            st.markdown(f"- **{sub}** · ⏱️ {int(stats['time_spent'])}m · 💬 {stats['interactions']} · 🎓 {int(stats['knowledge_score'])}/100")
        except Exception:
            pass
    elif strategy == "question_mode":
        # Generate a question-prompting approach
        teacher_intro = _generate_question_mode_intro(concept, materials_context)
    
    # Add the introduction to messages and start conversation
    st.session_state.learning_messages.append({"role": "assistant", "content": teacher_intro})
    st.session_state.conversation_started = True
    logger.info(f"Learning conversation started with strategy: {strategy}")


def _generate_study_plan_intro(client, concept, materials_context):
    """Generate introduction for study plan strategy."""
    teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
    ti_block = f"\n\n<teacher_instructions>\n{teacher_instructions}\n</teacher_instructions>\n" if teacher_instructions else ""
    system_prompt = f"""You are a professional teacher creating a structured study plan for a student learning {concept}.{ti_block}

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
    teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
    ti_block = f"\n\n<teacher_instructions>\n{teacher_instructions}\n</teacher_instructions>\n" if teacher_instructions else ""
    system_prompt = f"""You are a knowledgeable teacher beginning a comprehensive lesson on {concept}.{ti_block}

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
    teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
    ti_sentence = f"Teacher guidance to follow: {teacher_instructions}\n\n" if teacher_instructions else ""
    materials_note = ""
    if materials_context and materials_context != "No additional materials provided.":
        materials_note = "I see you've provided learning materials - I'll incorporate them into our discussion as appropriate. "
    
    return f"""Welcome to our question-driven learning session on **{concept}**.

{ti_sentence}{materials_note}This approach allows you to guide our discussion based on your curiosity and learning needs. Please feel free to ask any questions, from basic concepts to advanced applications.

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
    subject = st.session_state.get('current_subject', 'General')
    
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

        # Track time spent since last turn for the current focus subtopic
        try:
            if st.session_state.get('authenticated') and st.session_state.get('username'):
                subject_local = st.session_state.get('current_subject', 'General')
                if 'last_turn_time' in st.session_state:
                    delta_min = max(0.0, (datetime.now() - st.session_state.last_turn_time).total_seconds() / 60.0)
                else:
                    delta_min = 0.5
                st.session_state.last_turn_time = datetime.now()
                focus_sub = st.session_state.get('current_focus_subtopic')
                if focus_sub:
                    db = UserDatabase()
                    db.upsert_subtopic_progress(st.session_state.username, subject_local, concept, focus_sub, add_time_minutes=delta_min, add_interactions=1)
                    
                    # Update learning tracking system
                    if 'learning_tracking_system' in st.session_state:
                        # Get current progress for this subtopic
                        current_progress = db.get_subtopic_progress(
                            st.session_state.username, subject_local, concept
                        ).get(focus_sub, {})
                        
                        # Update the learning tracking system
                        st.session_state.learning_tracking_system.update_progress(focus_sub, current_progress)
        except Exception:
            pass
        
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
                        
                    # Make decision using the teaching category (ensure category exists)
                    try:
                        logger.info("Starting decision making process...")
                        if DecisionCategory.TEACHER_AI_DECISION not in decision_engine.algorithms:
                            logger.warning("TEACHER_AI_DECISION not in algorithms, resetting")
                            decision_engine.reset()
                        
                        logger.info("Making decision with decision engine...")
                        arm_index, decision_name, cost = decision_engine.make_decision(
                            DecisionCategory.TEACHER_AI_DECISION,  # Use this category for teaching decisions
                            context_vector
                        )
                        logger.info(f"Decision made: Arm {arm_index}, Name: {decision_name}, Cost: ${cost:.3f}")
                        
                        # Generate decision reasoning
                        decision_reasoning = decision_engine.generate_decision_reasoning(
                            DecisionCategory.TEACHER_AI_DECISION, context_vector, arm_index, decision_name, cost
                        )
                        
                        # Generate response based on decision
                        if arm_index == 0:
                            response_content = _generate_direct_teaching_response(client, concept, prompt)
                            chosen_method = "Direct Teaching"
                        else:
                            response_content = _generate_indirect_teaching_response(client, concept, prompt)
                            chosen_method = "Indirect Teaching"
                        
                        # Store decision for reward feedback later
                        st.session_state._last_learning_decision = {
                            "arm_index": arm_index,
                            "decision_name": decision_name,
                            "cost": cost,
                            "reasoning": decision_reasoning,
                            "context_vector": context_vector.to_dict()
                        }
                        
                        # Debug logging
                        logger.info(f"Decision made: Arm {arm_index}, Method: {chosen_method}, Cost: ${cost:.3f}")
                        logger.info(f"Decision reasoning: {decision_reasoning}")

                        # Append to in-session decision history
                        if 'learning_decisions' not in st.session_state:
                            st.session_state.learning_decisions = []
                        st.session_state.learning_decisions.append({
                            "timestamp": datetime.now(),
                            "arm_index": arm_index,
                            "method": chosen_method,
                            "decision_name": decision_name,
                            "cost": cost
                        })
                        
                    except Exception as e:
                        logger.error(f"Error in decision making: {e}")
                        # Fallback response
                        response_content = _generate_direct_teaching_response(client, concept, prompt)
                
                st.markdown(response_content)
                
                # Add TTS button for the response
                message_count = len(st.session_state.learning_messages)
                unique_key = f"learning_msg_{message_count}_{hash(response_content[:50])}"
                add_simple_tts_button(response_content, client, unique_key)
        
        st.session_state.learning_messages.append({"role": "assistant", "content": response_content})
        logger.info("Teaching response generated and added to conversation")

        # Persist policy event for warm start across sessions
        try:
            if st.session_state.get('authenticated') and st.session_state.get('username') and st.session_state.get('_last_learning_decision'):
                last = st.session_state._last_learning_decision
                # Basic proxy metrics
                learning_score = 70.0  # could later use assessment feedback
                time_spent = 1.0
                context_fields = {
                    'gpa': 3.0,
                    'past_grades_subject': 75.0,
                    'past_grades_category': 75.0,
                    'consecutive_days_study': 1,
                    'total_study_time': 1.0,
                    'preferred_learning_style': 'mixed',
                    'attention_span': 30,
                    'previous_success_rate': 0.75,
                    'motivation_level': 7,
                    'time_of_day': datetime.now().hour,
                    'day_of_week': datetime.now().weekday()
                }
                
                # Prepare conversation context for analysis
                conversation_context = {
                    'session_id': st.session_state.get('conversation_id', 'unknown'),
                    'message_count': len(st.session_state.learning_messages),
                    'conversation_history': st.session_state.learning_messages[-5:] if st.session_state.learning_messages else [],
                    'current_focus_subtopic': st.session_state.get('current_focus_subtopic', ''),
                    'strategy_used': st.session_state.get('learning_strategy', 'unknown')
                }
                
                db = UserDatabase()
                db.save_policy_event(
                    username=st.session_state.username,
                    subject=subject,
                    topic=concept,
                    category=DecisionCategory.TEACHER_AI_DECISION.value,
                    arm_index=int(last['arm_index']),
                    decision_name=str(last.get('decision_name') or ''),
                    cost=float(last.get('cost') or 0.01),
                    learning_score=learning_score,
                    time_spent=time_spent,
                    reward=None,
                    context_fields=context_fields,
                    conversation_context=conversation_context,
                    decision_reasoning=last.get('reasoning', '')
                )
                
                # Save conversation context for detailed analysis
                db.save_conversation_context(
                    username=st.session_state.username,
                    subject=subject,
                    topic=concept,
                    session_id=st.session_state.get('conversation_id', 'unknown'),
                    message_index=len(st.session_state.learning_messages),
                    student_input=prompt,
                    ai_response=response_content,
                    context_vector=last.get('context_vector', {}),
                    decision_metadata=last
                )
                
                # Save algorithm state for complete persistence
                decision_engine.save_algorithm_state_to_db(
                    db, st.session_state.username, subject, concept, DecisionCategory.TEACHER_AI_DECISION
                )
                # Update subtopic progress heuristically by scanning response for subtopic mentions
                try:
                    from pages.learning_system import get_subtopics_for_concept
                except Exception:
                    get_subtopics_for_concept = None
                if get_subtopics_for_concept:
                    subtopics_text = get_subtopics_for_concept(client, concept, grade_level=10) or ""
                    # Extract subtopics from the numbered list
                    subtopics = []
                    for line in (subtopics_text.splitlines() if isinstance(subtopics_text, str) else []):
                        line = line.strip()
                        if line and (line[0].isdigit() and '.' in line):
                            subtopics.append(line.split('.', 1)[1].strip())
                    # Increment interactions and time for any subtopic keyword found in prompt/response
                    text_blob = f"{prompt}\n{response_content}".lower()
                    for sub in subtopics[:10]:
                        if sub and any(tok in text_blob for tok in sub.lower().split()[:2]):
                            db.upsert_subtopic_progress(
                                username=st.session_state.username,
                                subject=subject,
                                topic=concept,
                                subtopic=sub,
                                add_time_minutes=1.0,
                                add_interactions=1,
                                knowledge_score=None
                            )
                            
                            # Update learning tracking system
                            if 'learning_tracking_system' in st.session_state:
                                # Get current progress for this subtopic
                                current_progress = db.get_subtopic_progress(
                                    st.session_state.username, subject, concept
                                ).get(sub, {})
                                
                                # Update the learning tracking system
                                st.session_state.learning_tracking_system.update_progress(sub, current_progress)
        except Exception:
            # Non-fatal
            pass
        st.rerun()


def _display_learning_continuity_info(client, concept, logger):
    """Display information about learning continuity across sessions."""
    try:
        subject = st.session_state.get('current_subject', 'General')
        if st.session_state.get('authenticated') and st.session_state.get('username'):
            db = UserDatabase()
            
            # Load algorithm state info
            algorithm_state = db.load_algorithm_state(
                st.session_state.username, subject, concept, DecisionCategory.TEACHER_AI_DECISION.value
            )
            
            # Load recent policy events
            recent_events = db.load_policy_events(
                st.session_state.username, subject, concept, 
                DecisionCategory.TEACHER_AI_DECISION.value, limit=10
            )
            
            # Load conversation context
            contexts = db.load_conversation_context(
                st.session_state.username, subject, concept, limit=5
            )
            
            with st.expander("🔄 Learning Continuity", expanded=False):
                st.markdown("**Persistent Learning Policy**")
                
                if algorithm_state:
                    st.success(f"✅ Algorithm state loaded: {algorithm_state['algorithm_type']}")
                    st.caption(f"Arm count: {algorithm_state['arm_count']} | Feature dimension: {algorithm_state['feature_dimension']}")
                else:
                    st.info("🆕 Starting fresh learning policy for this topic")
                
                if recent_events:
                    st.markdown(f"**Recent Learning History: {len(recent_events)} events**")
                    # Show recent decisions
                    for evt in recent_events[-3:]:
                        method = "Direct Teaching" if evt['arm_index'] == 0 else "Indirect Teaching"
                        st.caption(f"• {method} | ${evt.get('cost', 0):.3f} | {evt.get('created_at', '')[:10]}")
                else:
                    st.caption("No previous learning history for this topic")
                
                if contexts:
                    st.markdown(f"**Conversation Context: {len(contexts)} messages tracked**")
                    st.caption("Full conversation history maintained for context-aware decisions")
                else:
                    st.caption("No conversation context available")
                
                # Show decision engine status
                decision_engine = st.session_state.get('learning_decision_engine')
                if decision_engine:
                    try:
                        stats = decision_engine.get_arm_statistics(DecisionCategory.TEACHER_AI_DECISION)
                        if stats and stats.get('total_pulls', 0) > 0:
                            st.markdown("**Current Learning Progress:**")
                            st.caption(f"Total decisions: {stats['total_pulls']}")
                            arm_pulls = stats.get('arm_pulls', [0, 0])
                            avg_rewards = stats.get('avg_rewards', [0.0, 0.0])
                            st.caption(f"Direct Teaching: {arm_pulls[0]} uses, avg reward: {avg_rewards[0]:.3f}")
                            st.caption(f"Indirect Teaching: {arm_pulls[1]} uses, avg reward: {avg_rewards[1]:.3f}")
                    except Exception:
                        pass
    except Exception as e:
        logger.error(f"Error displaying learning continuity info: {e}")


def _render_teaching_panel(client, concept, logger):
    """Render the right column teaching analysis panel using new components."""
    # Create a scrollable container for the teaching analysis
    with st.container(height=600):
        st.markdown("### 🎓 Teaching Analysis")
        
        # Display learning continuity information
        _display_learning_continuity_info(client, concept, logger)
        
        # Get systems from session state
        decision_engine = st.session_state.get('learning_decision_engine')
        topic_system = st.session_state.get('topic_adherence_system')
        
        # Show latest decision if available (simplified for main decision engine)
        if decision_engine:
            # Get the last decision from session state
            last_decision = st.session_state.get('_last_learning_decision')
            logger.info(f"Teaching panel - Decision engine exists: {decision_engine is not None}")
            logger.info(f"Teaching panel - Last decision: {last_decision}")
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
                    
                    # Show decision reasoning
                    if 'reasoning' in last_decision:
                        st.markdown("**Decision Reasoning:**")
                        st.info(last_decision['reasoning'])
                    
                    # Show context vector analysis
                    if 'context_vector' in last_decision:
                        st.markdown("**Student Context:**")
                        context = last_decision['context_vector']
                        context_display = []
                        for key, value in context.items():
                            if isinstance(value, float):
                                context_display.append(f"{key}: {value:.2f}")
                            else:
                                context_display.append(f"{key}: {value}")
                        st.caption(" | ".join(context_display))
                    
                    # Show algorithm statistics
                    try:
                        stats = decision_engine.get_arm_statistics(DecisionCategory.TEACHER_AI_DECISION)
                        if stats:
                            st.markdown("**Algorithm Statistics:**")
                            st.caption(f"Total pulls: {stats.get('total_pulls', 0)}")
                            arm_pulls = stats.get('arm_pulls', [0, 0])
                            avg_rewards = stats.get('avg_rewards', [0.0, 0.0])
                            st.caption(f"Direct Teaching: {arm_pulls[0]} pulls, avg reward: {avg_rewards[0]:.3f}")
                            st.caption(f"Indirect Teaching: {arm_pulls[1]} pulls, avg reward: {avg_rewards[1]:.3f}")
                    except Exception:
                        pass
            else:
                st.info("No recent teaching decisions available")
        
        # Conversation Context Analysis
        with st.container():
            st.markdown("#### 💬 Conversation Context")
            try:
                subject_local = st.session_state.get('current_subject', 'General')
                if st.session_state.get('authenticated') and st.session_state.get('username'):
                    db = UserDatabase()
                    # Load recent conversation context
                    contexts = db.load_conversation_context(
                        username=st.session_state.username,
                        subject=subject_local,
                        topic=concept,
                        session_id=st.session_state.get('conversation_id', 'unknown'),
                        limit=10
                    )
                    
                    if contexts:
                        st.caption(f"Recent conversation context ({len(contexts)} messages)")
                        for ctx in contexts[-3:]:  # Show last 3 messages
                            with st.expander(f"Message {ctx['message_index']}", expanded=False):
                                st.markdown(f"**Student:** {ctx['student_input'][:100]}...")
                                st.markdown(f"**AI Response:** {ctx['ai_response'][:100]}...")
                                if ctx['decision_metadata']:
                                    decision = ctx['decision_metadata']
                                    st.caption(f"Decision: {decision.get('decision_name', 'Unknown')} | Cost: ${decision.get('cost', 0):.3f}")
                    else:
                        st.caption("No conversation context available")
            except Exception as e:
                st.caption(f"Error loading conversation context: {e}")
        
        # Decision history timeline
        with st.container():
            st.markdown("#### 🗂️ Learning Policy")
            st.caption("Contextual bandit with 2 arms: Direct Teaching vs Indirect Teaching")
            import pandas as pd
            rows = []
            # Past decisions from DB
            try:
                subject_local = st.session_state.get('current_subject', 'General')
                if st.session_state.get('authenticated') and st.session_state.get('username'):
                    db = UserDatabase()
                    past = db.load_policy_events(
                        username=st.session_state.username,
                        subject=subject_local,
                        topic=concept,
                        category=DecisionCategory.TEACHER_AI_DECISION.value,
                        limit=50
                    )
                    for evt in past:
                        rows.append({
                            "Time": str(evt.get('created_at', '')),
                            "Arm": evt.get('arm_index', 0),
                            "Action": "Direct Teaching" if int(evt.get('arm_index', 0)) == 0 else "Indirect Teaching",
                            "Decision": evt.get('decision_name', ''),
                            "Cost": f"${float(evt.get('cost', 0.0)):.3f}",
                            "Source": "History"
                        })
            except Exception:
                pass
            # Session decisions
            for item in list(st.session_state.get('learning_decisions', []))[-20:][::-1]:
                when = item.get("timestamp")
                rows.append({
                    "Time": when.strftime("%H:%M:%S") if when else "",
                    "Arm": item.get("arm_index", 0),
                    "Action": item.get("method", ""),
                    "Decision": item.get("decision_name", ""),
                    "Cost": f"${item.get('cost', 0.0):.3f}",
                    "Source": "This Session"
                })
            if rows:
                st.table(pd.DataFrame(rows, columns=["Time","Arm","Action","Decision","Cost","Source"]))
            else:
                st.caption("No decisions taken yet.")
        
        # Show topic adherence using new system
        if topic_system:
            try:
                topic_system.render_adherence_dashboard()
            except Exception as e:
                logger.error(f"Error rendering topic adherence dashboard: {e}")
                st.info("Topic adherence analytics not available")
        else:
            st.info("Topic adherence system not available")

        # Teacher instructions control (applies immediately)
        st.markdown("---")
        st.markdown("#### 🧑‍🏫 Teacher Instructions for Agent")
        current_instructions = st.session_state.get('teacher_instructions', '')
        new_instructions = st.text_area(
            "Enter guidance that the agent must follow (style, constraints, dos/don'ts):",
            value=current_instructions,
            height=120,
            key="teacher_instructions_input"
        )
        apply_col1, apply_col2 = st.columns([1,3])
        with apply_col1:
            if st.button("Apply", key="apply_teacher_instructions"):
                st.session_state.teacher_instructions = new_instructions.strip()
                st.success("Instructions applied to the agent.")
                st.rerun()


# These functions are no longer needed since we're using the main decision engine


# Legacy functions removed - now using new component systems


def _generate_direct_teaching_response(client, concept, student_input):
    """Generate direct teaching response (lectures, storytelling, discussions)."""
    teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
    ti_block = f"\n\n<teacher_instructions>\n{teacher_instructions}\n</teacher_instructions>\n" if teacher_instructions else ""
    system_prompt = f"""You are a knowledgeable teacher providing direct instruction about {concept}.{ti_block}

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
    teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
    ti_block = f"\n\n<teacher_instructions>\n{teacher_instructions}\n</teacher_instructions>\n" if teacher_instructions else ""
    system_prompt = f"""You are a teacher using guided discovery for {concept}.{ti_block}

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