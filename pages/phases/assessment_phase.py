import streamlit as st
import numpy as np
from datetime import datetime
from openai import OpenAI
from sentence_transformers import SentenceTransformer

# Import utilities
from pages.utils.logging_config import get_phase_logger
from pages.phases.utils.ai_functions import add_token_usage
from pages.phases.utils.session_utils import initialize_assessment_session
from pages.phases.utils.text_to_speech import add_simple_tts_button, render_tts_settings, auto_generate_tts_if_enabled

# Import new components
from pages.phases.utils.topic_adherence_system import TopicAdherenceSystem
# Use the main decision engine instead of the utils one
from decision_engine import DecisionEngine, DecisionCategory, ContextVector

def initialize_debate_session():
    """Initialize enhanced session state variables for the debate-based assessment."""
    
    # Basic assessment variables
    initialize_assessment_session()
    
    # Debate state management
    if 'debate_state' not in st.session_state:
        st.session_state.debate_state = {
            # Conversation tracking
            "current_turn": 0,  # 0-5
            "last_speaker": None,  # "student" | "agent" | "moderator"
            "conversation_history": [],
            "max_turns": 5,
            "original_max_turns": 5,  # Track original limit
            "extensions_count": 0,  # Track how many times extended
            
            # Student performance tracking
            "argument_quality_scores": [],
            "engagement_level": 0.5,  # 0-1 scale
            "topic_mastery_progression": [],
            
            # Assessment flow
            "debate_phase": "exploration",  # "exploration" | "analysis" | "synthesis"
            "key_concepts_covered": [],
            "misconceptions_identified": [],
            
            # Teacher moderator
            "moderator_decisions": [],
            "moderator_reasoning": [],
        }
    
            # Initialize new component systems for assessment
        concept = st.session_state.get('current_concept', 'Assessment Topic')
        
        if 'assessment_topic_system' not in st.session_state:
            try:
                st.session_state.assessment_topic_system = TopicAdherenceSystem(
                    main_topic=concept,
                    lookback_window=4,  # Shorter window for assessment
                    drift_threshold=0.5,  # More strict for assessment
                    steering_threshold=0.3,
                    auto_steer=True
                )
            except Exception as e:
                logger.error(f"Failed to initialize Assessment TopicAdherenceSystem: {e}")
                st.session_state.assessment_topic_system = None
    
    if 'assessment_decision_engine' not in st.session_state:
        # Create decision engine for assessment using the main decision engine
        embed_model = st.session_state.get('embed_model')
        if embed_model:
            engine = DecisionEngine(
                embedding_model=embed_model,
                context_dim=11,  # Based on ContextVector dimensions
                algorithm_type="LinUCB"
            )
            st.session_state.assessment_decision_engine = engine
        else:
            st.session_state.assessment_decision_engine = None
    
    # Legacy bandit state for backward compatibility
    if 'bandit_state' not in st.session_state:
        n_arms = 3
        n_features = 10
        st.session_state.bandit_state = {
            "actions": ["Continue Assessment", "Provide Scaffolding", "Challenge Deeper"],
            "n_arms": n_arms,
            "n_features": n_features,
            "alpha": 1.0,
            "A_matrices": [np.identity(n_features) for _ in range(n_arms)],
            "b_vectors": [np.zeros(n_features) for _ in range(n_arms)],
            "action_history": [],
            "context_history": [],
            "rewards": []
        }
        
    # Initialize sentence transformer separately with error handling
    if 'embed_model' not in st.session_state:
        try:
            st.session_state.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            st.warning(f"Could not load sentence transformer model: {e}")
            st.session_state.embed_model = None
    
    # Assessment conversation messages
    if 'assessment_conversation' not in st.session_state:
        st.session_state.assessment_conversation = []
    
    if 'assessment_conversation_started' not in st.session_state:
        st.session_state.assessment_conversation_started = False

def execute_assessment_phase():
    """
    Execute the debate-based assessment phase of the learning system.
    
    Returns:
        str: Next state name ('FINAL_REPORT' if assessment complete, None otherwise)
    """
    logger = get_phase_logger('assessment')
    logger.info("Entering debate-based assessment phase")
    
    try:
        # Get concept first
        concept = st.session_state.current_concept
        logger.info(f"Assessment for concept: {concept}")
        
        st.header("3. 🎯 Knowledge Gap Assessment")
        
        # Display the topic being assessed
        st.markdown(f"### 📚 **Topic:** {concept}")
        st.markdown("I'll challenge your understanding with different perspectives to see how well you grasp the concept.")
        st.markdown("---")
        
        # Get OpenAI client from session state
        client = st.session_state.get('openai_client')
        if not client:
            st.error("Please enter your OpenAI API key in the sidebar to continue.")
            st.stop()
        
        # Initialize assessment session variables
        initialize_debate_session()
        
        # Start assessment if not already started
        if not st.session_state.assessment_conversation_started:
            _initialize_assessment_conversation(client, concept)
            st.session_state.assessment_conversation_started = True
            logger.info("Assessment conversation started")
        
        # Two-column layout
        col1, col2 = st.columns([2, 1])
        
        with col1:
            _render_assessment_interface(client, concept, logger)
        
        with col2:
            _render_moderator_panel(client, concept, logger)
        
        # Add space before completion section  
        st.markdown("---")
        
        # Assessment completion section
        assessment_state = st.session_state.debate_state
        conversation_count = len([msg for msg in st.session_state.assessment_conversation if msg["role"] == "user"])
        
        if conversation_count == 0:
            st.info("💬 Share your thoughts about the topic above to begin the assessment!")
        elif assessment_state["current_turn"] >= assessment_state["max_turns"]:
            # Assessment complete - show options
            st.success("🎉 Assessment Complete! You've engaged well with the challenging questions.")
            
            # Show extension statistics if any extensions have been used
            if assessment_state["extensions_count"] > 0:
                st.info(f"📊 Session extended {assessment_state['extensions_count']} time(s) • Total questions: {assessment_state['current_turn']}")
            
            col1, col2, col3 = st.columns([2, 1, 1])
            
            with col1:
                st.info("🎯 Great job working through the assessment! Ready to see your learning report?")
            
            with col2:
                # Extend session button
                if st.button("🔄 Extend Session", type="secondary", help="Add 5 more questions to continue the assessment"):
                    # Extend the session
                    assessment_state["max_turns"] += 5
                    assessment_state["extensions_count"] += 1
                    
                    logger.info(f"Assessment session extended - new max_turns: {assessment_state['max_turns']}, extensions: {assessment_state['extensions_count']}")
                    st.success(f"✨ Session extended! You now have {assessment_state['max_turns'] - assessment_state['current_turn']} more questions.")
                    st.rerun()
            
            with col3:
                if st.button("✅ View Final Report", type="primary", help="Move to final report"):
                    logger.info(f"Assessment phase completed - transitioning to final report (after {assessment_state['extensions_count']} extensions)")
                    return 'FINAL_REPORT'
        else:
            # Assessment in progress
            remaining_questions = assessment_state["max_turns"] - assessment_state["current_turn"]
            st.info(f"📊 Assessment in progress... {remaining_questions} more questions to go. Keep sharing your thoughts!")
        
        return None
        
    except Exception as e:
        logger.error(f"Error in assessment phase: {e}")
        st.error("An error occurred in the assessment phase. Please refresh the page.")
        return None


def _initialize_assessment_conversation(client, concept):
    """Initialize the assessment with a challenging question or position."""
    # Get context from learning phase
    learning_context = _get_learning_context()
    
    # Generate an actual challenging position from AI
    assessment_intro = _generate_assessment_challenge(client, concept, learning_context)
    
    # Add initial message to conversation (turn 0 since no student response yet)
    st.session_state.assessment_conversation.append({
        "role": "agent", 
        "content": assessment_intro,
        "turn": 0,
        "timestamp": datetime.now()
    })
    
    # Update debate state (start at turn 0, will increment to 1 on first student response)
    st.session_state.debate_state["current_turn"] = 0
    st.session_state.debate_state["last_speaker"] = "agent"
    st.session_state.debate_state["conversation_history"].append({
        "turn": 0,
        "speaker": "agent",
        "content": assessment_intro,
        "timestamp": datetime.now()
    })


def _render_assessment_interface(client, concept, logger):
    """Render the left column assessment interface."""
    st.markdown("### 💬 Assessment Conversation")
    
    # Show current turn and phase
    debate_state = st.session_state.debate_state
    
    # Build header with extension info
    phase_name = debate_state['debate_phase'].replace('_', ' ').title()
    header = f"**Question {debate_state['current_turn']}/{debate_state['max_turns']}** | Phase: {phase_name}"
    if debate_state.get("extensions_count", 0) > 0:
        header += f" | Extended {debate_state['extensions_count']}x"
    
    st.markdown(header)
    
    # Display assessment chat history
    for message in st.session_state.assessment_conversation:
        role = message["role"]
        turn = message.get('turn', 0)
        
        if role == "agent":
            role_icon = "🤖"
            role_name = "Assessment Agent"
            turn_display = "Initial Question" if turn == 0 else f"Turn {turn}"
        else:
            role_icon = "👨‍🎓"
            role_name = "You"
            turn_display = f"Turn {turn}"
        
        with st.chat_message(role, avatar=role_icon):
            st.markdown(f"**{role_name} ({turn_display}):**")
            st.markdown(message["content"])
            
            # Add TTS button for assistant messages
            if role == "assistant":
                unique_key = f"assessment_msg_{turn}_{hash(message['content'][:50])}"
                add_simple_tts_button(message["content"], client, unique_key)
    
    # Chat input for student
    if debate_state["current_turn"] < debate_state["max_turns"]:
        if prompt := st.chat_input("Share your thoughts and reasoning..."):
            _handle_student_input(client, concept, prompt, logger)
            st.rerun()


def _render_moderator_panel(client, concept, logger):
    """Render the right column moderator panel."""
    # Create a scrollable container for the assessment analysis
    with st.container(height=600):
        st.markdown("### 🎓 Assessment Analysis")
        
        debate_state = st.session_state.debate_state
        
        # Show current moderator decision if available
        if debate_state["moderator_reasoning"]:
            with st.container():
                st.markdown("#### 🧠 Teaching Decision")
                latest_reasoning = debate_state["moderator_reasoning"][-1]
                
                st.markdown("**Student Analysis:**")
                st.markdown(latest_reasoning.get("context_analysis", "Analyzing response..."))
                
                st.markdown("**Teaching Strategy:**")
                st.markdown(f"🎯 {latest_reasoning.get('action', 'Deciding approach...')}")
                
                st.markdown("**Reasoning:**")
                st.markdown(latest_reasoning.get("reasoning", "Processing..."))
        
        # Show assessment progress
        st.markdown("#### 📊 Assessment Progress")
        
        # Question progress
        progress = debate_state["current_turn"] / debate_state["max_turns"]
        st.progress(progress, text=f"Questions: {debate_state['current_turn']}/{debate_state['max_turns']}")
        
        # Extension information
        if debate_state["extensions_count"] > 0:
            st.markdown(f"**Extensions Used:** {debate_state['extensions_count']} (Original: {debate_state['original_max_turns']}, Current: {debate_state['max_turns']})")
        
        # Concepts explored
        if debate_state["key_concepts_covered"]:
            st.markdown("**Concepts Explored:**")
            for concept_covered in debate_state["key_concepts_covered"]:
                st.markdown(f"• {concept_covered}")
        
        # Use new component systems for analytics
        decision_engine = st.session_state.get('assessment_decision_engine')
        topic_system = st.session_state.get('assessment_topic_system')
        
        # Policy definition and decisions table for assessment
        st.markdown("#### 🗂️ Assessment Policies")
        st.caption("Each policy is a contextual bandit with 2 arms. Primary policy here: Continue vs Scaffolding vs Challenge (mapped to 2-arm decisions per turn)")
        # Build decisions-so-far table
        if 'assessment_decisions' in st.session_state and st.session_state.assessment_decisions:
            import pandas as pd
            rows = []
            for d in list(st.session_state.assessment_decisions)[-20:][::-1]:
                when = d.get('timestamp')
                rows.append({
                    "Time": when.strftime("%H:%M:%S") if when else "",
                    "Arm": d.get('arm_index', 0),
                    "Action": d.get('action', ''),
                    "Decision": d.get('decision_name', ''),
                    "Cost": f"${d.get('cost', 0.0):.3f}"
                })
            st.table(pd.DataFrame(rows))
        else:
            st.caption("No decisions taken yet.")
        
        # Show topic adherence using new system
        if topic_system:
            try:
                topic_system.render_adherence_dashboard()
            except Exception as e:
                logger.error(f"Error rendering assessment topic adherence dashboard: {e}")
                st.info("Topic adherence analytics not available")
        else:
            st.info("Topic adherence system not available")


def _handle_student_input(client, concept, prompt, logger):
    """Handle student input and generate appropriate response."""
    debate_state = st.session_state.debate_state
    
    # Safety check - don't allow input if we've reached max turns
    if debate_state["current_turn"] >= debate_state["max_turns"]:
        logger.warning("Attempted to handle input after max turns reached")
        return
    
    # Increment turn for student response only
    debate_state["current_turn"] += 1
    current_turn = debate_state["current_turn"]
    
    # Add student message
    student_message = {
        "role": "user",
        "content": prompt,
        "turn": current_turn,
        "timestamp": datetime.now()
    }
    st.session_state.assessment_conversation.append(student_message)
    
    # Update conversation history
    debate_state["conversation_history"].append({
        "turn": current_turn,
        "speaker": "student",
        "content": prompt,
        "timestamp": datetime.now()
    })
    
    debate_state["last_speaker"] = "student"
    
    logger.info(f"Student input (turn {current_turn}): {prompt[:100]}...")
    
    # Use new component systems
    topic_system = st.session_state.get('assessment_topic_system')
    decision_engine = st.session_state.assessment_decision_engine
    
    # Analyze topic adherence (with error handling)
    topic_analysis = None
    should_steer = False
    if topic_system:
        try:
            topic_analysis = topic_system.analyze_message_relevance(prompt, client)
            drift_analysis = topic_system.detect_topic_drift()
            should_steer = topic_system.should_auto_steer(topic_analysis, drift_analysis)
        except Exception as e:
            logger.error(f"Error in assessment topic adherence analysis: {e}")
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
    
    # Initialize moderator_decision to ensure it's always defined
    moderator_decision = {
        "action": "Continue Assessment",
        "reasoning": "Default decision",
        "confidence": 0.5
    }
    
    if should_steer and topic_system:
        # Auto-steer back to topic
        try:
            response_content = topic_system.generate_steering_response(client, prompt)
        except Exception as e:
            logger.error(f"Error generating assessment steering response: {e}")
            response_content = f"I'd like to get back to {concept}. What would you like to know about it?"
        
        # Update moderator decision for steering
        moderator_decision = {
            "action": "Topic Redirect",
            "reasoning": "Auto-steering back to topic",
            "confidence": 0.8
        }
        
        # Add to conversation
        debate_state["conversation"].append({
            "role": "assistant",
            "content": response_content,
            "timestamp": datetime.now(),
            "turn": current_turn,
            "action": "topic_redirect"
        })
    elif should_steer and not topic_system:
        # Fallback steering response
        response_content = f"I'd like to get back to {concept}. What would you like to know about it?"
        
        # Update moderator decision for steering
        moderator_decision = {
            "action": "Topic Redirect",
            "reasoning": "Fallback steering response",
            "confidence": 0.6
        }
        
        # Add to conversation
        debate_state["conversation"].append({
            "role": "assistant",
            "content": response_content,
            "timestamp": datetime.now(),
            "turn": current_turn,
            "action": "topic_redirect"
        })
    else:
        # Make assessment decision using the main decision engine
        if decision_engine:
            # Create context vector for assessment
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
            
            # Make decision using the assessment category (ensure category exists)
            try:
                if DecisionCategory.TEACHER_AI_DECISION not in decision_engine.algorithms:
                    decision_engine.reset()
            except Exception:
                pass
            arm_index, decision_name, cost = decision_engine.make_decision(
                DecisionCategory.TEACHER_AI_DECISION,  # Use this category for assessment decisions
                context_vector
            )
            
            # Map the decision to assessment actions
            if arm_index == 0:
                action = "Continue Assessment"
                reasoning = "AI chose to continue with current assessment approach"
            elif arm_index == 1:
                action = "Provide Scaffolding"
                reasoning = "AI chose to provide additional support"
            else:
                action = "Challenge Deeper"
                reasoning = "AI chose to increase challenge level"
            
            moderator_decision = {
                "action": action,
                "reasoning": reasoning,
                "confidence": 0.8  # Default confidence
            }
            
            # Store decision for reward feedback later
            st.session_state._last_assessment_decision = {
                "arm_index": arm_index,
                "decision_name": decision_name,
                "cost": cost
            }
        else:
            # Fallback decision
            moderator_decision = {
                "action": "Continue Assessment",
                "reasoning": "Fallback decision - continue assessment",
                "confidence": 0.5
            }
    
    # Agent responds at the same turn as the student (no turn increment for agent)
    if current_turn <= debate_state["max_turns"]:
        if moderator_decision["action"] == "Continue Assessment":
            # Continue with assessment questions
            agent_response = _generate_assessment_response(client, concept, prompt)
            _add_agent_response(agent_response, current_turn)
            
        elif moderator_decision["action"] == "Provide Scaffolding":
            # Provide scaffolding information
            scaffolding = _generate_scaffolding(client, concept, prompt)
            _add_agent_response(scaffolding, current_turn, is_scaffolding=True)
            
        elif moderator_decision["action"] == "Challenge Deeper":
            # Challenge student with deeper questions
            challenge = _generate_deeper_challenge(client, concept, prompt)
            _add_agent_response(challenge, current_turn, is_challenge=True)
        
        elif moderator_decision["action"] == "Topic Redirect":
            # Topic redirect response was already added to conversation above
            # No additional agent response needed
            pass
        
        # Record decision history for UI table
        if 'assessment_decisions' not in st.session_state:
            st.session_state.assessment_decisions = []
        st.session_state.assessment_decisions.append({
            "timestamp": datetime.now(),
            "arm_index": 0 if moderator_decision["action"] == "Continue Assessment" else 1,
            "action": moderator_decision["action"],
            "decision_name": st.session_state.get('_last_assessment_decision', {}).get('decision_name', ''),
            "cost": st.session_state.get('_last_assessment_decision', {}).get('cost', 0.0)
        })
    else:
        # Assessment complete - don't add agent response
        logger.info("Assessment complete - no agent response needed")
    
    # Update debate phase based on turn number
    _update_debate_phase()


def _get_learning_context():
    """Get context from the learning phase for debate continuity."""
    learning_context = ""
    if st.session_state.get('learning_messages'):
        recent_messages = st.session_state.learning_messages[-3:]  # Last 3 messages
        learning_context = "\n".join([f"{m['role']}: {m['content']}" for m in recent_messages])
    return learning_context


def _generate_assessment_challenge(client, concept, learning_context):
    """Generate an AI-powered initial assessment challenge."""
    teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
    ti_block = f"\n\n<teacher_instructions>\n{teacher_instructions}\n</teacher_instructions>\n" if teacher_instructions else ""
    
    try:
        system_prompt = f"""You are an expert teacher assessing a student's understanding of {concept}.{ti_block}

Your goal is to present a thoughtful question or challenging perspective that will reveal how well the student truly understands this concept.

Based on this learning context from previous conversations:
{learning_context}

Create an engaging opening assessment that:
- Presents a specific scenario, question, or perspective about {concept}
- Challenges their thinking without being intimidating
- Is designed to reveal their depth of understanding
- Feels natural and conversational
- Ends with a clear question for them to respond to

IMPORTANT: Keep your response to exactly 60-80 words. End with a complete question. Stay within this limit to avoid being cut off."""
        
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Create an assessment challenge for {concept}"}
            ],
            temperature=0.7,
            max_tokens=100
        )
        
        add_token_usage(response)
        return response.choices[0].message.content
        
    except Exception as e:
        # Fallback if AI generation fails
        return f"""Great! Now I'd like to assess your understanding of **{concept}**. 

Let me start with a challenging scenario: Can you think of a situation where {concept} might not work as expected or where there might be limitations? 

Share your thoughts and reasoning with me! 🤔"""


# These functions are no longer needed since we're using the main decision engine


def _check_assessment_topic_adherence(client, concept, student_input):
    """Check if student assessment response is related to the main topic."""
    # Quick check for generic assessment responses - always consider these on-topic
    generic_patterns = [
        "i don't know", "not sure", "can you explain", "what do you mean",
        "i'm confused", "help me understand", "tell me more", "yes", "no",
        "maybe", "possibly", "i think", "probably", "not really",
        "okay", "ok", "thanks", "thank you", "that's hard", "difficult"
    ]
    
    input_lower = student_input.lower().strip()
    if len(input_lower) < 8 or any(pattern in input_lower for pattern in generic_patterns):
        return {"is_on_topic": True, "confidence": 0.9}
    
    try:
        system_prompt = f"""Analyze if this student's assessment response relates to: {concept}

Respond ONLY with: "YES" or "NO"

Consider ON-TOPIC (respond YES):
- Any attempt to discuss {concept}
- Examples or applications of {concept}
- Questions about {concept}
- Expressing uncertainty about {concept}
- Partial knowledge about {concept}
- Generic assessment responses (confusion, acknowledgment)
- Short answers showing thought about {concept}

Consider OFF-TOPIC (respond NO):
- Completely unrelated subjects (sports, entertainment, food, etc.)
- Personal stories unrelated to {concept}
- Asking about entirely different academic topics
- Obvious attempts to change subject away from {concept}

Student assessment response: "{student_input}"

Answer:"""

        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "YES or NO?"}
            ],
            temperature=0.1,
            max_tokens=5
        )
        
        add_token_usage(response)
        result = response.choices[0].message.content.strip().upper()
        
        # More robust parsing
        if "YES" in result or "ON" in result:
            return {"is_on_topic": True, "confidence": 0.9}
        elif "NO" in result or "OFF" in result:
            return {"is_on_topic": False, "confidence": 0.8}
        else:
            # Default to on-topic for unclear responses
            return {"is_on_topic": True, "confidence": 0.5}
            
    except Exception as e:
        # Default to on-topic if checking fails
        return {"is_on_topic": True, "confidence": 0.5}


def _get_moderator_decision(client, concept, student_input, topic_check=None):
    """Get teaching decision using enhanced context-aware heuristics."""
    debate_state = st.session_state.debate_state
    bandit_state = st.session_state.bandit_state
    current_turn = debate_state["current_turn"]
    
    # Record topic adherence if provided
    if topic_check:
        bandit_state["topic_adherence"].append(topic_check["is_on_topic"])
        if not topic_check["is_on_topic"]:
            bandit_state["off_topic_count"] += 1
    
    # Enhanced heuristics for extended sessions
    original_max = debate_state.get("original_max_turns", 5)
    extensions_count = debate_state.get("extensions_count", 0)
    phase = debate_state.get("debate_phase", "exploration")
    
    # Get conversation context
    conversation_history = st.session_state.get('assessment_conversation', [])
    response_quality = _assess_response_quality(student_input)
    word_count = len(student_input.split())
    
    # Generate concise, context-aware reasoning
    # Generate detailed, context-aware reasoning based on topic adherence
    if topic_check and not topic_check["is_on_topic"]:
        action = "Continue Assessment"
        reasoning = f"Student went off-topic from {concept}. Redirecting assessment back to main subject."
        bandit_state["redirections"].append({
            "turn": current_turn,
            "input": student_input[:50] + "...",
            "timestamp": datetime.now()
        })
    elif current_turn <= 2:
        action = "Continue Assessment"
        reasoning = f"Early {concept} exploration. {word_count} words, {response_quality}. Building baseline understanding."
    elif current_turn <= min(4, original_max):
        if word_count < 10:
            action = "Provide Scaffolding"
            reasoning = f"Brief {word_count}-word response on {concept}. Providing support to build confidence."
        else:
            action = "Challenge Deeper"
            reasoning = f"{response_quality.title()} {concept} engagement. Testing conceptual boundaries with deeper questions."
    elif current_turn <= original_max:
        action = "Continue Assessment"
        reasoning = f"Core {concept} assessment concluding. Consolidating understanding, checking for misconceptions."
    elif phase == "deep_analysis":
        action = "Challenge Deeper"
        reasoning = f"Extended session #{extensions_count}. Deep analysis phase - testing {concept} mastery."
    elif phase == "mastery_check":
        action = "Continue Assessment"
        reasoning = f"Extended session #{extensions_count}. Mastery verification for {concept} expertise."
    else:
        action = "Continue Assessment"
        reasoning = f"Extended assessment. {response_quality.title()} response - adapting to learning pace."
    
    # Include topic adherence in context analysis
    topic_status = "on-topic" if not topic_check or topic_check["is_on_topic"] else "OFF-TOPIC"
    
    moderator_reasoning = {
        "context_analysis": f"Turn {current_turn}/{debate_state['max_turns']}: {word_count} words, {response_quality}, {topic_status}, {phase} phase",
        "action": action,
        "reasoning": reasoning,
        "topic_adherence": topic_check,
        "timestamp": datetime.now()
    }
    
    # Store the reasoning
    debate_state["moderator_decisions"].append(action)
    debate_state["moderator_reasoning"].append(moderator_reasoning)
    
    return moderator_reasoning


def _assess_response_quality(student_input):
    """Simple heuristic to assess response quality."""
    word_count = len(student_input.split())
    if word_count < 5:
        return "very brief response"
    elif word_count < 15:
        return "brief but engaged"
    elif word_count < 30:
        return "detailed response"
    else:
        return "very detailed response"


def _generate_assessment_response(client, concept, student_input):
    """Generate agent response for continuing the assessment."""
    teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
    ti_block = f"\n\n<teacher_instructions>\n{teacher_instructions}\n</teacher_instructions>\n" if teacher_instructions else ""
    system_prompt = f"""You are an expert teacher assessing a student's understanding of {concept}.{ti_block} Your role:
- Ask follow-up questions based on their response about {concept} ONLY
- Present different scenarios or perspectives to test their understanding of {concept}
- Probe for deeper reasoning and evidence related to {concept}
- Keep responses conversational and encouraging
- Focus on revealing knowledge gaps or confirming understanding of {concept}
- STAY FOCUSED ON {concept} - redirect if they go off-topic

IMPORTANT: Keep your response to exactly 40-60 words. End with a complete sentence or question. Stay within this limit to avoid being cut off.

Student's response: {student_input}

Generate a thoughtful follow-up that continues assessing their understanding of {concept}."""
    
    response = client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": student_input}
        ],
        temperature=0.7,
        max_tokens=80
    )
    
    add_token_usage(response)
    return response.choices[0].message.content


def _generate_scaffolding(client, concept, student_input):
    """Generate scaffolding information to help the student."""
    teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
    ti_block = f"\n\n<teacher_instructions>\n{teacher_instructions}\n</teacher_instructions>\n" if teacher_instructions else ""
    system_prompt = f"""You are a helpful teacher providing scaffolding for a student struggling with {concept}.{ti_block}

Provide a brief, supportive explanation or framework that helps them build their argument about {concept}. Include:
- A key concept or definition related to {concept}
- A helpful framework for thinking about {concept}
- Encouragement to try again with {concept}
- STAY FOCUSED ON {concept} - do not discuss unrelated topics

IMPORTANT: Keep your response to exactly 50-70 words. End with a complete sentence. Stay within this limit to avoid being cut off.

Student's response that needs support: {student_input}"""
    
    response = client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": student_input}
        ],
        temperature=0.5,
        max_tokens=90
    )
    
    add_token_usage(response)
    return response.choices[0].message.content


def _generate_deeper_challenge(client, concept, student_input):
    """Generate a deeper challenge to push student thinking."""
    teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
    ti_block = f"\n\n<teacher_instructions>\n{teacher_instructions}\n</teacher_instructions>\n" if teacher_instructions else ""
    system_prompt = f"""You are an expert teacher pushing a student to think more rigorously about {concept}.{ti_block}

The student gave a reasonable response about {concept}, but you want to challenge them to go deeper. Ask a probing question that:
- Requests evidence or examples related to {concept}
- Challenges assumptions about {concept}
- Asks for alternative perspectives on {concept}
- Pushes for more rigorous reasoning about {concept}
- STAY FOCUSED ON {concept} - do not explore unrelated topics

IMPORTANT: Keep your response to exactly 30-50 words. End with a complete question. Stay within this limit to avoid being cut off.

Student's response to challenge: {student_input}"""
    
    response = client.chat.completions.create(
        model="gpt-4-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": student_input}
        ],
        temperature=0.6,
        max_tokens=70
    )
    
    add_token_usage(response)
    return response.choices[0].message.content


def _add_agent_response(response_content, turn_number, is_scaffolding=False, is_challenge=False):
    """Add agent response to the debate."""
    debate_state = st.session_state.debate_state
    
    # Determine response type for display
    response_type = "🤖"
    if is_scaffolding:
        response_type = "📚"
    elif is_challenge:
        response_type = "🎯"
    
    agent_message = {
        "role": "agent",
        "content": f"{response_type} {response_content}",
        "turn": turn_number,
        "timestamp": datetime.now(),
        "type": "scaffolding" if is_scaffolding else "challenge" if is_challenge else "debate"
    }
    
    st.session_state.assessment_conversation.append(agent_message)
    
    # Update debate state (don't increment turn - only student responses count as turns)
    debate_state["last_speaker"] = "agent"
    debate_state["conversation_history"].append({
        "turn": turn_number,
        "speaker": "agent",
        "content": response_content,
        "timestamp": datetime.now(),
        "type": agent_message["type"]
    })


def _update_debate_phase():
    """Update the assessment phase based on current turn and extensions."""
    debate_state = st.session_state.debate_state
    current_turn = debate_state["current_turn"]
    original_max = debate_state["original_max_turns"]
    
    # Handle phases dynamically based on original and extended turns
    if current_turn <= 2:
        debate_state["debate_phase"] = "exploration"
    elif current_turn <= min(4, original_max):
        debate_state["debate_phase"] = "analysis"
    elif current_turn <= original_max:
        debate_state["debate_phase"] = "synthesis"
    elif current_turn <= original_max + 3:
        debate_state["debate_phase"] = "deep_analysis"
    else:
        debate_state["debate_phase"] = "mastery_check"