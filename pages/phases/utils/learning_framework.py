"""
Base Learning Framework for AdaptiveEd System

This module provides a common framework for both learning and assessment phases,
implementing shared functionality like topic adherence checking, bandit state management,
and AI response generation with proper separation of concerns.
"""

import streamlit as st
from datetime import datetime
from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Tuple
from openai import OpenAI

# Import utilities
from .ai_functions import add_token_usage


class BaseLearningFramework(ABC):
    """
    Abstract base class for learning phases in AdaptiveEd.
    
    Provides common functionality for:
    - Topic adherence checking and tracking
    - Bandit state management
    - AI response generation with constraints
    - Session state management
    - Progress tracking and analytics
    """
    
    def __init__(self, phase_name: str):
        """
        Initialize the learning framework.
        
        Args:
            phase_name: Name of the phase (e.g., "learning", "assessment")
        """
        self.phase_name = phase_name
        self.concept = st.session_state.get('current_concept', '')
        self.client = st.session_state.get('openai_client')
        
        # Initialize framework state
        self._initialize_framework_state()
    
    def _initialize_framework_state(self):
        """Initialize common framework state variables."""
        if f'{self.phase_name}_framework_state' not in st.session_state:
            st.session_state[f'{self.phase_name}_framework_state'] = {
                "topic_adherence": [],
                "off_topic_count": 0,
                "redirections": [],
                "ai_responses": [],
                "session_start": datetime.now(),
                "total_interactions": 0
            }
    
    # ============================================================================
    # TOPIC ADHERENCE SYSTEM
    # ============================================================================
    
    def check_topic_adherence(self, student_input: str, context_type: str = "learning") -> Dict[str, Any]:
        """
        Check if student input is related to the main topic.
        
        Args:
            student_input: The student's input text
            context_type: Type of context ("learning" or "assessment")
            
        Returns:
            Dict containing is_on_topic boolean and confidence score
        """
        # Quick check for generic responses - always consider these on-topic
        generic_patterns = self._get_generic_patterns(context_type)
        
        input_lower = student_input.lower().strip()
        min_length = 8 if context_type == "assessment" else 5
        
        if len(input_lower) < min_length or any(pattern in input_lower for pattern in generic_patterns):
            return {"is_on_topic": True, "confidence": 0.9, "reason": "generic_response"}
        
        try:
            system_prompt = self._build_topic_checking_prompt(context_type)
            
            response = self.client.chat.completions.create(
                model="gpt-4-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f'Student input: "{student_input}"'}
                ],
                temperature=0.1,
                max_tokens=5
            )
            
            add_token_usage(response)
            result = response.choices[0].message.content.strip().upper()
            
            # Parse response
            if "YES" in result or "ON" in result:
                return {"is_on_topic": True, "confidence": 0.9, "reason": "ai_analysis"}
            elif "NO" in result or "OFF" in result:
                return {"is_on_topic": False, "confidence": 0.8, "reason": "ai_analysis"}
            else:
                # Default to on-topic for unclear responses
                return {"is_on_topic": True, "confidence": 0.5, "reason": "default_safe"}
                
        except Exception as e:
            # Default to on-topic if checking fails
            return {"is_on_topic": True, "confidence": 0.5, "reason": "error_fallback"}
    
    def _get_generic_patterns(self, context_type: str) -> List[str]:
        """Get list of generic patterns that should always be considered on-topic."""
        base_patterns = [
            "i don't know", "not sure", "can you explain", "what do you mean",
            "i'm confused", "help me understand", "tell me more", "yes", "no",
            "okay", "ok", "thanks", "thank you", "continue", "go on"
        ]
        
        if context_type == "assessment":
            base_patterns.extend([
                "maybe", "possibly", "i think", "probably", "not really",
                "that's hard", "difficult", "i'm not certain"
            ])
        
        return base_patterns
    
    def _build_topic_checking_prompt(self, context_type: str) -> str:
        """Build the system prompt for topic checking based on context."""
        if context_type == "assessment":
            return f"""Analyze if this student's assessment response relates to: {self.concept}

Respond ONLY with: "YES" or "NO"

Consider ON-TOPIC (respond YES):
- Any attempt to discuss {self.concept}
- Examples or applications of {self.concept}
- Questions about {self.concept}
- Expressing uncertainty about {self.concept}
- Partial knowledge about {self.concept}
- Generic assessment responses (confusion, acknowledgment)
- Short answers showing thought about {self.concept}

Consider OFF-TOPIC (respond NO):
- Completely unrelated subjects (sports, entertainment, food, etc.)
- Personal stories unrelated to {self.concept}
- Asking about entirely different academic topics
- Obvious attempts to change subject away from {self.concept}

Answer:"""
        else:
            return f"""Analyze if this student input relates to the learning topic: {self.concept}

Respond ONLY with: "YES" or "NO"

Consider ON-TOPIC (respond YES):
- Questions about {self.concept}
- Requests for examples/clarification about {self.concept}
- Comments/thoughts about {self.concept}
- Related subtopics or applications of {self.concept}
- Generic learning responses (confusion, requests for help)
- Short responses showing engagement

Consider OFF-TOPIC (respond NO):
- Completely unrelated subjects (sports, food, movies, etc.)
- Personal chitchat unrelated to learning
- Asking about totally different academic topics

Answer:"""
    
    def record_topic_adherence(self, topic_check: Dict[str, Any], student_input: str, turn_number: int):
        """Record topic adherence results and update tracking."""
        framework_state = st.session_state[f'{self.phase_name}_framework_state']
        
        # Record adherence
        framework_state["topic_adherence"].append(topic_check["is_on_topic"])
        
        if not topic_check["is_on_topic"]:
            framework_state["off_topic_count"] += 1
            framework_state["redirections"].append({
                "turn": turn_number,
                "input": student_input[:50] + "...",
                "reason": topic_check.get("reason", "unknown"),
                "timestamp": datetime.now()
            })
        
        framework_state["total_interactions"] += 1
    
    # ============================================================================
    # AI RESPONSE GENERATION
    # ============================================================================
    
    def generate_topic_redirection_response(self, student_input: str, word_limit: Tuple[int, int] = (60, 80)) -> str:
        """Generate response to redirect student back to the main topic."""
        min_words, max_words = word_limit
        
        teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
        ti_block = f"\n\n<teacher_instructions>\n{teacher_instructions}\n</teacher_instructions>\n" if teacher_instructions else ""
        
        system_prompt = f"""You are a teacher redirecting a student back to the main topic: {self.concept}.{ti_block}

The student has gone off-topic. Politely redirect them back to {self.concept} while:
- Acknowledging their input briefly
- Clearly stating we need to focus on {self.concept}
- Asking a specific question about {self.concept} to re-engage them
- Being firm but supportive about staying on topic

IMPORTANT: Keep your response to exactly {min_words}-{max_words} words. End with a question about {self.concept}. Stay within this limit to avoid being cut off.

Student's off-topic input: {student_input}"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Redirect student back to {self.concept} from: {student_input}"}
                ],
                temperature=0.7,
                max_tokens=max_words + 20  # Buffer for complete sentences
            )
            
            add_token_usage(response)
            return response.choices[0].message.content
            
        except Exception as e:
            # Fallback redirection
            return f"I understand you're thinking about other topics, but let's focus on {self.concept} for now. What would you like to know about {self.concept}?"
    
    def generate_constrained_ai_response(self, system_prompt: str, user_message: str, 
                                       word_limit: Tuple[int, int], temperature: float = 0.7) -> str:
        """
        Generate AI response with word count constraints.
        
        Args:
            system_prompt: The system prompt for the AI
            user_message: The user's message
            word_limit: Tuple of (min_words, max_words)
            temperature: Temperature for response generation
            
        Returns:
            Generated AI response
        """
        min_words, max_words = word_limit
        
        teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
        ti_block = f"\n\n<teacher_instructions>\n{teacher_instructions}\n</teacher_instructions>\n" if teacher_instructions else ""
        
        # Add word constraint and teacher instructions to system prompt
        constrained_prompt = f"""{system_prompt}{ti_block}

IMPORTANT: Keep your response to exactly {min_words}-{max_words} words. End with a complete sentence. Stay within this limit to avoid being cut off."""
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4-turbo",
                messages=[
                    {"role": "system", "content": constrained_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=temperature,
                max_tokens=max_words + 20  # Buffer for complete sentences
            )
            
            add_token_usage(response)
            content = response.choices[0].message.content
            
            # Record the response
            framework_state = st.session_state[f'{self.phase_name}_framework_state']
            framework_state["ai_responses"].append({
                "content": content,
                "word_count": len(content.split()),
                "timestamp": datetime.now()
            })
            
            return content
            
        except Exception as e:
            return f"I apologize, but I'm having trouble generating a response right now. Could you please rephrase your question about {self.concept}?"
    
    # ============================================================================
    # ANALYTICS AND TRACKING
    # ============================================================================
    
    def get_topic_adherence_stats(self) -> Dict[str, Any]:
        """Get topic adherence statistics for display."""
        framework_state = st.session_state[f'{self.phase_name}_framework_state']
        
        if not framework_state["topic_adherence"]:
            return {
                "adherence_rate": 1.0,
                "on_topic_count": 0,
                "total_count": 0,
                "off_topic_count": framework_state["off_topic_count"],
                "redirections_count": len(framework_state["redirections"])
            }
        
        on_topic_count = framework_state["topic_adherence"].count(True)
        total_count = len(framework_state["topic_adherence"])
        adherence_rate = on_topic_count / total_count if total_count > 0 else 1.0
        
        return {
            "adherence_rate": adherence_rate,
            "on_topic_count": on_topic_count,
            "total_count": total_count,
            "off_topic_count": framework_state["off_topic_count"],
            "redirections_count": len(framework_state["redirections"])
        }
    
    def render_topic_focus_panel(self):
        """Render the topic focus tracking panel."""
        st.markdown("#### 🎯 Topic Focus")
        
        stats = self.get_topic_adherence_stats()
        
        if stats["total_count"] > 0:
            st.progress(stats["adherence_rate"], text=f"On-topic: {stats['adherence_rate']:.0%}")
            st.markdown(f"**Off-topic attempts:** {stats['off_topic_count']}")
            
            if stats["redirections_count"] > 0:
                st.markdown(f"**Redirections made:** {stats['redirections_count']}")
        else:
            st.markdown("Topic tracking will begin with first interaction.")
    
    def get_session_analytics(self) -> Dict[str, Any]:
        """Get comprehensive session analytics."""
        framework_state = st.session_state[f'{self.phase_name}_framework_state']
        
        session_duration = datetime.now() - framework_state["session_start"]
        
        return {
            "session_duration": session_duration,
            "total_interactions": framework_state["total_interactions"],
            "ai_responses_generated": len(framework_state["ai_responses"]),
            "topic_stats": self.get_topic_adherence_stats(),
            "phase_name": self.phase_name,
            "concept": self.concept
        }
    
    # ============================================================================
    # ABSTRACT METHODS - TO BE IMPLEMENTED BY SUBCLASSES
    # ============================================================================
    
    @abstractmethod
    def initialize_phase_state(self):
        """Initialize phase-specific state variables. Must be implemented by subclasses."""
        pass
    
    @abstractmethod
    def get_decision(self, student_input: str, topic_check: Dict[str, Any]) -> Dict[str, Any]:
        """
        Get phase-specific decision based on student input and topic check.
        Must be implemented by subclasses.
        
        Args:
            student_input: The student's input
            topic_check: Topic adherence check results
            
        Returns:
            Dictionary containing decision details
        """
        pass
    
    @abstractmethod
    def generate_response(self, student_input: str, decision: Dict[str, Any], 
                         topic_check: Dict[str, Any]) -> str:
        """
        Generate phase-specific response based on decision and topic check.
        Must be implemented by subclasses.
        
        Args:
            student_input: The student's input
            decision: Decision from get_decision()
            topic_check: Topic adherence check results
            
        Returns:
            Generated response string
        """
        pass
    
    @abstractmethod
    def render_analytics_panel(self):
        """Render phase-specific analytics panel. Must be implemented by subclasses."""
        pass
    
    # ============================================================================
    # MAIN PROCESSING WORKFLOW
    # ============================================================================
    
    def process_student_input(self, student_input: str, turn_number: int) -> str:
        """
        Main workflow for processing student input.
        
        Args:
            student_input: The student's input
            turn_number: Current turn/interaction number
            
        Returns:
            Generated AI response
        """
        # 1. Check topic adherence
        topic_check = self.check_topic_adherence(student_input, 
                                                 context_type="assessment" if "assessment" in self.phase_name else "learning")
        
        # 2. Record adherence
        self.record_topic_adherence(topic_check, student_input, turn_number)
        
        # 3. Get phase-specific decision
        decision = self.get_decision(student_input, topic_check)
        
        # 4. Generate appropriate response
        response = self.generate_response(student_input, decision, topic_check)
        
        return response