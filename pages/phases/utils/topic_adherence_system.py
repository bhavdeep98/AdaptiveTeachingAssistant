"""
Topic Adherence System for AdaptiveEd

A standalone system for tracking conversation topic adherence using algorithmic 
approaches to detect topic drift and automatically steer conversations back 
without explicit user prompting.

Features:
- Conversation history analysis with configurable lookback window
- Topic drift detection algorithms
- Automatic steering without user intervention
- Context-aware topic relevance scoring
- Trend analysis for gradual topic drift
"""

import streamlit as st
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from collections import deque
import math

from .ai_functions import add_token_usage


@dataclass
class TopicAnalysis:
    """Result of topic analysis for a single message."""
    is_on_topic: bool
    relevance_score: float  # 0.0 to 1.0
    confidence: float
    analysis_method: str
    timestamp: datetime
    context_window_used: int


@dataclass
class ConversationContext:
    """Context information for topic analysis."""
    main_topic: str
    recent_messages: List[str]
    topic_scores: List[float]
    conversation_phase: str
    total_messages: int


class TopicAdherenceSystem:
    """
    Standalone system for topic adherence tracking and automatic steering.
    
    Uses multiple algorithms to detect topic drift:
    1. Individual message relevance scoring
    2. Moving average trend analysis  
    3. Context window coherence analysis
    4. Automatic steering triggers
    """
    
    def __init__(self, 
                 main_topic: str,
                 lookback_window: int = 5,
                 drift_threshold: float = 0.6,
                 steering_threshold: float = 0.4,
                 auto_steer: bool = True):
        """
        Initialize the topic adherence system.
        
        Args:
            main_topic: The main topic to track adherence to
            lookback_window: Number of previous messages to analyze for context
            drift_threshold: Score below which topic drift is detected (0.0-1.0)
            steering_threshold: Score below which automatic steering triggers
            auto_steer: Whether to automatically steer conversation back
        """
        self.main_topic = main_topic
        self.lookback_window = lookback_window
        self.drift_threshold = drift_threshold
        self.steering_threshold = steering_threshold
        self.auto_steer = auto_steer
        
        # Initialize tracking data structures
        self.message_history = deque(maxlen=lookback_window * 2)  # Keep more for analysis
        self.topic_scores = deque(maxlen=lookback_window * 2)
        self.analysis_history = []
        self.steering_events = []
        
        # Algorithm parameters
        self.trend_weight = 0.7  # Weight for trend analysis
        self.coherence_weight = 0.3  # Weight for coherence analysis
        
        # Cache for AI analysis to avoid repeated calls
        self._ai_cache = {}
    
    def analyze_message_relevance(self, message: str, client, conversation_context: Optional[ConversationContext] = None) -> TopicAnalysis:
        """
        Analyze a single message for topic relevance using multiple methods.
        
        Args:
            message: The message to analyze
            client: OpenAI client for AI-based analysis
            conversation_context: Optional context for enhanced analysis
            
        Returns:
            TopicAnalysis with relevance scoring and metadata
        """
        # Quick filtering for generic responses
        if self._is_generic_response(message):
            analysis = TopicAnalysis(
                is_on_topic=True,
                relevance_score=0.9,
                confidence=0.95,
                analysis_method="generic_filter",
                timestamp=datetime.now(),
                context_window_used=0
            )
        else:
            # Use AI analysis with caching
            analysis = self._ai_relevance_analysis(message, client, conversation_context)
        
        # Store results
        self.message_history.append(message)
        self.topic_scores.append(analysis.relevance_score)
        self.analysis_history.append(analysis)
        
        return analysis
    
    def detect_topic_drift(self) -> Dict[str, Any]:
        """
        Detect topic drift using trend and coherence analysis.
        
        Returns:
            Dictionary with drift detection results and metrics
        """
        if len(self.topic_scores) < 2:
            return {
                "drift_detected": False,
                "trend_score": 1.0,
                "coherence_score": 1.0,
                "combined_score": 1.0,
                "analysis": "insufficient_data"
            }
        
        # Calculate trend analysis
        trend_score = self._calculate_trend_score()
        
        # Calculate coherence analysis
        coherence_score = self._calculate_coherence_score()
        
        # Combined drift score
        combined_score = (trend_score * self.trend_weight + 
                         coherence_score * self.coherence_weight)
        
        # Detect drift
        drift_detected = combined_score < self.drift_threshold
        
        return {
            "drift_detected": drift_detected,
            "trend_score": trend_score,
            "coherence_score": coherence_score,
            "combined_score": combined_score,
            "analysis": "algorithmic_analysis",
            "lookback_window": min(len(self.topic_scores), self.lookback_window),
            "total_messages": len(self.topic_scores)
        }
    
    def should_auto_steer(self, current_analysis: TopicAnalysis, drift_analysis: Dict[str, Any]) -> bool:
        """
        Determine if automatic steering should be triggered.
        
        Args:
            current_analysis: Analysis of current message
            drift_analysis: Results from drift detection
            
        Returns:
            Boolean indicating if auto-steering should activate
        """
        if not self.auto_steer:
            return False
        
        # Trigger conditions
        conditions = [
            # Current message is significantly off-topic
            current_analysis.relevance_score < self.steering_threshold,
            
            # Drift detected in recent conversation
            drift_analysis["drift_detected"],
            
            # Trend is declining rapidly
            drift_analysis["trend_score"] < 0.5,
            
            # Multiple recent messages are off-topic
            self._multiple_recent_off_topic()
        ]
        
        return any(conditions)
    
    def generate_steering_response(self, client, off_topic_message: str, context: Optional[ConversationContext] = None) -> str:
        """
        Generate an automatic steering response to guide conversation back to topic.
        
        Args:
            client: OpenAI client
            off_topic_message: The off-topic message to redirect from
            context: Optional conversation context
            
        Returns:
            Steering response string
        """
        # Build context-aware steering prompt
        recent_context = ""
        if len(self.message_history) > 1:
            recent_context = f"\nRecent conversation context: {list(self.message_history)[-3:]}"
        
        teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
        ti_block = f"\n\n<teacher_instructions>\n{teacher_instructions}\n</teacher_instructions>\n" if teacher_instructions else ""
        
        system_prompt = f"""You are an AI assistant helping steer a conversation back to the main topic: {self.main_topic}.{ti_block}

The conversation has drifted off-topic. Generate a natural, friendly response that:
1. Briefly acknowledges the off-topic comment
2. Smoothly transitions back to {self.main_topic}
3. Asks an engaging question about {self.main_topic}
4. Maintains conversational flow without being abrupt

Main topic: {self.main_topic}
Off-topic message: "{off_topic_message}"{recent_context}

Generate a steering response (40-60 words):"""
        
        try:
            response = client.chat.completions.create(
                model="gpt-4-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "Generate steering response"}
                ],
                temperature=0.7,
                max_tokens=80
            )
            
            add_token_usage(response)
            steering_text = response.choices[0].message.content
            
            # Record steering event
            self._record_steering_event(off_topic_message, steering_text)
            
            return steering_text
            
        except Exception as e:
            # Fallback steering response
            fallback = f"That's interesting! Let's get back to {self.main_topic} though. What would you like to explore about {self.main_topic}?"
            self._record_steering_event(off_topic_message, fallback)
            return fallback
    
    def get_adherence_metrics(self) -> Dict[str, Any]:
        """Get comprehensive topic adherence metrics."""
        if not self.topic_scores:
            return {
                "overall_adherence": 1.0,
                "recent_adherence": 1.0,
                "total_messages": 0,
                "off_topic_count": 0,
                "steering_count": 0,
                "trend_direction": "stable"
            }
        
        scores = list(self.topic_scores)
        
        # Overall adherence
        overall_adherence = np.mean(scores)
        
        # Recent adherence (last 3 messages)
        recent_scores = scores[-3:] if len(scores) >= 3 else scores
        recent_adherence = np.mean(recent_scores)
        
        # Off-topic count (score < 0.6)
        off_topic_count = sum(1 for score in scores if score < 0.6)
        
        # Trend direction
        if len(scores) >= 3:
            early_avg = np.mean(scores[:len(scores)//2])
            late_avg = np.mean(scores[len(scores)//2:])
            if late_avg > early_avg + 0.1:
                trend_direction = "improving"
            elif late_avg < early_avg - 0.1:
                trend_direction = "declining"
            else:
                trend_direction = "stable"
        else:
            trend_direction = "insufficient_data"
        
        return {
            "overall_adherence": overall_adherence,
            "recent_adherence": recent_adherence,
            "total_messages": len(scores),
            "off_topic_count": off_topic_count,
            "steering_count": len(self.steering_events),
            "trend_direction": trend_direction,
            "lookback_window": self.lookback_window,
            "drift_threshold": self.drift_threshold
        }
    
    def render_adherence_dashboard(self):
        """Render a Streamlit dashboard for topic adherence monitoring."""
        st.markdown("#### 🎯 Topic Adherence Monitor")
        
        metrics = self.get_adherence_metrics()
        
        # Main metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Overall Adherence", f"{metrics['overall_adherence']:.1%}")
        with col2:
            st.metric("Recent Adherence", f"{metrics['recent_adherence']:.1%}")
        with col3:
            st.metric("Auto-Steering", f"{metrics['steering_count']} times")
        
        # Progress bar for recent adherence
        st.progress(metrics['recent_adherence'], text=f"Topic Focus: {metrics['recent_adherence']:.0%}")
        
        # Additional details
        with st.expander("📊 Detailed Analytics", expanded=False):
            st.markdown(f"**Total Messages:** {metrics['total_messages']}")
            st.markdown(f"**Off-topic Messages:** {metrics['off_topic_count']}")
            st.markdown(f"**Trend Direction:** {metrics['trend_direction'].title()}")
            st.markdown(f"**Lookback Window:** {metrics['lookback_window']} messages")
            
            # Show off-topic subjects if any steering events occurred
            if self.steering_events:
                st.markdown("**📍 Off-topic Interests:**")
                # Collect and count off-topic subjects
                subjects = {}
                for event in self.steering_events:
                    subject = event.get("off_topic_subject", "unknown")
                    subjects[subject] = subjects.get(subject, 0) + 1
                
                # Display subjects with counts
                for subject, count in sorted(subjects.items(), key=lambda x: x[1], reverse=True):
                    st.markdown(f"• {subject.title()}: {count} time{'s' if count > 1 else ''}")
            
            # Recent scores visualization
            if len(self.topic_scores) > 1:
                st.line_chart(list(self.topic_scores), height=200)
    
    # ============================================================================
    # PRIVATE METHODS
    # ============================================================================
    
    def _is_generic_response(self, message: str) -> bool:
        """Check if message is a generic response that should always be on-topic."""
        generic_patterns = [
            "i don't know", "not sure", "can you explain", "what do you mean",
            "i'm confused", "help me understand", "tell me more", "yes", "no",
            "okay", "ok", "thanks", "thank you", "continue", "go on",
            "maybe", "possibly", "i think", "probably", "not really"
        ]
        
        message_lower = message.lower().strip()
        return (len(message_lower) < 8 or 
                any(pattern in message_lower for pattern in generic_patterns))
    
    def _ai_relevance_analysis(self, message: str, client, context: Optional[ConversationContext]) -> TopicAnalysis:
        """Perform AI-based relevance analysis with caching."""
        # Check cache first
        cache_key = f"{message[:50]}_{self.main_topic}"
        if cache_key in self._ai_cache:
            cached = self._ai_cache[cache_key]
            return TopicAnalysis(
                is_on_topic=cached["is_on_topic"],
                relevance_score=cached["score"],
                confidence=cached["confidence"],
                analysis_method="ai_cached",
                timestamp=datetime.now(),
                context_window_used=0
            )
        
        try:
            system_prompt = f"""Analyze topic relevance for: {self.main_topic}

Rate the relevance of the student's message to {self.main_topic} on a scale of 0.0 to 1.0:
- 1.0 = Directly about {self.main_topic}
- 0.8 = Related concepts or applications
- 0.6 = Tangentially related
- 0.4 = Vaguely connected
- 0.2 = Mostly unrelated
- 0.0 = Completely off-topic

Respond with only a number (0.0 to 1.0):"""
            
            response = client.chat.completions.create(
                model="gpt-4-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Student message: '{message}'"}
                ],
                temperature=0.2,
                max_tokens=10
            )
            
            add_token_usage(response)
            result = response.choices[0].message.content.strip()
            
            # Parse score
            try:
                score = float(result)
                score = max(0.0, min(1.0, score))  # Clamp to [0,1]
            except ValueError:
                score = 0.7  # Default moderate relevance
            
            # Cache result
            self._ai_cache[cache_key] = {
                "is_on_topic": score >= 0.6,
                "score": score,
                "confidence": 0.8
            }
            
            return TopicAnalysis(
                is_on_topic=score >= 0.6,
                relevance_score=score,
                confidence=0.8,
                analysis_method="ai_analysis",
                timestamp=datetime.now(),
                context_window_used=min(len(self.message_history), self.lookback_window)
            )
            
        except Exception as e:
            # Fallback to moderate relevance
            return TopicAnalysis(
                is_on_topic=True,
                relevance_score=0.7,
                confidence=0.3,
                analysis_method="fallback",
                timestamp=datetime.now(),
                context_window_used=0
            )
    
    def _calculate_trend_score(self) -> float:
        """Calculate trend score based on recent topic score changes."""
        if len(self.topic_scores) < 2:
            return 1.0
        
        scores = list(self.topic_scores)[-self.lookback_window:]
        
        # Calculate linear trend
        x = np.arange(len(scores))
        y = np.array(scores)
        
        if len(scores) > 1:
            # Simple linear regression slope
            slope = np.corrcoef(x, y)[0, 1] if len(scores) > 2 else (y[-1] - y[0])
            
            # Convert slope to score (positive slope = good trend)
            trend_score = max(0.0, min(1.0, 0.7 + slope * 0.3))
        else:
            trend_score = scores[0]
        
        return trend_score
    
    def _calculate_coherence_score(self) -> float:
        """Calculate coherence score based on consistency of recent scores."""
        if len(self.topic_scores) < 2:
            return 1.0
        
        scores = list(self.topic_scores)[-self.lookback_window:]
        
        # Calculate standard deviation (lower = more coherent)
        std_dev = np.std(scores)
        
        # Convert to coherence score (lower std = higher coherence)
        coherence_score = max(0.0, min(1.0, 1.0 - std_dev))
        
        return coherence_score
    
    def _multiple_recent_off_topic(self) -> bool:
        """Check if multiple recent messages are off-topic."""
        if len(self.topic_scores) < 3:
            return False
        
        recent_scores = list(self.topic_scores)[-3:]
        off_topic_count = sum(1 for score in recent_scores if score < 0.6)
        
        return off_topic_count >= 2
    
    def _record_steering_event(self, off_topic_message: str, steering_response: str):
        """Record a steering event for analytics."""
        # Extract potential topic from off-topic message
        off_topic_subject = self._extract_off_topic_subject(off_topic_message)
        
        self.steering_events.append({
            "timestamp": datetime.now(),
            "off_topic_message": off_topic_message[:100],
            "off_topic_subject": off_topic_subject,
            "steering_response": steering_response[:100],
            "conversation_length": len(self.message_history),
            "recent_adherence": np.mean(list(self.topic_scores)[-3:]) if len(self.topic_scores) >= 3 else 0.5
        })
    
    def _extract_off_topic_subject(self, message: str) -> str:
        """Extract the subject/topic the student went off to."""
        # Simple keyword extraction for common off-topic subjects
        message_lower = message.lower()
        
        # Common off-topic categories
        subjects = {
            "sports": ["football", "basketball", "soccer", "tennis", "baseball", "game", "sport"],
            "food": ["food", "eat", "cooking", "recipe", "restaurant", "pizza", "burger"],
            "entertainment": ["movie", "film", "show", "tv", "netflix", "music", "song", "concert"],
            "technology": ["phone", "computer", "app", "software", "iphone", "android", "gaming"],
            "personal": ["family", "friend", "weekend", "vacation", "holiday", "birthday"],
            "current events": ["news", "politics", "election", "weather", "covid", "virus"],
            "school": ["homework", "test", "exam", "grade", "teacher", "class", "school"],
            "work": ["job", "work", "boss", "office", "meeting", "project", "deadline"]
        }
        
        # Find matching subjects
        for category, keywords in subjects.items():
            if any(keyword in message_lower for keyword in keywords):
                return category
        
        # If no category found, try to extract first few words as potential topic
        words = message.split()[:3]
        if len(words) > 0:
            return " ".join(words).lower()
        
        return "unknown topic"
    
    def reset_session(self, new_topic: Optional[str] = None):
        """Reset the system for a new conversation session."""
        if new_topic:
            self.main_topic = new_topic
        
        self.message_history.clear()
        self.topic_scores.clear()
        self.analysis_history.clear()
        self.steering_events.clear()
        self._ai_cache.clear()