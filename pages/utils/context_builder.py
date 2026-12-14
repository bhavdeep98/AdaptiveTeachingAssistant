"""
Context Builder Module for Adaptive Teaching Assistant
====================================================

This module provides context vector building functionality that combines:
- Student base vectors (demographics, preferences, behavior traits)
- Subject/topic mastery vectors (knowledge scores, difficulty estimates)
- Turn-level features (engagement, response length, phase)
- Optional semantic embeddings

Following best practices from OpenAI Academy for clear, structured AI instructions.
"""

import numpy as np
from typing import Dict, Any, Optional, List
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

def normalize(value: Any, cap: Optional[float] = None, scale: Optional[float] = None) -> float:
    """Normalize a value to 0-1 range with optional capping and scaling."""
    if value is None:
        return 0.0
    
    try:
        x = float(value)
        if cap:
            x = min(x, cap)
        if scale:
            x = x / scale
        return max(0.0, min(1.0, x))  # Clamp to [0,1]
    except (ValueError, TypeError):
        return 0.0

def encode_categorical(value: str, categories: List[str], default_idx: int = 0) -> float:
    """Encode categorical value as normalized float."""
    try:
        idx = categories.index(value) if value in categories else default_idx
        return float(idx) / max(1, len(categories) - 1)
    except:
        return 0.0

class ContextBuilder:
    """Builds context vectors for contextual bandit decisions."""
    
    def __init__(self):
        # Define categorical mappings following OpenAI Academy best practices for clear instructions
        self.learning_styles = ["visual", "auditory", "kinesthetic", "reading_writing", "mixed"]
        self.pace_levels = ["slow", "moderate", "fast"]
        self.difficulty_levels = ["easy", "medium", "hard"]
        self.engagement_levels = ["low", "medium", "high"]
        
        # Feature schema for documentation and validation
        self.feature_schema = {
            "student_base": [
                "gpa", "past_grades_subject", "past_grades_category", 
                "consecutive_days_study", "total_study_time", "attention_span",
                "previous_success_rate", "motivation_level", "time_of_day", "day_of_week",
                "reading_level", "pace_preference", "frustration_tolerance", "learning_style"
            ],
            "mastery": [
                "knowledge_score", "success_rate", "attempts", 
                "difficulty_estimate", "recency_hours"
            ],
            "turn_meta": [
                "turn_number", "engagement", "response_length", "phase_id"
            ]
        }
    
    def build_context_vector(self, 
                           student_vector: Dict[str, Any],
                           mastery_data: Dict[str, Any], 
                           turn_metadata: Dict[str, Any],
                           embedding: Optional[np.ndarray] = None,
                           include_embedding: bool = True) -> np.ndarray:
        """
        Build comprehensive context vector for decision making.
        
        Args:
            student_vector: Student base characteristics and preferences
            mastery_data: Current topic/subtopic mastery information
            turn_metadata: Current interaction context
            embedding: Optional semantic embedding of current content
            include_embedding: Whether to include embedding in context
            
        Returns:
            Normalized context vector ready for bandit algorithms
        """
        context_features = []
        
        # 1. Student Base Features (14 features)
        context_features.extend(self._build_student_features(student_vector))
        
        # 2. Mastery Features (5 features) 
        context_features.extend(self._build_mastery_features(mastery_data))
        
        # 3. Turn Metadata Features (4 features)
        context_features.extend(self._build_turn_features(turn_metadata))
        
        # 4. Optional Embedding Features (384 features if included)
        if include_embedding and embedding is not None:
            # Normalize embedding to [-1, 1] range if needed
            embedding_normalized = embedding / np.linalg.norm(embedding) if np.linalg.norm(embedding) > 0 else embedding
            context_features.extend(embedding_normalized.tolist())
        
        return np.array(context_features, dtype=np.float32)
    
    def _build_student_features(self, student_data: Dict[str, Any]) -> List[float]:
        """Build student base feature vector (14 features)."""
        features = [
            # Academic performance
            normalize(student_data.get('gpa', 3.0), 4.0, 4.0),
            normalize(student_data.get('past_grades_subject', 75), 100.0, 100.0),
            normalize(student_data.get('past_grades_category', 75), 100.0, 100.0),
            
            # Study patterns
            normalize(student_data.get('consecutive_days_study', 1), 30.0, 30.0),
            normalize(student_data.get('total_study_time', 1.0), 100.0, 100.0),
            normalize(student_data.get('attention_span', 30), 60.0, 60.0),
            
            # Performance indicators
            normalize(student_data.get('previous_success_rate', 0.75), 1.0, 1.0),
            normalize(student_data.get('motivation_level', 7), 10.0, 10.0),
            
            # Temporal context
            normalize(student_data.get('time_of_day', datetime.now().hour), 23.0, 24.0),
            normalize(student_data.get('day_of_week', datetime.now().weekday()), 6.0, 7.0),
            
            # Additional student characteristics
            normalize(student_data.get('reading_level', 10), 12.0, 12.0),
            encode_categorical(student_data.get('pace_preference', 'moderate'), self.pace_levels),
            normalize(student_data.get('frustration_tolerance', 5), 10.0, 10.0),
            encode_categorical(student_data.get('preferred_learning_style', 'mixed'), self.learning_styles)
        ]
        
        return features
    
    def _build_mastery_features(self, mastery_data: Dict[str, Any]) -> List[float]:
        """Build mastery feature vector (5 features)."""
        features = [
            # Current mastery level
            normalize(mastery_data.get('knowledge_score', 50), 100.0, 100.0),
            normalize(mastery_data.get('success_rate', 0.5), 1.0, 1.0),
            
            # Experience indicators
            normalize(mastery_data.get('attempts', 1), 50.0, 50.0),
            normalize(mastery_data.get('difficulty_estimate', 0.5), 1.0, 1.0),
            
            # Recency (hours since last practice)
            normalize(mastery_data.get('recency_hours', 24), 168.0, 168.0)  # Cap at 1 week
        ]
        
        return features
    
    def _build_turn_features(self, turn_data: Dict[str, Any]) -> List[float]:
        """Build turn metadata feature vector (4 features)."""
        features = [
            # Conversation progression
            normalize(turn_data.get('turn_number', 1), 20.0, 20.0),
            
            # Current engagement metrics
            normalize(turn_data.get('engagement', 0.5), 1.0, 1.0),
            normalize(turn_data.get('response_length', 50), 400.0, 400.0),
            
            # Learning phase
            normalize(turn_data.get('phase_id', 1), 5.0, 5.0)
        ]
        
        return features
    
    def get_context_dimension(self, include_embedding: bool = True) -> int:
        """Get the total dimension of context vectors."""
        base_dim = 14 + 5 + 4  # student + mastery + turn features
        embedding_dim = 384 if include_embedding else 0  # Sentence transformer dimension
        return base_dim + embedding_dim
    
    def create_default_context(self, username: str = "student", 
                             subject: str = "General", 
                             topic: str = "Unknown") -> np.ndarray:
        """Create default context vector for cold-start situations."""
        default_student = {
            'gpa': 3.0, 'past_grades_subject': 75, 'past_grades_category': 75,
            'consecutive_days_study': 1, 'total_study_time': 1.0, 'attention_span': 30,
            'previous_success_rate': 0.75, 'motivation_level': 7,
            'time_of_day': datetime.now().hour, 'day_of_week': datetime.now().weekday(),
            'reading_level': 10, 'pace_preference': 'moderate', 'frustration_tolerance': 5,
            'preferred_learning_style': 'mixed'
        }
        
        default_mastery = {
            'knowledge_score': 50, 'success_rate': 0.5, 'attempts': 1,
            'difficulty_estimate': 0.5, 'recency_hours': 24
        }
        
        default_turn = {
            'turn_number': 1, 'engagement': 0.5, 'response_length': 50, 'phase_id': 1
        }
        
        return self.build_context_vector(
            default_student, default_mastery, default_turn, 
            embedding=None, include_embedding=False
        )

def build_study_mode_context(mode: str, student_data: Dict[str, Any], 
                           mastery_data: Dict[str, Any], 
                           turn_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build context specifically for Study Mode decisions.
    
    Follows OpenAI Academy best practices for ChatGPT Study Mode implementation.
    """
    # Map study modes to context adjustments
    mode_adjustments = {
        "explain": {"difficulty_preference": "accessible", "depth": "comprehensive"},
        "quiz": {"assessment_type": "formative", "immediate_feedback": True},
        "flashcards": {"format": "concise", "spaced_repetition": True},
        "practice_test": {"assessment_type": "summative", "comprehensive": True},
        "review_mistakes": {"focus": "error_patterns", "scaffolding": "high"},
        "summarize": {"synthesis": "key_concepts", "organization": "hierarchical"},
        "plan": {"meta_cognitive": True, "forward_looking": True}
    }
    
    base_context = {
        "study_mode": mode,
        "student_preferences": student_data.get('modality_preferences', []),
        "current_mastery": mastery_data.get('knowledge_score', 50) / 100.0,
        "engagement_level": turn_data.get('engagement', 0.5),
        "session_length": turn_data.get('turn_number', 1)
    }
    
    # Add mode-specific context
    if mode in mode_adjustments:
        base_context.update(mode_adjustments[mode])
    
    return base_context

# Utility functions for specific use cases
def extract_conversation_features(messages: List[Dict[str, str]]) -> Dict[str, Any]:
    """Extract features from conversation history for context building."""
    if not messages:
        return {"turn_number": 1, "engagement": 0.5, "response_length": 0}
    
    # Calculate engagement based on response patterns
    response_lengths = [len(msg.get("content", "")) for msg in messages if msg.get("role") == "user"]
    avg_length = sum(response_lengths) / len(response_lengths) if response_lengths else 0
    
    # Simple engagement heuristic
    engagement = min(1.0, avg_length / 100.0) if avg_length > 0 else 0.5
    
    return {
        "turn_number": len(messages),
        "engagement": engagement,
        "response_length": response_lengths[-1] if response_lengths else 0,
        "phase_id": min(5, len(messages) // 3 + 1)  # Rough phase estimation
    }

def update_mastery_from_outcome(current_mastery: Dict[str, Any], 
                               outcome_score: float, 
                               confidence: float = 0.8) -> Dict[str, Any]:
    """Update mastery data based on learning outcome using EMA."""
    alpha = 0.3 * confidence  # Learning rate scaled by confidence
    
    old_score = current_mastery.get('knowledge_score', 50)
    new_score = (1 - alpha) * old_score + alpha * outcome_score
    
    old_success_rate = current_mastery.get('success_rate', 0.5)
    success_indicator = 1.0 if outcome_score > 70 else 0.0
    new_success_rate = (1 - alpha) * old_success_rate + alpha * success_indicator
    
    return {
        **current_mastery,
        'knowledge_score': new_score,
        'success_rate': new_success_rate,
        'attempts': current_mastery.get('attempts', 0) + 1,
        'recency_hours': 0,  # Just practiced
        'last_updated': datetime.now().isoformat()
    }


