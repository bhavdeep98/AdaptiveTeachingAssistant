"""
Advanced Decision Engine Module
==============================

This module implements a sophisticated decision engine using the contextualbandits
library for adaptive learning decisions.

Key Components:
- DecisionCategory: Enum for different types of decisions
- ContextVector: Student information vector
- DecisionEngine: Main orchestrator using contextual bandits
- RewardCalculator: Calculates rewards based on outcomes
"""

import numpy as np
import streamlit as st
from typing import Tuple, Dict, Any, Optional, List
from enum import Enum
import logging
from dataclasses import dataclass
import pickle
import os
from contextualbandits.online import BootstrappedUCB, LinUCB, LogisticUCB
from contextualbandits.online import AdaptiveGreedy, EpsilonGreedy, ExploreFirst
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DecisionCategory(Enum):
    """Enum for different types of decisions the system can make."""
    TEACHER_AI_DECISION = "teacher_ai_decision"
    LESSON_PLAN = "lesson_plan"
    DIFFICULTY_ADJUSTMENT = "difficulty_adjustment"
    RESOURCE_SELECTION = "resource_selection"
    ASSESSMENT_TYPE = "assessment_type"
    # New categories for Study Mode and agentic planning
    TEACH_INTERVENTION = "teach_intervention"
    PACED_STEP = "paced_step"
    STUDY_MODE_SELECTION = "study_mode_selection"
    SCAFFOLDING_LEVEL = "scaffolding_level"


@dataclass
class ContextVector:
    """
    Student context vector containing information about the student.
    
    Attributes:
        gpa: Grade Point Average
        past_grades_subject: Past grades in the current subject
        past_grades_category: Past grades in the current category/topic
        consecutive_days_study: Number of consecutive days studied
        total_study_time: Total study time in hours
        preferred_learning_style: Learning style preference
        attention_span: Average attention span in minutes
        previous_success_rate: Success rate in similar topics
        motivation_level: Self-reported motivation level (1-10)
        time_of_day: Hour of day (0-23)
        day_of_week: Day of week (0-6, Monday=0)
    """
    gpa: float = 3.0
    past_grades_subject: float = 75.0
    past_grades_category: float = 75.0
    consecutive_days_study: int = 0
    total_study_time: float = 0.0
    preferred_learning_style: str = "visual"
    attention_span: int = 30
    previous_success_rate: float = 0.75
    motivation_level: int = 7
    time_of_day: int = 12
    day_of_week: int = 0
    
    def to_vector(self) -> np.ndarray:
        """Convert context to numerical vector for ML algorithms."""
        return np.array([
            self.gpa,
            self.past_grades_subject / 100.0,  # Normalize to 0-1
            self.past_grades_category / 100.0,
            min(self.consecutive_days_study / 30.0, 1.0),  # Cap at 30 days
            min(self.total_study_time / 100.0, 1.0),  # Cap at 100 hours
            self._encode_learning_style(),
            min(self.attention_span / 60.0, 1.0),  # Normalize to 0-1
            self.previous_success_rate,
            self.motivation_level / 10.0,
            self.time_of_day / 24.0,
            self.day_of_week / 7.0
        ])
    
    def _encode_learning_style(self) -> float:
        """Encode learning style as numerical value."""
        style_map = {
            "visual": 0.0,
            "auditory": 0.25,
            "kinesthetic": 0.5,
            "reading": 0.75,
            "mixed": 0.5
        }
        return style_map.get(self.preferred_learning_style, 0.5)
    
    def to_dict(self) -> dict:
        """Convert context to dictionary for JSON serialization."""
        return {
            'gpa': self.gpa,
            'past_grades_subject': self.past_grades_subject,
            'past_grades_category': self.past_grades_category,
            'consecutive_days_study': self.consecutive_days_study,
            'total_study_time': self.total_study_time,
            'preferred_learning_style': self.preferred_learning_style,
            'attention_span': self.attention_span,
            'previous_success_rate': self.previous_success_rate,
            'motivation_level': self.motivation_level,
            'time_of_day': self.time_of_day,
            'day_of_week': self.day_of_week
        }


class RewardCalculator:
    """Calculates rewards based on learning outcomes and context."""
    
    def __init__(self):
        self.weights = {
            'learning_score': 0.3,
            'time_efficiency': 0.15,
            'cost_efficiency': 0.15,
            'student_satisfaction': 0.1,
            'engagement': 0.1,
            'mastery_delta': 0.2  # New: improvement in mastery level
        }
    
    def calculate_reward(self, 
                        learning_score: float,
                        time_spent: float,
                        cost: float,
                        student_satisfaction: float = 1.0,
                        engagement_level: float = 1.0,
                        mastery_delta: float = 0.0) -> float:
        """
        Calculate comprehensive reward based on multiple factors.
        
        Args:
            learning_score: Score from 0 to 100
            time_spent: Time spent in minutes
            cost: Cost incurred
            student_satisfaction: Satisfaction score from 0 to 1
            engagement_level: Engagement level from 0 to 1
            mastery_delta: Change in mastery level (-1 to 1)
            
        Returns:
            Calculated reward value
        """
        # Normalize learning score
        normalized_score = learning_score / 100.0
        
        # Calculate time efficiency (higher score in less time is better)
        time_efficiency = normalized_score / max(time_spent / 60.0, 0.1)  # Convert to hours
        
        # Calculate cost efficiency
        cost_efficiency = normalized_score / max(cost, 0.001)
        
        # Normalize mastery delta to 0-1 range (from -1 to 1)
        normalized_mastery_delta = (mastery_delta + 1.0) / 2.0
        
        # Combine factors using weights
        reward = (
            self.weights['learning_score'] * normalized_score +
            self.weights['time_efficiency'] * time_efficiency +
            self.weights['cost_efficiency'] * cost_efficiency +
            self.weights['student_satisfaction'] * student_satisfaction +
            self.weights['engagement'] * engagement_level +
            self.weights['mastery_delta'] * normalized_mastery_delta
        )
        
        return reward


class DecisionEngine:
    """
    Advanced decision engine using contextual bandits from the contextualbandits library.
    Supports multiple categories and different algorithms.
    """
    
    def __init__(self, 
                 embedding_model,
                 context_dim: int = 11,  # Based on ContextVector dimensions
                 algorithm_type: str = "LinUCB"):
        """
        Initialize the decision engine.
        
        Args:
            embedding_model: Model for generating embeddings
            context_dim: Dimension of context vectors
            algorithm_type: Type of contextual bandit algorithm to use
        """
        self.embedding_model = embedding_model
        self.context_dim = context_dim
        self.algorithm_type = algorithm_type
        
        # Dictionary to store algorithms for each category
        self.algorithms: Dict[DecisionCategory, Any] = {}
        self.reward_calculator = RewardCalculator()
        
        # Define number of arms for each category
        self.category_arms = {
            DecisionCategory.TEACHER_AI_DECISION: 2,  # AI vs Human Teacher
            DecisionCategory.LESSON_PLAN: 3,  # Basic, Intermediate, Advanced
            DecisionCategory.DIFFICULTY_ADJUSTMENT: 3,  # Easy, Medium, Hard
            DecisionCategory.RESOURCE_SELECTION: 4,  # Video, Text, Interactive, Mixed
            DecisionCategory.ASSESSMENT_TYPE: 3,  # Quiz, Essay, Project
            # New Study Mode and agentic planning categories
            DecisionCategory.TEACH_INTERVENTION: 4,  # Socratic, Example-first, Guided, Direct
            DecisionCategory.PACED_STEP: 3,  # Small-step, Medium-step, Big-leap
            DecisionCategory.STUDY_MODE_SELECTION: 7,  # Explain, Quiz, Flashcards, Practice, Review, Summarize, Plan
            DecisionCategory.SCAFFOLDING_LEVEL: 3,  # Low, Medium, High
        }
        
        # Initialize algorithms for each category
        self._initialize_algorithms()
        
        logger.info(f"Advanced Decision Engine initialized with {algorithm_type}")
    
    def _create_algorithm(self, n_arms: int) -> Any:
        """Create a contextual bandit algorithm instance."""
        try:
            if self.algorithm_type == "LinUCB":
                return LinUCB(
                    nchoices=n_arms
                )
            elif self.algorithm_type == "BootstrappedUCB":
                return BootstrappedUCB(
                    nchoices=n_arms
                )
            elif self.algorithm_type == "LogisticUCB":
                return LogisticUCB(
                    nchoices=n_arms
                )
            elif self.algorithm_type == "AdaptiveGreedy":
                return AdaptiveGreedy(
                    nchoices=n_arms
                )
            elif self.algorithm_type == "EpsilonGreedy":
                return EpsilonGreedy(
                    nchoices=n_arms
                )
            elif self.algorithm_type == "ExploreFirst":
                return ExploreFirst(
                    nchoices=n_arms
                )
            else:
                # Default to LinUCB for unsupported algorithm types
                logger.warning(f"Algorithm type '{self.algorithm_type}' not fully supported, using LinUCB instead")
                return LinUCB(
                    nchoices=n_arms
                )
        except Exception as e:
            logger.error(f"Error creating algorithm {self.algorithm_type}: {e}")
            # Fallback to LinUCB
            return LinUCB(
                nchoices=n_arms
            )
    
    def _initialize_algorithms(self):
        """Initialize algorithms for each decision category."""
        for category in DecisionCategory:
            try:
                n_arms = self.category_arms.get(category, 2)
                algorithm = self._create_algorithm(n_arms)
                self.algorithms[category] = algorithm
                logger.info(f"Initialized {self.algorithm_type} for {category.value} with {n_arms} arms")
            except Exception as e:
                logger.error(f"Failed to initialize algorithm for {category.value}: {e}")
                # Create a fallback algorithm
                self.algorithms[category] = self._create_algorithm(2)
                logger.info(f"Created fallback algorithm for {category.value}")
    
    def make_decision(self, 
                     category: DecisionCategory,
                     context_vector) -> Tuple[int, str, float]:
        """
        Make a decision for a specific category with flexible context input.
        
        Args:
            category: Type of decision to make
            context_vector: Student context information (ContextVector, np.ndarray, or dict)
            
        Returns:
            Tuple of (arm_index, decision_name, cost)
        """
        # Debug logging
        logger.info(f"Making decision for category: {category}")
        logger.info(f"Available algorithms: {list(self.algorithms.keys())}")
        
        # Get algorithm for this category
        algorithm = self.algorithms.get(category)
        if not algorithm:
            logger.error(f"Category {category} not found in algorithms: {list(self.algorithms.keys())}")
            raise ValueError(f"No algorithm found for category {category}")
        
        # Convert context to vector (flexible input handling)
        if hasattr(context_vector, 'to_vector'):
            # ContextVector object
            context = context_vector.to_vector().reshape(1, -1)
        elif isinstance(context_vector, np.ndarray):
            # Already a numpy array
            context = context_vector.reshape(1, -1)
        elif isinstance(context_vector, (list, tuple)):
            # List or tuple of features
            context = np.array(context_vector, dtype=float).reshape(1, -1)
        else:
            # Fallback - try to create default context
            logger.warning(f"Unknown context type: {type(context_vector)}, using default")
            default_context = ContextVector()
            context = default_context.to_vector().reshape(1, -1)
        
        logger.info(f"Context vector shape: {context.shape}")
        
        # Select arm using the contextual bandit algorithm
        try:
            arm_index = int(algorithm.predict(context)[0])
            logger.info(f"Selected arm index: {arm_index}")
        except Exception as e:
            logger.error(f"Error predicting arm: {e}")
            # Fallback to arm 0
            arm_index = 0
        
        # Get decision details based on category
        decision_name, cost = self._get_decision_details(category, arm_index)
        
        logger.info(f"Decision made for {category.value}: {decision_name} (arm {arm_index}, cost ${cost:.2f})")
        
        return arm_index, decision_name, cost
    
    def _get_decision_details(self, category: DecisionCategory, arm_index: int) -> Tuple[str, float]:
        """Get decision name and cost based on category and arm."""
        if category == DecisionCategory.TEACHER_AI_DECISION:
            decisions = ["AI Model", "Human Teacher"]
            costs = [0.01, 0.10]
            return decisions[arm_index], costs[arm_index]
        
        elif category == DecisionCategory.LESSON_PLAN:
            decisions = ["Basic Plan", "Intermediate Plan", "Advanced Plan"]
            costs = [0.02, 0.05, 0.08]
            return decisions[arm_index], costs[arm_index]
        
        elif category == DecisionCategory.DIFFICULTY_ADJUSTMENT:
            decisions = ["Easy", "Medium", "Hard"]
            costs = [0.01, 0.03, 0.05]
            return decisions[arm_index], costs[arm_index]
        
        elif category == DecisionCategory.RESOURCE_SELECTION:
            decisions = ["Video", "Text", "Interactive", "Mixed"]
            costs = [0.02, 0.01, 0.04, 0.03]
            return decisions[arm_index], costs[arm_index]
        
        elif category == DecisionCategory.ASSESSMENT_TYPE:
            decisions = ["Quiz", "Essay", "Project"]
            costs = [0.01, 0.02, 0.03]
            return decisions[arm_index], costs[arm_index]
        
        elif category == DecisionCategory.TEACH_INTERVENTION:
            decisions = ["Socratic Questioning", "Example-First Teaching", "Guided Practice", "Direct Instruction"]
            costs = [0.02, 0.015, 0.025, 0.01]
            return decisions[arm_index % len(decisions)], costs[arm_index % len(costs)]
        
        elif category == DecisionCategory.PACED_STEP:
            decisions = ["Small Step", "Medium Step", "Big Leap"]
            costs = [0.03, 0.02, 0.01]  # More scaffolding costs more
            return decisions[arm_index % len(decisions)], costs[arm_index % len(costs)]
        
        elif category == DecisionCategory.STUDY_MODE_SELECTION:
            decisions = ["Explain", "Quiz Me", "Flashcards", "Practice Test", "Review Mistakes", "Summarize", "Plan Lesson"]
            costs = [0.01, 0.02, 0.015, 0.03, 0.025, 0.02, 0.04]
            return decisions[arm_index % len(decisions)], costs[arm_index % len(costs)]
        
        elif category == DecisionCategory.SCAFFOLDING_LEVEL:
            decisions = ["Low Scaffolding", "Medium Scaffolding", "High Scaffolding"]
            costs = [0.01, 0.02, 0.03]
            return decisions[arm_index % len(decisions)], costs[arm_index % len(costs)]
        
        else:
            # Default fallback
            return f"Option {arm_index}", 0.01
    
    def update_with_feedback(self,
                           category: DecisionCategory,
                           arm_index: int,
                           context_vector: ContextVector,
                           learning_score: float,
                           cost: float,
                           time_spent: float = 0,
                           student_satisfaction: float = 1.0,
                           engagement_level: float = 1.0):
        """
        Update the decision engine with feedback.
        
        Args:
            category: Category of the decision
            arm_index: Index of the arm that was used
            context_vector: Context that was used
            learning_score: Score from 0 to 100
            cost: Actual cost incurred
            time_spent: Time spent in minutes
            student_satisfaction: Satisfaction score from 0 to 1
            engagement_level: Engagement level from 0 to 1
        """
        # Calculate reward
        reward = self.reward_calculator.calculate_reward(
            learning_score, time_spent, cost, student_satisfaction, engagement_level
        )
        
        # Update algorithm
        algorithm = self.algorithms.get(category)
        if algorithm:
            context = context_vector.to_vector().reshape(1, -1)
            algorithm.partial_fit(context, np.array([arm_index]), np.array([reward]))
            
            logger.info(f"Updated {category.value} with feedback: arm {arm_index}, score {learning_score}, reward {reward:.3f}")
    
    def get_statistics(self, category: Optional[DecisionCategory] = None) -> Dict[str, Any]:
        """Get statistics for specific category or all categories."""
        if category:
            algorithm = self.algorithms.get(category)
            if algorithm:
                # Get basic statistics from the algorithm
                stats = {
                    'category': category.value,
                    'algorithm_type': self.algorithm_type,
                    'n_arms': self.category_arms.get(category, 2),
                    'context_dim': self.context_dim
                }
                
                # Try to get more detailed statistics if available
                try:
                    if hasattr(algorithm, 'n_rounds'):
                        stats['total_pulls'] = algorithm.n_rounds
                    if hasattr(algorithm, 'counts'):
                        stats['arm_pulls'] = algorithm.counts.tolist()
                    if hasattr(algorithm, 'rewards'):
                        stats['arm_rewards'] = algorithm.rewards.tolist()
                except:
                    pass
                
                return stats
            return {}
        
        # Return statistics for all categories
        all_stats = {}
        for cat in DecisionCategory:
            all_stats[cat.value] = self.get_statistics(cat)
        
        return all_stats
    
    def reset(self, category: Optional[DecisionCategory] = None):
        """Reset algorithms for specific category or all categories."""
        if category:
            if category in self.algorithms:
                n_arms = self.category_arms.get(category, 2)
                self.algorithms[category] = self._create_algorithm(n_arms)
                logger.info(f"Reset algorithm for {category.value}")
        else:
            for cat in DecisionCategory:
                n_arms = self.category_arms.get(cat, 2)
                self.algorithms[cat] = self._create_algorithm(n_arms)
            logger.info("Reset all algorithms")
    
    def save_model(self, filepath: str):
        """Save the decision engine state."""
        # Note: Contextual bandits algorithms are not easily serializable
        # This method is kept for interface compatibility but doesn't actually save
        logger.warning("Model persistence not supported for contextual bandits algorithms")
        logger.info(f"Model persistence requested for {filepath} but not implemented")
    
    def load_model(self, filepath: str):
        """Load the decision engine state."""
        # Note: Contextual bandits algorithms are not easily serializable
        # This method is kept for interface compatibility but doesn't actually load
        logger.warning("Model persistence not supported for contextual bandits algorithms")
        logger.info(f"Model loading requested for {filepath} but not implemented")

    def save_state(self, filepath: str):
        """Save the decision engine state."""
        # Note: Contextual bandits algorithms are not easily serializable
        # This method is kept for interface compatibility but doesn't actually save
        logger.warning("Model persistence not supported for contextual bandits algorithms")
        logger.info(f"Model persistence requested for {filepath} but not implemented")
    
    def load_state(self, filepath: str):
        """Load the decision engine state."""
        # Note: Contextual bandits algorithms are not easily serializable
        # This method is kept for interface compatibility but doesn't actually load
        logger.warning("Model persistence not supported for contextual bandits algorithms")
        logger.info(f"Model loading requested for {filepath} but not implemented")

    def save_algorithm_state_to_db(self, db_instance, username: str, subject: str, topic: str, category: DecisionCategory):
        """Save the complete algorithm state to database for persistence."""
        try:
            algorithm = self.algorithms.get(category)
            if not algorithm:
                logger.warning(f"No algorithm found for category {category}")
                return False

            # Extract algorithm parameters based on type
            algorithm_type = self.algorithm_type
            arm_count = self.category_arms.get(category, 2)
            feature_dimension = self.context_dim

            # For LinUCB, we need to extract A matrices and b vectors
            if hasattr(algorithm, 'A') and hasattr(algorithm, 'b'):
                A_matrices = algorithm.A
                b_vectors = algorithm.b
            else:
                # Fallback for other algorithm types
                A_matrices = [np.identity(feature_dimension) for _ in range(arm_count)]
                b_vectors = [np.zeros(feature_dimension) for _ in range(arm_count)]

            # Extract additional parameters if available
            arm_pulls = getattr(algorithm, 'n_arms_pulled', [0] * arm_count)
            arm_rewards = getattr(algorithm, 'rewards', [0.0] * arm_count)
            algorithm_params = {
                'alpha': getattr(algorithm, 'alpha', 1.0),
                'n_choices': getattr(algorithm, 'nchoices', arm_count)
            }

            return db_instance.save_algorithm_state(
                username=username,
                subject=subject,
                topic=topic,
                category=category.value,
                algorithm_type=algorithm_type,
                arm_count=arm_count,
                feature_dimension=feature_dimension,
                A_matrices=A_matrices,
                b_vectors=b_vectors,
                arm_pulls=arm_pulls,
                arm_rewards=arm_rewards,
                algorithm_params=algorithm_params
            )
        except Exception as e:
            logger.error(f"Error saving algorithm state: {e}")
            return False

    def load_algorithm_state_from_db(self, db_instance, username: str, subject: str, topic: str, category: DecisionCategory):
        """Load the complete algorithm state from database for warm-starting."""
        try:
            state = db_instance.load_algorithm_state(username, subject, topic, category.value)
            if not state:
                logger.info(f"No saved state found for {category.value}")
                return False

            # Recreate algorithm with saved state
            algorithm = self._create_algorithm(state['arm_count'])
            
            # Restore algorithm state if possible
            if hasattr(algorithm, 'A') and hasattr(algorithm, 'b'):
                algorithm.A = state['A_matrices']
                algorithm.b = state['b_vectors']
            
            # Restore additional parameters if available
            if hasattr(algorithm, 'n_arms_pulled'):
                algorithm.n_arms_pulled = state['arm_pulls']
            if hasattr(algorithm, 'rewards'):
                algorithm.rewards = state['arm_rewards']

            # Update the algorithm in our dictionary
            self.algorithms[category] = algorithm
            
            logger.info(f"Successfully loaded algorithm state for {category.value}")
            return True
        except Exception as e:
            logger.error(f"Error loading algorithm state: {e}")
            return False

    def generate_decision_reasoning(self, category: DecisionCategory, context_vector: ContextVector, 
                                  arm_index: int, decision_name: str, cost: float) -> str:
        """Generate human-readable reasoning for the decision made."""
        try:
            algorithm = self.algorithms.get(category)
            if not algorithm:
                return "No algorithm available for this decision category."

            # Get algorithm statistics
            arm_stats = self.get_arm_statistics(category)
            
            # Generate reasoning based on algorithm type and context
            reasoning_parts = []
            
            # Context-based reasoning
            context_features = context_vector.to_dict()
            high_impact_features = []
            for feature, value in context_features.items():
                if feature in ['gpa', 'motivation_level', 'attention_span'] and value > 7:
                    high_impact_features.append(f"{feature}: {value}")
                elif feature in ['previous_success_rate'] and value > 0.8:
                    high_impact_features.append(f"{feature}: {value:.2f}")
            
            if high_impact_features:
                reasoning_parts.append(f"Student shows strong indicators: {', '.join(high_impact_features)}")
            
            # Algorithm-specific reasoning
            if self.algorithm_type == "LinUCB":
                if arm_stats.get('total_pulls', 0) < 10:
                    reasoning_parts.append("Algorithm is still exploring due to limited data")
                else:
                    best_arm = max(range(len(arm_stats.get('avg_rewards', [0]))), 
                                 key=lambda i: arm_stats.get('avg_rewards', [0])[i])
                    if arm_index == best_arm:
                        reasoning_parts.append("Selected best-performing arm based on historical performance")
                    else:
                        reasoning_parts.append("Exploration: selected alternative arm to gather more data")
            
            elif self.algorithm_type == "EpsilonGreedy":
                epsilon = getattr(algorithm, 'current_epsilon', 0.1)
                if epsilon > 0.05:
                    reasoning_parts.append(f"Exploration phase (ε={epsilon:.3f}): exploring to discover better strategies")
                else:
                    reasoning_parts.append("Exploitation phase: using learned best strategy")
            
            # Cost-based reasoning
            if cost > 0.05:
                reasoning_parts.append(f"Higher cost strategy (${cost:.3f}) selected for potentially better learning outcomes")
            else:
                reasoning_parts.append(f"Cost-effective strategy (${cost:.3f}) chosen")
            
            # Decision-specific reasoning
            if category == DecisionCategory.TEACHER_AI_DECISION:
                if arm_index == 0:  # AI Model
                    reasoning_parts.append("AI teaching model selected for consistent, personalized instruction")
                else:  # Human Teacher
                    reasoning_parts.append("Human teacher approach selected for complex, nuanced explanations")
            
            return " | ".join(reasoning_parts) if reasoning_parts else "Decision made based on current algorithm state"
            
        except Exception as e:
            logger.error(f"Error generating decision reasoning: {e}")
            return "Decision reasoning unavailable"

    def get_arm_statistics(self, category: DecisionCategory) -> Dict[str, Any]:
        """Get detailed statistics for arms in a category."""
        try:
            algorithm = self.algorithms.get(category)
            if not algorithm:
                return {}

            arm_count = self.category_arms.get(category, 2)
            stats = {
                'total_pulls': 0,
                'arm_pulls': [0] * arm_count,
                'avg_rewards': [0.0] * arm_count,
                'total_rewards': [0.0] * arm_count
            }

            # Extract statistics based on algorithm type
            if hasattr(algorithm, 'n_arms_pulled'):
                stats['arm_pulls'] = algorithm.n_arms_pulled
                stats['total_pulls'] = sum(algorithm.n_arms_pulled)
            
            if hasattr(algorithm, 'rewards'):
                stats['total_rewards'] = algorithm.rewards
                stats['avg_rewards'] = [
                    stats['total_rewards'][i] / max(1, stats['arm_pulls'][i]) 
                    for i in range(arm_count)
                ]

            return stats
        except Exception as e:
            logger.error(f"Error getting arm statistics: {e}")
            return {}


# Convenience function for Streamlit integration
def initialize_decision_engine(session_state: st.session_state,
                             embedding_model,
                             algorithm_type: str = "LinUCB") -> DecisionEngine:
    """
    Initialize the decision engine in Streamlit session state.
    
    Args:
        session_state: Streamlit session state
        embedding_model: Model for generating embeddings
        algorithm_type: Type of contextual bandit algorithm to use
        
    Returns:
        Initialized decision engine
    """
    if 'decision_engine' not in session_state:
        session_state.decision_engine = DecisionEngine(
            embedding_model=embedding_model,
            context_dim=11,  # Based on ContextVector dimensions
            algorithm_type=algorithm_type
        )
        logger.info(f"Advanced decision engine initialized in session state with {algorithm_type}")
    
    return session_state.decision_engine 