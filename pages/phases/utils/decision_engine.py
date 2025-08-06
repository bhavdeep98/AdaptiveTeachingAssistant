"""
Generic Decision Engine for AdaptiveEd

A reusable decision engine implementing various multi-armed bandit algorithms
and policy training methods. Designed to be context-agnostic and easily 
configurable for different use cases (learning, assessment, etc.).

Features:
- Multiple bandit algorithms (LinUCB, UCB1, Thompson Sampling, Epsilon-Greedy)
- Policy training with reward feedback
- Context-aware decision making
- Performance analytics and visualization
- Easy arm configuration and reward specification
"""

import streamlit as st
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod
import json
import math
from collections import defaultdict, deque


@dataclass
class Arm:
    """Represents a decision arm/action in the bandit."""
    id: str
    name: str
    description: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Decision:
    """Result of a decision made by the engine."""
    chosen_arm: Arm
    confidence: float
    exploration_factor: float
    algorithm_used: str
    context_vector: Optional[np.ndarray]
    all_arm_scores: Dict[str, float]
    timestamp: datetime
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Reward:
    """Reward feedback for a decision."""
    decision_id: str
    reward_value: float
    timestamp: datetime
    reward_components: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


class BanditAlgorithm(ABC):
    """Abstract base class for bandit algorithms."""
    
    @abstractmethod
    def select_arm(self, context: Optional[np.ndarray], arms: List[Arm]) -> Tuple[Arm, Dict[str, Any]]:
        """Select an arm given context and available arms."""
        pass
    
    @abstractmethod
    def update(self, arm: Arm, context: Optional[np.ndarray], reward: float):
        """Update the algorithm with reward feedback."""
        pass
    
    @abstractmethod
    def get_arm_statistics(self, arm: Arm) -> Dict[str, Any]:
        """Get statistics for a specific arm."""
        pass


class LinUCBAlgorithm(BanditAlgorithm):
    """Linear Upper Confidence Bound algorithm for contextual bandits."""
    
    def __init__(self, n_features: int, alpha: float = 1.0):
        self.n_features = n_features
        self.alpha = alpha
        self.A = {}  # A matrices for each arm
        self.b = {}  # b vectors for each arm
        
    def _initialize_arm(self, arm: Arm):
        """Initialize matrices for a new arm."""
        if arm.id not in self.A:
            self.A[arm.id] = np.identity(self.n_features)
            self.b[arm.id] = np.zeros(self.n_features)
    
    def select_arm(self, context: Optional[np.ndarray], arms: List[Arm]) -> Tuple[Arm, Dict[str, Any]]:
        if context is None:
            context = np.zeros(self.n_features)
        
        arm_scores = {}
        best_arm = None
        best_score = -np.inf
        
        for arm in arms:
            self._initialize_arm(arm)
            
            A_inv = np.linalg.inv(self.A[arm.id])
            theta = A_inv @ self.b[arm.id]
            
            # UCB calculation
            confidence_width = self.alpha * np.sqrt(context.T @ A_inv @ context)
            ucb_score = theta.T @ context + confidence_width
            
            arm_scores[arm.id] = float(ucb_score)
            
            if ucb_score > best_score:
                best_score = ucb_score
                best_arm = arm
        
        metadata = {
            "algorithm": "LinUCB",
            "confidence_width": float(confidence_width),
            "estimated_reward": float(theta.T @ context),
            "exploration_bonus": float(confidence_width)
        }
        
        return best_arm, {"arm_scores": arm_scores, "metadata": metadata}
    
    def update(self, arm: Arm, context: Optional[np.ndarray], reward: float):
        if context is None:
            context = np.zeros(self.n_features)
            
        self._initialize_arm(arm)
        
        # Update A and b matrices
        self.A[arm.id] += np.outer(context, context)
        self.b[arm.id] += reward * context
    
    def get_arm_statistics(self, arm: Arm) -> Dict[str, Any]:
        if arm.id not in self.A:
            return {"pulls": 0, "estimated_reward": 0.0, "confidence": 0.0}
        
        A_inv = np.linalg.inv(self.A[arm.id])
        theta = A_inv @ self.b[arm.id]
        
        return {
            "pulls": int(np.trace(self.A[arm.id]) - self.n_features),
            "estimated_reward": float(np.mean(theta)),
            "confidence": float(np.trace(A_inv)),
            "theta_norm": float(np.linalg.norm(theta))
        }


class UCB1Algorithm(BanditAlgorithm):
    """Upper Confidence Bound algorithm for non-contextual bandits."""
    
    def __init__(self, confidence_level: float = 2.0):
        self.confidence_level = confidence_level
        self.arm_counts = defaultdict(int)
        self.arm_rewards = defaultdict(float)
        self.total_pulls = 0
    
    def select_arm(self, context: Optional[np.ndarray], arms: List[Arm]) -> Tuple[Arm, Dict[str, Any]]:
        arm_scores = {}
        
        # If any arm hasn't been pulled, select it
        for arm in arms:
            if self.arm_counts[arm.id] == 0:
                arm_scores[arm.id] = float('inf')
            else:
                avg_reward = self.arm_rewards[arm.id] / self.arm_counts[arm.id]
                confidence_bonus = self.confidence_level * math.sqrt(
                    math.log(self.total_pulls) / self.arm_counts[arm.id]
                )
                arm_scores[arm.id] = avg_reward + confidence_bonus
        
        best_arm = max(arms, key=lambda arm: arm_scores[arm.id])
        
        metadata = {
            "algorithm": "UCB1",
            "total_pulls": self.total_pulls,
            "exploration_bonus": arm_scores[best_arm.id] - (self.arm_rewards[best_arm.id] / max(1, self.arm_counts[best_arm.id]))
        }
        
        return best_arm, {"arm_scores": arm_scores, "metadata": metadata}
    
    def update(self, arm: Arm, context: Optional[np.ndarray], reward: float):
        self.arm_counts[arm.id] += 1
        self.arm_rewards[arm.id] += reward
        self.total_pulls += 1
    
    def get_arm_statistics(self, arm: Arm) -> Dict[str, Any]:
        count = self.arm_counts[arm.id]
        return {
            "pulls": count,
            "total_reward": self.arm_rewards[arm.id],
            "average_reward": self.arm_rewards[arm.id] / max(1, count),
            "confidence": math.sqrt(math.log(max(1, self.total_pulls)) / max(1, count)) if count > 0 else 0.0
        }


class EpsilonGreedyAlgorithm(BanditAlgorithm):
    """Epsilon-greedy algorithm with decaying exploration."""
    
    def __init__(self, initial_epsilon: float = 0.1, decay_rate: float = 0.995):
        self.initial_epsilon = initial_epsilon
        self.current_epsilon = initial_epsilon
        self.decay_rate = decay_rate
        self.arm_counts = defaultdict(int)
        self.arm_rewards = defaultdict(float)
        self.total_pulls = 0
    
    def select_arm(self, context: Optional[np.ndarray], arms: List[Arm]) -> Tuple[Arm, Dict[str, Any]]:
        arm_scores = {}
        
        # Calculate average rewards
        for arm in arms:
            count = self.arm_counts[arm.id]
            arm_scores[arm.id] = self.arm_rewards[arm.id] / max(1, count)
        
        # Epsilon-greedy selection
        if np.random.random() < self.current_epsilon:
            # Explore: random selection
            chosen_arm = np.random.choice(arms)
            exploration_factor = 1.0
        else:
            # Exploit: best arm
            chosen_arm = max(arms, key=lambda arm: arm_scores[arm.id])
            exploration_factor = 0.0
        
        # Decay epsilon
        self.current_epsilon *= self.decay_rate
        
        metadata = {
            "algorithm": "EpsilonGreedy",
            "epsilon": self.current_epsilon,
            "exploration_factor": exploration_factor,
            "total_pulls": self.total_pulls
        }
        
        return chosen_arm, {"arm_scores": arm_scores, "metadata": metadata}
    
    def update(self, arm: Arm, context: Optional[np.ndarray], reward: float):
        self.arm_counts[arm.id] += 1
        self.arm_rewards[arm.id] += reward
        self.total_pulls += 1
    
    def get_arm_statistics(self, arm: Arm) -> Dict[str, Any]:
        count = self.arm_counts[arm.id]
        return {
            "pulls": count,
            "total_reward": self.arm_rewards[arm.id],
            "average_reward": self.arm_rewards[arm.id] / max(1, count),
            "exploration_rate": self.current_epsilon
        }


class DecisionEngine:
    """
    Generic decision engine with configurable bandit algorithms and policy training.
    
    Can be used for any decision-making scenario where you need to:
    1. Define multiple actions/arms
    2. Make context-aware decisions
    3. Learn from reward feedback
    4. Track performance over time
    """
    
    def __init__(self, 
                 engine_id: str,
                 algorithm_type: str = "LinUCB",
                 algorithm_params: Optional[Dict[str, Any]] = None):
        """
        Initialize the decision engine.
        
        Args:
            engine_id: Unique identifier for this engine instance
            algorithm_type: Type of bandit algorithm ("LinUCB", "UCB1", "EpsilonGreedy")
            algorithm_params: Parameters for the chosen algorithm
        """
        self.engine_id = engine_id
        self.algorithm_type = algorithm_type
        
        # Initialize algorithm
        if algorithm_params is None:
            algorithm_params = {}
        
        self.algorithm = self._create_algorithm(algorithm_type, algorithm_params)
        
        # Decision tracking
        self.arms = {}
        self.decisions = []
        self.rewards = []
        self.context_generators = {}
        self.reward_functions = {}
        
        # Performance tracking
        self.performance_history = deque(maxlen=1000)
        self.session_start = datetime.now()
    
    def register_arm(self, arm: Arm):
        """Register a decision arm/action."""
        self.arms[arm.id] = arm
    
    def register_arms(self, arms: List[Arm]):
        """Register multiple arms at once."""
        for arm in arms:
            self.register_arm(arm)
    
    def register_context_generator(self, name: str, generator_func: Callable[[Any], np.ndarray]):
        """
        Register a context generator function.
        
        Args:
            name: Name of the context generator
            generator_func: Function that takes input and returns context vector
        """
        self.context_generators[name] = generator_func
    
    def register_reward_function(self, name: str, reward_func: Callable[[Decision, Any], float]):
        """
        Register a reward calculation function.
        
        Args:
            name: Name of the reward function
            reward_func: Function that takes decision and outcome, returns reward
        """
        self.reward_functions[name] = reward_func
    
    def make_decision(self, 
                     context_data: Any = None,
                     context_generator: Optional[str] = None,
                     available_arms: Optional[List[str]] = None) -> Decision:
        """
        Make a decision using the bandit algorithm.
        
        Args:
            context_data: Raw data to generate context from
            context_generator: Name of registered context generator to use
            available_arms: List of arm IDs to choose from (None = all arms)
            
        Returns:
            Decision object with chosen arm and metadata
        """
        # Generate context vector
        context_vector = None
        if context_data is not None and context_generator is not None:
            if context_generator in self.context_generators:
                context_vector = self.context_generators[context_generator](context_data)
        
        # Get available arms
        if available_arms is None:
            arms_to_choose = list(self.arms.values())
        else:
            arms_to_choose = [self.arms[arm_id] for arm_id in available_arms if arm_id in self.arms]
        
        if not arms_to_choose:
            raise ValueError("No arms available for decision making")
        
        # Make decision using algorithm
        chosen_arm, algorithm_result = self.algorithm.select_arm(context_vector, arms_to_choose)
        
        # Create decision object
        decision = Decision(
            chosen_arm=chosen_arm,
            confidence=algorithm_result.get("metadata", {}).get("confidence", 0.5),
            exploration_factor=algorithm_result.get("metadata", {}).get("exploration_factor", 0.0),
            algorithm_used=self.algorithm_type,
            context_vector=context_vector,
            all_arm_scores=algorithm_result.get("arm_scores", {}),
            timestamp=datetime.now(),
            metadata={
                "engine_id": self.engine_id,
                "algorithm_metadata": algorithm_result.get("metadata", {}),
                "available_arms": [arm.id for arm in arms_to_choose]
            }
        )
        
        # Store decision
        self.decisions.append(decision)
        
        return decision
    
    def provide_reward(self, 
                      decision: Decision, 
                      reward_value: float,
                      reward_components: Optional[Dict[str, float]] = None,
                      auto_update: bool = True) -> Reward:
        """
        Provide reward feedback for a decision.
        
        Args:
            decision: The decision to provide reward for
            reward_value: Numeric reward value
            reward_components: Breakdown of reward components
            auto_update: Whether to automatically update the algorithm
            
        Returns:
            Reward object
        """
        reward = Reward(
            decision_id=f"{decision.timestamp}_{decision.chosen_arm.id}",
            reward_value=reward_value,
            reward_components=reward_components or {},
            timestamp=datetime.now(),
            metadata={"engine_id": self.engine_id}
        )
        
        self.rewards.append(reward)
        
        # Update algorithm
        if auto_update:
            self.algorithm.update(decision.chosen_arm, decision.context_vector, reward_value)
        
        # Track performance
        self.performance_history.append({
            "timestamp": reward.timestamp,
            "reward": reward_value,
            "arm": decision.chosen_arm.id,
            "exploration": decision.exploration_factor
        })
        
        return reward
    
    def calculate_reward(self, decision: Decision, outcome_data: Any, reward_function: str) -> float:
        """
        Calculate reward using a registered reward function.
        
        Args:
            decision: The decision made
            outcome_data: Data about the outcome
            reward_function: Name of registered reward function
            
        Returns:
            Calculated reward value
        """
        if reward_function not in self.reward_functions:
            raise ValueError(f"Reward function '{reward_function}' not registered")
        
        return self.reward_functions[reward_function](decision, outcome_data)
    
    def get_arm_performance(self, arm_id: str) -> Dict[str, Any]:
        """Get performance statistics for a specific arm."""
        if arm_id not in self.arms:
            return {}
        
        arm = self.arms[arm_id]
        algorithm_stats = self.algorithm.get_arm_statistics(arm)
        
        # Calculate additional stats from decision history
        arm_decisions = [d for d in self.decisions if d.chosen_arm.id == arm_id]
        arm_rewards = [r for r in self.rewards if any(d.chosen_arm.id == arm_id and 
                      f"{d.timestamp}_{d.chosen_arm.id}" == r.decision_id for d in self.decisions)]
        
        return {
            **algorithm_stats,
            "decisions_made": len(arm_decisions),
            "rewards_received": len(arm_rewards),
            "average_confidence": np.mean([d.confidence for d in arm_decisions]) if arm_decisions else 0,
            "recent_performance": np.mean([r.reward_value for r in arm_rewards[-5:]]) if arm_rewards else 0
        }
    
    def get_engine_analytics(self) -> Dict[str, Any]:
        """Get comprehensive engine analytics."""
        total_decisions = len(self.decisions)
        total_rewards = len(self.rewards)
        
        # Calculate overall performance
        recent_rewards = [p["reward"] for p in list(self.performance_history)[-20:]]
        overall_performance = np.mean(recent_rewards) if recent_rewards else 0
        
        # Exploration vs exploitation balance
        recent_decisions = self.decisions[-20:] if len(self.decisions) >= 20 else self.decisions
        exploration_rate = np.mean([d.exploration_factor for d in recent_decisions]) if recent_decisions else 0
        
        # Arm distribution
        arm_distribution = {}
        for decision in self.decisions:
            arm_id = decision.chosen_arm.id
            arm_distribution[arm_id] = arm_distribution.get(arm_id, 0) + 1
        
        return {
            "engine_id": self.engine_id,
            "algorithm_type": self.algorithm_type,
            "total_decisions": total_decisions,
            "total_rewards": total_rewards,
            "overall_performance": overall_performance,
            "exploration_rate": exploration_rate,
            "arm_distribution": arm_distribution,
            "session_duration": datetime.now() - self.session_start,
            "arms_registered": len(self.arms),
            "context_generators": len(self.context_generators),
            "reward_functions": len(self.reward_functions)
        }
    
    def render_analytics_dashboard(self):
        """Render Streamlit analytics dashboard."""
        st.markdown(f"#### 🎯 Decision Engine: {self.engine_id}")
        
        analytics = self.get_engine_analytics()
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Decisions", analytics["total_decisions"])
        with col2:
            st.metric("Performance", f"{analytics['overall_performance']:.2f}")
        with col3:
            st.metric("Exploration Rate", f"{analytics['exploration_rate']:.1%}")
        with col4:
            st.metric("Arms Active", len([k for k, v in analytics['arm_distribution'].items() if v > 0]))
        
        # Arm performance table
        if self.arms:
            st.markdown("**Arm Performance:**")
            arm_data = []
            for arm_id, arm in self.arms.items():
                perf = self.get_arm_performance(arm_id)
                arm_data.append({
                    "Arm": arm.name,
                    "Decisions": perf.get("decisions_made", 0),
                    "Avg Reward": f"{perf.get('average_reward', 0):.3f}",
                    "Confidence": f"{perf.get('average_confidence', 0):.2f}",
                    "Recent": f"{perf.get('recent_performance', 0):.3f}"
                })
            
            if arm_data:
                st.dataframe(arm_data)
        
        # Performance chart
        if self.performance_history:
            st.markdown("**Recent Performance:**")
            recent_data = list(self.performance_history)[-50:]
            rewards = [p["reward"] for p in recent_data]
            st.line_chart(rewards)
    
    def _create_algorithm(self, algorithm_type: str, params: Dict[str, Any]) -> BanditAlgorithm:
        """Create bandit algorithm instance."""
        if algorithm_type == "LinUCB":
            return LinUCBAlgorithm(
                n_features=params.get("n_features", 10),
                alpha=params.get("alpha", 1.0)
            )
        elif algorithm_type == "UCB1":
            return UCB1Algorithm(
                confidence_level=params.get("confidence_level", 2.0)
            )
        elif algorithm_type == "EpsilonGreedy":
            return EpsilonGreedyAlgorithm(
                initial_epsilon=params.get("initial_epsilon", 0.1),
                decay_rate=params.get("decay_rate", 0.995)
            )
        else:
            raise ValueError(f"Unknown algorithm type: {algorithm_type}")
    
    def save_state(self) -> Dict[str, Any]:
        """Save engine state for persistence."""
        return {
            "engine_id": self.engine_id,
            "algorithm_type": self.algorithm_type,
            "arms": {k: {
                "id": v.id,
                "name": v.name,
                "description": v.description,
                "parameters": v.parameters,
                "metadata": v.metadata
            } for k, v in self.arms.items()},
            "decisions_count": len(self.decisions),
            "rewards_count": len(self.rewards),
            "session_start": self.session_start.isoformat()
        }
    
    def reset_session(self):
        """Reset the engine for a new session."""
        self.decisions.clear()
        self.rewards.clear()
        self.performance_history.clear()
        self.session_start = datetime.now()
        
        # Reset algorithm state
        self.algorithm = self._create_algorithm(self.algorithm_type, {})


# ============================================================================
# UTILITY FUNCTIONS FOR COMMON USE CASES
# ============================================================================

def create_learning_decision_engine(n_features: int = 10) -> DecisionEngine:
    """Create a decision engine configured for learning phase decisions."""
    engine = DecisionEngine("learning_engine", "LinUCB", {"n_features": n_features})
    
    # Register common learning arms
    learning_arms = [
        Arm("direct_teaching", "Direct Teaching", 
            "Provide direct instruction through lectures and explanations"),
        Arm("indirect_teaching", "Indirect Teaching", 
            "Guide student through discovery and problem-solving"),
        Arm("scaffolding", "Scaffolding", 
            "Provide structured support and guidance")
    ]
    
    engine.register_arms(learning_arms)
    return engine


def create_assessment_decision_engine(n_features: int = 10) -> DecisionEngine:
    """Create a decision engine configured for assessment phase decisions."""
    engine = DecisionEngine("assessment_engine", "LinUCB", {"n_features": n_features})
    
    # Register common assessment arms
    assessment_arms = [
        Arm("continue_assessment", "Continue Assessment", 
            "Continue with current line of questioning"),
        Arm("provide_scaffolding", "Provide Scaffolding", 
            "Offer hints or support to help student"),
        Arm("challenge_deeper", "Challenge Deeper", 
            "Ask more challenging follow-up questions")
    ]
    
    engine.register_arms(assessment_arms)
    return engine