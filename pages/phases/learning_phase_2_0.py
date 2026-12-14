# learning_phase_2_0.py
# Systems-thinking Learning Phase (2.0): brief, affect-aware, tool-backed, decision-engine driven.

import os, math, json, time, re
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Tuple, Sequence
from enum import Enum

import streamlit as st
import numpy as np
import requests

# --- Your decision engine (required) ---
from decision_engine import DecisionEngine, DecisionCategory, ContextVector
from pages.phases.utils.decision_engine import Arm

# --- Optional OpenAI (LLM) ---
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

# Import utilities
from pages.utils.logging_config import get_phase_logger
from pages.phases.utils.ai_functions import add_token_usage, save_conversation_to_file
from pages.phases.utils.session_utils import initialize_session_variables
from pages.phases.utils.text_to_speech import add_simple_tts_button, render_tts_settings

# Import new agentic components
from pages.utils.context_builder import ContextBuilder, extract_conversation_features, update_mastery_from_outcome
from pages.phases.utils.agentic_planner import AgenticPlanner
from pages.phases.study_mode_interface import integrate_study_mode_with_learning_phase

# Import database
try:
    from shared_database import UserDatabase
except ImportError:
    pass

# =============================================================================
# Enhanced Conversation Management (LangChain-inspired)
# =============================================================================

@dataclass
class ConversationMessage:
    """Enhanced message structure for better conversation management."""
    role: str  # "user", "assistant", "system"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    tool_used: Optional[str] = None
    confidence_score: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "tool_used": self.tool_used,
            "confidence_score": self.confidence_score
        }

class ConversationManager:
    """Enhanced conversation management with history trimming and context management."""
    
    def __init__(self, max_tokens: int = 4000, max_messages: int = 20):
        self.max_tokens = max_tokens
        self.max_messages = max_messages
        self.messages: List[ConversationMessage] = []
        self.system_context: Dict[str, Any] = {}
    
    def add_message(self, role: str, content: str, **kwargs) -> None:
        """Add a message to the conversation."""
        message = ConversationMessage(
            role=role,
            content=content,
            metadata=kwargs.get("metadata", {}),
            tool_used=kwargs.get("tool_used"),
            confidence_score=kwargs.get("confidence_score")
        )
        self.messages.append(message)
        self._trim_history()
    
    def _trim_history(self) -> None:
        """Trim conversation history to stay within limits."""
        if len(self.messages) > self.max_messages:
            # Keep system messages and recent messages
            system_messages = [msg for msg in self.messages if msg.role == "system"]
            recent_messages = self.messages[-self.max_messages + len(system_messages):]
            self.messages = system_messages + recent_messages
    
    def get_context_window(self, include_system: bool = True) -> List[Dict[str, str]]:
        """Get messages in format suitable for LLM context window."""
        messages = []
        if include_system:
            system_messages = [msg for msg in self.messages if msg.role == "system"]
            messages.extend([{"role": msg.role, "content": msg.content} for msg in system_messages])
        
        # Add recent conversation messages
        recent_messages = [msg for msg in self.messages if msg.role != "system"][-self.max_messages:]
        messages.extend([{"role": msg.role, "content": msg.content} for msg in recent_messages])
        
        return messages
    
    def get_conversation_summary(self) -> str:
        """Generate a summary of the conversation for context."""
        if len(self.messages) < 3:
            return "Conversation just started."
        
        user_messages = [msg.content for msg in self.messages if msg.role == "user"]
        if not user_messages:
            return "No user messages yet."
        
        # Create a simple summary based on recent user messages
        recent_user_messages = user_messages[-3:]  # Last 3 user messages
        summary = "Recent conversation topics: " + "; ".join([msg[:50] + "..." if len(msg) > 50 else msg for msg in recent_user_messages])
        return summary

class RAGDocumentManager:
    """Document manager for RAG (Retrieval Augmented Generation) functionality."""
    
    def __init__(self):
        self.documents: List[Dict[str, Any]] = []
        self.embeddings = None
        self.vector_store = None
    
    def add_document(self, content: str, source: str, metadata: Dict[str, Any] = None) -> None:
        """Add a document to the RAG system."""
        doc = {
            "content": content,
            "source": source,
            "metadata": metadata or {},
            "timestamp": datetime.now().isoformat()
        }
        self.documents.append(doc)
    
    def search_documents(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Search documents for relevant content."""
        # Simple keyword-based search for now
        # In production, you'd use proper vector embeddings
        query_lower = query.lower()
        relevant_docs = []
        
        for doc in self.documents:
            content_lower = doc["content"].lower()
            if query_lower in content_lower:
                relevant_docs.append(doc)
        
        # Sort by relevance (simple word overlap)
        relevant_docs.sort(key=lambda x: self._calculate_relevance(query_lower, x["content"].lower()), reverse=True)
        return relevant_docs[:top_k]
    
    def _calculate_relevance(self, query: str, content: str) -> float:
        """Calculate relevance score between query and content."""
        query_words = set(query.split())
        content_words = set(content.split())
        if not query_words:
            return 0.0
        
        intersection = query_words.intersection(content_words)
        return len(intersection) / len(query_words)

# =============================================================================
# Enhanced Contextual Bandits System
# =============================================================================

class TeachingTool(Enum):
    """Enumeration of available teaching tools and strategies."""
    # Systems Thinking Tools
    PROBLEM_DECOMPOSITION = "problem_decomposition"
    CAUSAL_LOOP_DIAGRAM = "causal_loop_diagram"
    STOCK_FLOW_MODEL = "stock_flow_model"
    FEEDBACK_LOOP_ANALYSIS = "feedback_loop_analysis"
    BOUNDARY_SETTING = "boundary_setting"
    
    # Mental Model Tools
    CONCEPT_MAPPING = "concept_mapping"
    METACOGNITIVE_PROMPT = "metacognitive_prompt"
    TRANSFER_BRIDGE = "transfer_bridge"
    ERROR_PATTERN_ANALYSIS = "error_pattern_analysis"
    
    # Learning Scaffolding Tools
    SOCRATIC_QUESTIONING = "socratic_questioning"
    CASE_STUDY_ANALYSIS = "case_study_analysis"
    SIMULATION_MODELING = "simulation_modeling"
    STEP_BY_STEP_GUIDANCE = "step_by_step_guidance"
    
    # Entry Point Tools
    VISUAL_REPRESENTATION = "visual_representation"
    PHYSICAL_ANALOGY = "physical_analogy"
    MATHEMATICAL_FOUNDATION = "mathematical_foundation"
    HISTORICAL_CONTEXT = "historical_context"
    
    # Problem-Solving Tools
    DECOMPOSITION_TOOL = "decomposition_tool"
    PATTERN_RECOGNITION = "pattern_recognition"
    ASSUMPTION_TESTING = "assumption_testing"
    VERIFICATION_TOOL = "verification_tool"

class StudentProfile:
    """Enhanced student profile for personalization."""
    
    def __init__(self):
        # Cognitive Profile
        self.learning_style = "mixed"  # visual, analytical, hands-on, conceptual
        self.attention_span = 30  # minutes
        self.cognitive_load_capacity = 0.7  # 0-1 scale
        self.problem_solving_style = "linear"  # linear, iterative, systematic
        
        # Experience Level
        self.prior_knowledge = 0.3  # 0-1 scale
        self.systems_thinking_experience = 0.2  # 0-1 scale
        self.domain_experience = 0.4  # 0-1 scale
        
        # Motivation & Engagement
        self.motivation_level = 7  # 1-10 scale
        self.intrinsic_motivation = 0.6  # 0-1 scale
        self.engagement_triggers = ["curiosity", "challenge", "mastery"]
        
        # Learning Patterns
        self.learning_velocity = 0.5  # 0-1 scale
        self.error_patterns = []  # List of common error types
        self.transfer_ability = 0.4  # 0-1 scale
        
        # Session Context
        self.time_of_day = datetime.now().hour
        self.session_duration = 0  # minutes
        self.fatigue_level = 0.0  # 0-1 scale
        self.engagement_score = 0.5  # 0-1 scale
    
    def to_context_vector(self) -> np.ndarray:
        """Convert student profile to context vector for bandit decisions."""
        return np.array([
            # Cognitive factors
            self.cognitive_load_capacity,
            self.attention_span / 60.0,  # Normalize to 0-1
            self.problem_solving_style_score(),
            
            # Experience factors
            self.prior_knowledge,
            self.systems_thinking_experience,
            self.domain_experience,
            
            # Motivation factors
            self.motivation_level / 10.0,
            self.intrinsic_motivation,
            self.engagement_score,
            
            # Session factors
            self.fatigue_level,
            self.session_duration / 120.0,  # Normalize to 2 hours max
            self.time_of_day / 24.0
        ], dtype=float)
    
    def problem_solving_style_score(self) -> float:
        """Convert problem solving style to numerical score."""
        style_scores = {
            "linear": 0.3,
            "iterative": 0.7,
            "systematic": 0.9
        }
        return style_scores.get(self.problem_solving_style, 0.5)
    
    def update_from_interaction(self, interaction_data: Dict[str, Any]):
        """Update profile based on interaction feedback."""
        if "engagement_score" in interaction_data:
            self.engagement_score = interaction_data["engagement_score"]
        if "fatigue_level" in interaction_data:
            self.fatigue_level = interaction_data["fatigue_level"]
        if "error_pattern" in interaction_data:
            self.error_patterns.append(interaction_data["error_pattern"])

class EnhancedDecisionEngine:
    """Enhanced decision engine with multiple contextual bandits for different teaching tools."""
    
    def __init__(self, embedding_model=None):
        self.embedding_model = embedding_model
        self.student_profile = StudentProfile()
        
        # Multiple bandits for different decision categories
        self.bandits = {
            "entry_point": self._create_bandit("entry_point", 4),  # Visual, Analogy, Math, History
            "systems_thinking": self._create_bandit("systems_thinking", 5),  # Problem decomp, causal loops, etc.
            "mental_models": self._create_bandit("mental_models", 4),  # Concept mapping, metacognitive, etc.
            "scaffolding": self._create_bandit("scaffolding", 4),  # Socratic, case study, simulation, step-by-step
            "problem_solving": self._create_bandit("problem_solving", 4),  # Decomposition, pattern recognition, etc.
        }
        
        # Learning phase tracking
        self.current_phase = "exploration"  # exploration, learning, personalization
        self.exploration_threshold = 20  # decisions before switching to contextual
        self.total_decisions = 0
        self.epsilon = 0.3  # Initial exploration rate
        
        # Performance tracking
        self.tool_performance = {tool: {"success": 0, "total": 0} for tool in TeachingTool}
        self.phase_performance = {"exploration": 0.0, "learning": 0.0, "personalization": 0.0}
    
    def _create_bandit(self, category: str, n_arms: int):
        """Create a contextual bandit for a specific category."""
        from pages.phases.utils.decision_engine import LinUCBAlgorithm
        return LinUCBAlgorithm(n_features=12, alpha=1.0)  # 12 features from enhanced context
    
    def select_teaching_tool(self, context: Dict[str, Any]) -> TeachingTool:
        """Select the best teaching tool based on current context and student profile."""
        self.total_decisions += 1
        
        # Update student profile from context
        self._update_student_profile(context)
        
        # Determine which bandit to use based on conversation phase
        bandit_category = self._determine_bandit_category(context)
        bandit = self.bandits[bandit_category]
        
        # Create context vector
        context_vector = self._create_context_vector(context)
        
        # Select tool using epsilon-greedy or contextual bandit
        if self.current_phase == "exploration" and self.total_decisions < self.exploration_threshold:
            # Exploration phase: use epsilon-greedy
            if np.random.random() < self.epsilon:
                tool = self._random_tool_for_category(bandit_category)
            else:
                tool = self._best_tool_for_category(bandit_category, context_vector)
        else:
            # Learning/Personalization phase: use contextual bandit
            tool = self._contextual_tool_selection(bandit, context_vector, bandit_category)
        
        # Update phase if needed
        self._update_learning_phase()
        
        return tool
    
    def _determine_bandit_category(self, context: Dict[str, Any]) -> str:
        """Determine which bandit category to use based on conversation context."""
        conversation_length = context.get("conversation_length", 0)
        topic_familiarity = context.get("topic_familiarity", 0.3)
        student_confusion = context.get("student_confusion", 0.0)
        
        if conversation_length < 3:
            return "entry_point"  # Start with entry points
        elif student_confusion > 0.7:
            return "scaffolding"  # Need more support
        elif topic_familiarity < 0.5:
            return "systems_thinking"  # Build understanding
        elif context.get("applying_concepts", False):
            return "problem_solving"  # Apply knowledge
        else:
            return "mental_models"  # Deepen understanding
    
    def _create_context_vector(self, context: Dict[str, Any]) -> np.ndarray:
        """Create enhanced context vector combining student profile and conversation context."""
        profile_vector = self.student_profile.to_context_vector()
        
        # Add conversation-specific context
        conversation_context = np.array([
            context.get("conversation_length", 0) / 20.0,  # Normalize
            context.get("topic_familiarity", 0.3),
            context.get("student_confusion", 0.0),
            context.get("engagement_level", 0.5),
            context.get("time_since_last_interaction", 0) / 300.0,  # 5 minutes max
            context.get("complexity_level", 0.5),
            context.get("success_rate", 0.5),
            context.get("error_frequency", 0.0),
        ])
        
        return np.concatenate([profile_vector, conversation_context])
    
    def _random_tool_for_category(self, category: str) -> TeachingTool:
        """Select a random tool for the given category."""
        category_tools = {
            "entry_point": [
                TeachingTool.VISUAL_REPRESENTATION,
                TeachingTool.PHYSICAL_ANALOGY,
                TeachingTool.MATHEMATICAL_FOUNDATION,
                TeachingTool.HISTORICAL_CONTEXT
            ],
            "systems_thinking": [
                TeachingTool.PROBLEM_DECOMPOSITION,
                TeachingTool.CAUSAL_LOOP_DIAGRAM,
                TeachingTool.STOCK_FLOW_MODEL,
                TeachingTool.FEEDBACK_LOOP_ANALYSIS,
                TeachingTool.BOUNDARY_SETTING
            ],
            "mental_models": [
                TeachingTool.CONCEPT_MAPPING,
                TeachingTool.METACOGNITIVE_PROMPT,
                TeachingTool.TRANSFER_BRIDGE,
                TeachingTool.ERROR_PATTERN_ANALYSIS
            ],
            "scaffolding": [
                TeachingTool.SOCRATIC_QUESTIONING,
                TeachingTool.CASE_STUDY_ANALYSIS,
                TeachingTool.SIMULATION_MODELING,
                TeachingTool.STEP_BY_STEP_GUIDANCE
            ],
            "problem_solving": [
                TeachingTool.DECOMPOSITION_TOOL,
                TeachingTool.PATTERN_RECOGNITION,
                TeachingTool.ASSUMPTION_TESTING,
                TeachingTool.VERIFICATION_TOOL
            ]
        }
        
        tools = category_tools.get(category, [TeachingTool.SOCRATIC_QUESTIONING])
        return np.random.choice(tools)
    
    def _best_tool_for_category(self, category: str, context_vector: np.ndarray) -> TeachingTool:
        """Select the best tool based on historical performance."""
        # For now, return a default tool - this would be enhanced with historical data
        return self._random_tool_for_category(category)
    
    def _contextual_tool_selection(self, bandit, context_vector: np.ndarray, category: str) -> TeachingTool:
        """Use contextual bandit to select tool."""
        # Convert context vector to the format expected by the bandit
        context_reshaped = context_vector.reshape(1, -1)
        
        # Create dummy arms for the bandit (in practice, these would be the actual tools)
        from pages.phases.utils.decision_engine import Arm
        arms = [Arm(f"tool_{i}", f"Tool {i}", f"Description {i}") for i in range(4)]
        
        # Get bandit prediction
        chosen_arm, metadata = bandit.select_arm(context_reshaped, arms)
        
        # Map arm back to teaching tool
        return self._map_arm_to_tool(chosen_arm, category)
    
    def _map_arm_to_tool(self, arm, category: str) -> TeachingTool:
        """Map bandit arm to teaching tool."""
        # This is a simplified mapping - in practice, you'd have more sophisticated logic
        tool_mapping = {
            "entry_point": [
                TeachingTool.VISUAL_REPRESENTATION,
                TeachingTool.PHYSICAL_ANALOGY,
                TeachingTool.MATHEMATICAL_FOUNDATION,
                TeachingTool.HISTORICAL_CONTEXT
            ],
            "systems_thinking": [
                TeachingTool.PROBLEM_DECOMPOSITION,
                TeachingTool.CAUSAL_LOOP_DIAGRAM,
                TeachingTool.STOCK_FLOW_MODEL,
                TeachingTool.FEEDBACK_LOOP_ANALYSIS
            ],
            "mental_models": [
                TeachingTool.CONCEPT_MAPPING,
                TeachingTool.METACOGNITIVE_PROMPT,
                TeachingTool.TRANSFER_BRIDGE,
                TeachingTool.ERROR_PATTERN_ANALYSIS
            ],
            "scaffolding": [
                TeachingTool.SOCRATIC_QUESTIONING,
                TeachingTool.CASE_STUDY_ANALYSIS,
                TeachingTool.SIMULATION_MODELING,
                TeachingTool.STEP_BY_STEP_GUIDANCE
            ],
            "problem_solving": [
                TeachingTool.DECOMPOSITION_TOOL,
                TeachingTool.PATTERN_RECOGNITION,
                TeachingTool.ASSUMPTION_TESTING,
                TeachingTool.VERIFICATION_TOOL
            ]
        }
        
        tools = tool_mapping.get(category, [TeachingTool.SOCRATIC_QUESTIONING])
        arm_index = int(arm.id.split("_")[-1]) if "_" in arm.id else 0
        return tools[arm_index % len(tools)]
    
    def _update_student_profile(self, context: Dict[str, Any]):
        """Update student profile based on interaction context."""
        if "engagement_score" in context:
            self.student_profile.engagement_score = context["engagement_score"]
        if "fatigue_level" in context:
            self.student_profile.fatigue_level = context["fatigue_level"]
        if "session_duration" in context:
            self.student_profile.session_duration = context["session_duration"]
    
    def _update_learning_phase(self):
        """Update the learning phase based on performance and decisions."""
        if self.total_decisions >= self.exploration_threshold:
            if self.current_phase == "exploration":
                self.current_phase = "learning"
                self.epsilon = 0.1  # Reduce exploration
            elif self.total_decisions >= 50 and self.phase_performance["learning"] > 0.7:
                self.current_phase = "personalization"
                self.epsilon = 0.05  # Minimal exploration
    
    def provide_feedback(self, tool: TeachingTool, feedback: str, context: Dict[str, Any]):
        """Provide feedback to update the bandit."""
        # Calculate reward based on feedback
        reward = self._calculate_reward(feedback, context)
        
        # Update tool performance
        self.tool_performance[tool]["total"] += 1
        if reward > 0:
            self.tool_performance[tool]["success"] += 1
        
        # Update phase performance
        self.phase_performance[self.current_phase] = (
            self.phase_performance[self.current_phase] * 0.9 + reward * 0.1
        )
        
        # Update exploration rate based on performance
        if self.phase_performance[self.current_phase] > 0.8:
            self.epsilon *= 0.95  # Reduce exploration if doing well
        else:
            self.epsilon *= 1.05  # Increase exploration if struggling
    
    def _calculate_reward(self, feedback: str, context: Dict[str, Any]) -> float:
        """Calculate reward based on feedback and context."""
        if feedback == "up":
            return 1.0
        elif feedback == "down":
            return -0.5
        else:
            # Implicit reward based on context
            engagement = context.get("engagement_score", 0.5)
            confusion = context.get("student_confusion", 0.0)
            success = context.get("success_rate", 0.5)
            
            return engagement * 0.4 + success * 0.4 - confusion * 0.2

class TeachingToolExecutor:
    """Execute teaching tools and generate appropriate responses with streaming support."""
    
    def __init__(self, client, conversation_manager: ConversationManager = None, rag_manager: RAGDocumentManager = None):
        self.client = client
        self.conversation_manager = conversation_manager
        self.rag_manager = rag_manager
    
    def execute_tool(self, tool: TeachingTool, concept: str, user_input: str, context: Dict[str, Any], stream: bool = False) -> str:
        """Execute a teaching tool and generate a response."""
        tool_methods = {
            TeachingTool.PROBLEM_DECOMPOSITION: self._problem_decomposition,
            TeachingTool.CAUSAL_LOOP_DIAGRAM: self._causal_loop_diagram,
            TeachingTool.STOCK_FLOW_MODEL: self._stock_flow_model,
            TeachingTool.FEEDBACK_LOOP_ANALYSIS: self._feedback_loop_analysis,
            TeachingTool.BOUNDARY_SETTING: self._boundary_setting,
            TeachingTool.CONCEPT_MAPPING: self._concept_mapping,
            TeachingTool.METACOGNITIVE_PROMPT: self._metacognitive_prompt,
            TeachingTool.TRANSFER_BRIDGE: self._transfer_bridge,
            TeachingTool.ERROR_PATTERN_ANALYSIS: self._error_pattern_analysis,
            TeachingTool.SOCRATIC_QUESTIONING: self._socratic_questioning,
            TeachingTool.CASE_STUDY_ANALYSIS: self._case_study_analysis,
            TeachingTool.SIMULATION_MODELING: self._simulation_modeling,
            TeachingTool.STEP_BY_STEP_GUIDANCE: self._step_by_step_guidance,
            TeachingTool.VISUAL_REPRESENTATION: self._visual_representation,
            TeachingTool.PHYSICAL_ANALOGY: self._physical_analogy,
            TeachingTool.MATHEMATICAL_FOUNDATION: self._mathematical_foundation,
            TeachingTool.HISTORICAL_CONTEXT: self._historical_context,
            TeachingTool.DECOMPOSITION_TOOL: self._decomposition_tool,
            TeachingTool.PATTERN_RECOGNITION: self._pattern_recognition,
            TeachingTool.ASSUMPTION_TESTING: self._assumption_testing,
            TeachingTool.VERIFICATION_TOOL: self._verification_tool,
        }
        
        method = tool_methods.get(tool, self._default_response)
        if method == self._default_response:
            print(f"Warning: Tool {tool.value} not found in tool_methods, using default response")
        
        # Get relevant documents if RAG is available
        rag_context = ""
        if self.rag_manager and self.rag_manager.documents:
            relevant_docs = self.rag_manager.search_documents(user_input, top_k=2)
            if relevant_docs:
                rag_context = "\n\nRelevant information from uploaded documents:\n"
                for i, doc in enumerate(relevant_docs, 1):
                    rag_context += f"{i}. {doc['content'][:200]}... (Source: {doc['source']})\n"
        
        # Get conversation context
        conversation_context = ""
        if self.conversation_manager:
            conversation_summary = self.conversation_manager.get_conversation_summary()
            conversation_context = f"\n\nConversation context: {conversation_summary}"
        
        return method(concept, user_input, context, rag_context, conversation_context, stream)
    
    def execute_tool_stream(self, tool: TeachingTool, concept: str, user_input: str, context: Dict[str, Any]):
        """Execute a teaching tool with streaming response."""
        return self.execute_tool(tool, concept, user_input, context, stream=True)
    
    def _problem_decomposition(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use problem decomposition tool."""
        system_prompt = f"""You are using the Problem Decomposition teaching tool for {concept}.

Approach:
- Break down complex concepts into smaller, manageable parts
- Help the student see how big problems can be solved step by step
- Use clear, logical progression
- Encourage systematic thinking
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        
        if stream:
            return self._call_llm_stream(system_prompt, user_prompt)
        else:
            return self._call_llm(system_prompt, user_prompt)
    
    def _causal_loop_diagram(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use causal loop diagram tool."""
        system_prompt = f"""You are using the Causal Loop Diagram teaching tool for {concept}.

Approach:
- Help identify cause-and-effect relationships
- Show how different factors influence each other
- Use "if-then" thinking to build understanding
- Create mental models of system behavior
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _socratic_questioning(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use Socratic questioning tool."""
        system_prompt = f"""You are using the Socratic Questioning teaching tool for {concept}.

Approach:
- Ask thought-provoking questions that guide discovery
- Help the student think through problems themselves
- Use "What if..." and "How might..." questions
- Encourage deeper reflection and analysis
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _visual_representation(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use visual representation tool."""
        system_prompt = f"""You are using the Visual Representation teaching tool for {concept}.

Approach:
- Describe visual diagrams, charts, or mental images
- Use spatial and visual language
- Help create mental pictures of concepts
- Connect abstract ideas to concrete visual forms
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _physical_analogy(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use physical analogy tool."""
        system_prompt = f"""You are using the Physical Analogy teaching tool for {concept}.

Approach:
- Connect abstract concepts to familiar physical experiences
- Use everyday objects and situations as analogies
- Make complex ideas tangible and relatable
- Build bridges from concrete to abstract
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _concept_mapping(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use concept mapping tool."""
        system_prompt = f"""You are using the Concept Mapping teaching tool for {concept}.

Approach:
- Show relationships between different concepts
- Help organize knowledge in connected networks
- Identify key concepts and their connections
- Build a mental framework for understanding
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _metacognitive_prompt(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use metacognitive prompt tool."""
        system_prompt = f"""You are using the Metacognitive Prompt teaching tool for {concept}.

Approach:
- Ask students to reflect on their own thinking process
- Help them become aware of how they learn
- Encourage self-monitoring and self-regulation
- Build metacognitive awareness
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _step_by_step_guidance(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use step-by-step guidance tool."""
        system_prompt = f"""You are using the Step-by-Step Guidance teaching tool for {concept}.

Approach:
- Break down processes into clear, sequential steps
- Provide structured guidance through complex procedures
- Help students follow logical progression
- Build confidence through systematic approach
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _pattern_recognition(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use pattern recognition tool."""
        system_prompt = f"""You are using the Pattern Recognition teaching tool for {concept}.

Approach:
- Help identify recurring patterns and structures
- Show how similar problems can be solved similarly
- Build pattern recognition skills
- Connect new problems to familiar patterns
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _assumption_testing(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use assumption testing tool."""
        system_prompt = f"""You are using the Assumption Testing teaching tool for {concept}.

Approach:
- Help identify and question underlying assumptions
- Encourage critical thinking about premises
- Test the validity of assumptions
- Build critical analysis skills
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _stock_flow_model(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use stock and flow model tool."""
        system_prompt = f"""You are using the Stock and Flow Model teaching tool for {concept}.

Approach:
- Help understand dynamic systems with stocks (accumulations) and flows (rates of change)
- Show how quantities change over time
- Build understanding of system dynamics
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _feedback_loop_analysis(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use feedback loop analysis tool."""
        system_prompt = f"""You are using the Feedback Loop Analysis teaching tool for {concept}.

Approach:
- Help identify positive and negative feedback loops
- Show how systems self-regulate or amplify
- Build understanding of system behavior
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _boundary_setting(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use boundary setting tool."""
        system_prompt = f"""You are using the Boundary Setting teaching tool for {concept}.

Approach:
- Help define what's included and excluded from analysis
- Show how boundaries affect system understanding
- Build clarity about scope and focus
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _transfer_bridge(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use transfer bridge tool."""
        system_prompt = f"""You are using the Transfer Bridge teaching tool for {concept}.

Approach:
- Help connect new concepts to familiar knowledge
- Build bridges between different domains
- Show how learning transfers across contexts
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _error_pattern_analysis(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use error pattern analysis tool."""
        system_prompt = f"""You are using the Error Pattern Analysis teaching tool for {concept}.

Approach:
- Help identify common misconceptions and errors
- Show patterns in student thinking
- Build awareness of typical mistakes
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _case_study_analysis(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use case study analysis tool."""
        system_prompt = f"""You are using the Case Study Analysis teaching tool for {concept}.

Approach:
- Present real-world examples and applications
- Help analyze specific cases and scenarios
- Build practical understanding
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _simulation_modeling(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use simulation modeling tool."""
        system_prompt = f"""You are using the Simulation Modeling teaching tool for {concept}.

Approach:
- Help create mental simulations of processes
- Show how systems evolve over time
- Build dynamic understanding
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _mathematical_foundation(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use mathematical foundation tool."""
        system_prompt = f"""You are using the Mathematical Foundation teaching tool for {concept}.

Approach:
- Build mathematical understanding step by step
- Show the underlying mathematical principles
- Connect math to conceptual understanding
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _historical_context(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use historical context tool."""
        system_prompt = f"""You are using the Historical Context teaching tool for {concept}.

Approach:
- Provide historical background and development
- Show how concepts evolved over time
- Build appreciation for the journey of discovery
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _decomposition_tool(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use decomposition tool."""
        system_prompt = f"""You are using the Decomposition Tool for {concept}.

Approach:
- Break down complex problems into manageable parts
- Show systematic problem-solving approaches
- Build analytical thinking skills
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _verification_tool(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Use verification tool."""
        system_prompt = f"""You are using the Verification Tool for {concept}.

Approach:
- Help verify understanding and solutions
- Show how to check answers and reasoning
- Build confidence through validation
- Be conversational and engaging
- Reference uploaded documents when relevant

Keep response conversational and engaging (150-200 words)."""
        
        user_prompt = f"Student input: {user_input}{rag_context}{conversation_context}"
        return self._call_llm(system_prompt, user_prompt) if not stream else self._call_llm_stream(system_prompt, user_prompt)
    
    def _default_response(self, concept: str, user_input: str, context: Dict[str, Any], rag_context: str = "", conversation_context: str = "", stream: bool = False) -> str:
        """Default response when tool is not implemented."""
        return f"I'd love to help you with {concept}! Let me think about your question: {user_input}"
    
    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Call the LLM with the given prompts."""
        if not self.client:
            return "I'd love to help you with that! Let me think about your question."
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=300
            )
            add_token_usage(response)
            return response.choices[0].message.content
        except Exception as e:
            return f"I'd love to help you with that! Let me think about your question."
    
    def _call_llm_stream(self, system_prompt: str, user_prompt: str):
        """Call the LLM with streaming response."""
        if not self.client:
            yield "I'd love to help you with that! Let me think about your question."
            return
        
        try:
            stream = self.client.chat.completions.create(
                model="gpt-4-turbo",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=300,
                stream=True
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                    
        except Exception as e:
            yield f"I'd love to help you with that! Let me think about your question."

# =============================================================================
# Perplexity API Integration
# =============================================================================
class PerplexitySearch:
    """Perplexity API integration for real-time web search and research."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("PERPLEXITY_API_KEY")
        self.base_url = "https://api.perplexity.ai"
        
    def search(self, query: str, model: str = "sonar", focus: str = "academic", max_results: int = 5) -> Dict[str, Any]:
        """
        Search for information using Perplexity API.
        
        Args:
            query: Search query
            model: Model to use (sonar, sonar-reasoning, sonar-deep-research)
            focus: Search focus (academic, news, general)
            max_results: Maximum number of results to return
            
        Returns:
            Dictionary containing search results and structured information
        """
        if not self.api_key:
            return {"error": "Perplexity API key not configured"}
            
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # Construct search query with focus
        search_query = query
        if focus == "academic":
            search_query = f"{query} academic research scholarly articles"
        elif focus == "news":
            search_query = f"{query} latest news current developments"
        
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": f"You are a research assistant. Search for information about: {search_query}. Provide structured, educational content with clear sections. Focus on the most relevant and useful information for learning."
                },
                {
                    "role": "user", 
                    "content": f"Search for comprehensive information about: {query}. Structure the response with clear sections, highlight key concepts, and provide specific examples or applications. Include source citations."
                }
            ],
            "max_tokens": 1000,
            "temperature": 0.3
        }
        
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                content = result["choices"][0]["message"]["content"]
                
                # Parse and structure the content
                structured_content = self._structure_content(content, query)
                return {
                    "success": True,
                    "content": structured_content,
                    "raw_content": content,
                    "sources": self._extract_sources(content),
                    "query": query
                }
            else:
                return {"error": f"API request failed: {response.status_code}"}
                
        except Exception as e:
            return {"error": f"Search failed: {str(e)}"}
    
    def _structure_content(self, content: str, query: str) -> Dict[str, Any]:
        """Structure the search content into educational sections."""
        sections = {
            "overview": "",
            "key_concepts": [],
            "examples": [],
            "applications": [],
            "resources": [],
            "summary": ""
        }
        
        # Extract key concepts (look for bullet points, numbered lists)
        concept_pattern = r'[•\-\*]\s*([^•\-\*\n]+)'
        concepts = re.findall(concept_pattern, content)
        sections["key_concepts"] = [c.strip() for c in concepts[:5]]  # Top 5 concepts
        
        # Extract examples (look for phrases like "for example", "such as")
        example_pattern = r'(?:for example|such as|e\.g\.|including)\s*[:\-]?\s*([^\.]+)'
        examples = re.findall(example_pattern, content, re.IGNORECASE)
        sections["examples"] = [e.strip() for e in examples[:3]]
        
        # Extract applications (look for "application", "use case", "real-world")
        app_pattern = r'(?:application|use case|real-world|practical)\s*[:\-]?\s*([^\.]+)'
        applications = re.findall(app_pattern, content, re.IGNORECASE)
        sections["applications"] = [a.strip() for a in applications[:3]]
        
        # Extract resources (look for URLs, citations)
        url_pattern = r'https?://[^\s\)]+'
        urls = re.findall(url_pattern, content)
        sections["resources"] = urls[:5]
        
        # Create overview from first paragraph
        paragraphs = content.split('\n\n')
        if paragraphs:
            sections["overview"] = paragraphs[0][:200] + "..." if len(paragraphs[0]) > 200 else paragraphs[0]
        
        # Create summary from last paragraph
        if len(paragraphs) > 1:
            sections["summary"] = paragraphs[-1][:150] + "..." if len(paragraphs[-1]) > 150 else paragraphs[-1]
        
        return sections
    
    def _extract_sources(self, content: str) -> List[str]:
        """Extract source citations from content."""
        # Look for common citation patterns
        source_patterns = [
            r'\[([^\]]+)\]',  # [Author, Year]
            r'\(([^)]+)\)',   # (Author, Year)
            r'https?://[^\s\)]+',  # URLs
        ]
        
        sources = []
        for pattern in source_patterns:
            matches = re.findall(pattern, content)
            sources.extend(matches)
        
        return list(set(sources))[:5]  # Remove duplicates, limit to 5

def get_perplexity_client() -> Optional[PerplexitySearch]:
    """Get Perplexity client from session state or environment."""
    # Try to get API key from multiple sources
    api_key = None
    
    # 1. Try Streamlit secrets
    try:
        api_key = st.secrets["PERPLEXITY_API_KEY"]
    except (KeyError, FileNotFoundError):
        pass
    
    # 2. Try environment variable
    if not api_key:
        api_key = os.getenv("PERPLEXITY_API_KEY")
    
    # 3. Try session state
    if not api_key:
        api_key = st.session_state.get("PERPLEXITY_API_KEY", None)
    
    if api_key:
        return PerplexitySearch(api_key)
    return None

# =============================================================================
# BlackBoard (Systems-Thinking State)
# =============================================================================
def clamp01(x: float) -> float: 
    return max(0.0, min(1.0, x))

@dataclass
class Affect:
    val: float = 0.5  # positive/negative mood
    aro: float = 0.5  # activation
    eng: float = 0.5  # engagement
    fr:  float = 0.0  # frustration
    conf: float = 0.5 # confidence

@dataclass
class Blackboard:
    topic: str = ""
    problem: str = ""
    time_budget_min: int = 25
    session_started_at: float = field(default_factory=lambda: time.time())
    deadline_ts: float = 0.0

    # Systems thinking scaffolds
    goal: str = ""
    stakeholders: List[str] = field(default_factory=list)
    constraints: List[str] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)
    metrics: List[str] = field(default_factory=lambda: ["time_to_solution", "self_solve_rate"])
    hypotheses: List[str] = field(default_factory=list)
    experiments: List[str] = field(default_factory=list)
    causal_edges: List[Tuple[str, str, str]] = field(default_factory=list)  # (cause, effect, +/-)

    # Learning workflow
    subgoal: str = ""
    hint_level: int = 1
    misconceptions: List[str] = field(default_factory=list)
    effort_streak: int = 0
    affect: Affect = field(default_factory=Affect)

    # Telemetry
    user_turns: int = 0
    ai_turns: int = 0
    tokens_used: int = 0

    def time_left_min(self) -> int:
        if self.deadline_ts <= 0:
            return self.time_budget_min
        return max(0, int((self.deadline_ts - time.time())/60))

    def to_context_vector(self) -> np.ndarray:
        """11-dim example context vector for bandit decisions."""
        return np.array([
            clamp01(self.affect.val),
            clamp01(self.affect.aro),
            clamp01(self.affect.eng),
            clamp01(self.affect.fr),
            clamp01(self.affect.conf),
            clamp01(self.hint_level/3),
            clamp01(min(self.user_turns, 20)/20),
            clamp01(min(self.ai_turns, 20)/20),
            clamp01(min(self.time_left_min(), 60)/60),
            clamp01(1.0 if self.misconceptions else 0.0),
            clamp01(1.0 if self.subgoal else 0.0),
        ], dtype=float)


# =============================================================================
# LLM Utilities
# =============================================================================
def get_openai_client() -> Optional["OpenAI"]:
    # Try to get API key from multiple sources (in order of preference)
    api_key = None
    
    # 1. Try Streamlit secrets (recommended for deployment)
    try:
        api_key = st.secrets["OPENAI_API_KEY"]
    except (KeyError, FileNotFoundError):
        pass
    
    # 2. Try environment variable
    if not api_key:
        api_key = os.getenv("OPENAI_API_KEY")
    
    # 3. Try session state (fallback)
    if not api_key:
        api_key = st.session_state.get("OPENAI_API_KEY", None)
    
    if not api_key or OpenAI is None:
        return None
    
    try:
        os.environ["OPENAI_API_KEY"] = api_key
        return OpenAI(api_key=api_key)
    except Exception:
        return None

def call_llm(client, system: str, user: str, model: str = "gpt-4o-mini", max_tokens: int = 180, temperature: float = 0.2) -> Optional[str]:
    if not client: return None
    try:
        r = client.chat.completions.create(
            model=model, temperature=temperature, max_tokens=max_tokens,
            messages=[{"role":"system","content":system},{"role":"user","content":user}]
        )
        return (r.choices[0].message.content or "").strip()
    except Exception:
        return None

def search_web_for_topic(topic: str) -> str:
    """Search the web for current information about a topic."""
    try:
        # This would integrate with a web search API
        # For now, return a placeholder
        return f"Latest information about {topic} from web search would be integrated here."
    except Exception:
        return ""

def generate_knowledgeable_response(client, concept: str, user_input: str, conversation_history: list = None, context: str = "") -> str:
    """Generate a knowledgeable, human-like response using current information and conversation history."""
    
    # Build conversation context from history
    conversation_context = ""
    if conversation_history:
        # Include recent conversation history (last 6 messages to stay within token limits)
        recent_messages = conversation_history[-6:]
        conversation_context = "\n\nRecent conversation:\n"
        for msg in recent_messages:
            role = "Student" if msg["role"] == "user" else "Assistant"
            conversation_context += f"{role}: {msg['content']}\n"
    
    system_prompt = f"""You are a knowledgeable, experienced teaching assistant helping a student learn about {concept}.

Your teaching approach:
- Be warm, encouraging, and human-like in your responses
- Use current, accurate information and real-world examples
- Reference specific sources, studies, or applications when relevant
- Adapt your explanation to the student's level and interests
- Ask follow-up questions to deepen understanding
- Use analogies and concrete examples to make concepts clear
- Be conversational but maintain educational value
- Build on previous conversation context and maintain continuity
- Remember what the student has already learned and what they're struggling with

Current context: {context}{conversation_context}

IMPORTANT: Keep responses conversational and engaging. Use "I" statements and speak naturally as a helpful teacher would. Reference previous parts of the conversation when relevant."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Student asks: {user_input}"}
            ],
            temperature=0.7,
            max_tokens=400
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        return f"I'd love to help you with that! Let me think about {concept} and your question: {user_input}"

# =============================================================================
# Agents (kept simple & functional; you can split into files later)
# =============================================================================
class AffectTracker:
    """Short heuristic; can replace with classifier later."""
    @staticmethod
    def update(bb: Blackboard, user_msg: str) -> Blackboard:
        t = user_msg.lower()
        fr, dc = 0.0, 0.0
        if any(w in t for w in ["stuck", "confused", "lost", "idk", "don't get", "help"]):
            fr += 0.25; dc -= 0.12
        if any(w in t for w in ["got it", "done", "nice", "yay", "works", "solved"]):
            dc += 0.25; bb.effort_streak += 1
        else:
            bb.effort_streak = max(0, bb.effort_streak-1)

        a = bb.affect
        a.fr   = clamp01(a.fr + fr)
        a.conf = clamp01(a.conf + dc)
        a.eng  = clamp01(a.eng + 0.05)
        bb.affect = a
        return bb


class TopicAdherence:
    """Lightweight relevance / steering toward chosen topic/problem."""
    @staticmethod
    def relevance(bb: Blackboard, user_msg: str) -> float:
        # naive: overlap on topic/problem keywords
        hay = f"{user_msg} {bb.problem} {bb.goal}".lower()
        keys = [k for k in re.split(r"[^a-z0-9]+", (bb.topic.lower())) if k]
        if not keys: return 0.7
        hit = sum(1 for k in keys if k in hay)
        return clamp01(0.4 + 0.6 * (hit / max(1, len(keys))))

    @staticmethod
    def steer_text(bb: Blackboard) -> str:
        return f"Let's stay with **{bb.topic}** for the current problem: {bb.problem[:80]}… What's the next small step you'd try?"


class TaskDecomposer:
    """Next tiny step (systems framing: subgoal respects constraints & time)."""
    @staticmethod
    def next_subgoal(bb: Blackboard, user_msg: str, client) -> str:
        sys = "Extract the next tiny subgoal (<= 8 words) to progress the student's problem. Consider time left and constraints."
        usr = f"Topic: {bb.topic}\nProblem: {bb.problem}\nTime left (min): {bb.time_left_min()}\nConstraints: {', '.join(bb.constraints) or 'none'}\nStudent said: {user_msg}\nCurrent subgoal: {bb.subgoal or 'none'}"
        s = call_llm(client, sys, usr, max_tokens=32) or "Take the next small step"
        return s[:64]


class MisconceptionDetector:
    @staticmethod
    def detect(bb: Blackboard, user_msg: str, client) -> Optional[str]:
        sys = 'Return one likely misconception for the student in <= 12 words, or "none".'
        m = call_llm(client, sys, "Student: " + user_msg, max_tokens=24) or "none"
        m = m.strip().lower()
        return None if m == "none" else m.capitalize()


class CausalMapper:
    """Very tiny causal mapping: extracts one new link if present."""
    @staticmethod
    def extract_edge(bb: Blackboard, text: str, client) -> Optional[Tuple[str,str,str]]:
        sys = "If the text suggests a cause→effect relation, return 'cause|effect|sign' where sign is + or -. Else return 'none'. Keep cause/effect short."
        s = call_llm(client, sys, text, max_tokens=32)
        if not s or "none" in s.lower(): return None
        parts = [p.strip() for p in s.split("|")]
        if len(parts) == 3 and parts[2] in ["+","-"]:
            return (parts[0][:40], parts[1][:40], parts[2])


class Toolsmith:
    """Simple computation tools."""
    @staticmethod
    def safe_eval_expr(text: str) -> Optional[float]:
        """Safely evaluate mathematical expressions."""
        try:
            # Very limited safe eval - only basic math
            allowed_chars = set('0123456789+-*/(). ')
            if all(c in allowed_chars for c in text):
                return eval(text)
        except:
            pass
            return None

    @staticmethod
    def compute(bb: Blackboard, user_msg: str) -> Dict[str, Any]:
        """Extract and compute any numerical expressions."""
        # Look for patterns like "calculate 2+3" or "what is 15*4"
        import re
        calc_pattern = r'(?:calculate|compute|what is|solve)\s+([0-9+\-*/().\s]+)'
        match = re.search(calc_pattern, user_msg.lower())
        if match:
            expr = match.group(1).strip()
            result = Toolsmith.safe_eval_expr(expr)
            if result is not None:
                return {"computation": expr, "result": result}
        return {}


class HintPlanner:
    """Plan hint level and content based on context."""
    @staticmethod
    def plan(bb: Blackboard, relevance: float, artifacts: Dict[str, Any]) -> Dict[str, Any]:
        # Simple hint planning
        level = min(3, max(1, bb.hint_level))
        if relevance < 0.5:
            level = 1  # Basic hint if off-topic
        elif bb.affect.fr > 0.7:
            level = 1  # Basic hint if frustrated
        
        return {
            "level": level,
            "subgoal": bb.subgoal or "Continue learning",
            "time_left_min": bb.time_left_min(),
            "relevance": relevance,
            "artifacts": artifacts
        }


class Coach:
    """Compose the final response."""
    @staticmethod
    def compose(bb: Blackboard, plan: Dict[str, Any], arm_name: str, client) -> str:
        # Use the knowledgeable response generator
        context = f"Current focus: {plan['subgoal']}, Time left: {plan['time_left_min']} min, Teaching method: {arm_name}"
        return generate_knowledgeable_response(client, bb.topic, f"Student is learning about {bb.topic}. Current context: {context}", context)


def build_learning_engine() -> EnhancedDecisionEngine:
    """Build the enhanced learning engine with multiple contextual bandits."""
    # Use the embedding model from session state if available, otherwise None
    embedding_model = st.session_state.get("embed_model", None)
    eng = EnhancedDecisionEngine(embedding_model=embedding_model)
    return eng

def tool_name_from_enum(tool: TeachingTool) -> str:
    """Convert teaching tool enum to display name."""
    tool_names = {
        TeachingTool.PROBLEM_DECOMPOSITION: "Problem Decomposition",
        TeachingTool.CAUSAL_LOOP_DIAGRAM: "Causal Loop Analysis",
        TeachingTool.SOCRATIC_QUESTIONING: "Socratic Questioning",
        TeachingTool.VISUAL_REPRESENTATION: "Visual Representation",
        TeachingTool.PHYSICAL_ANALOGY: "Physical Analogy",
        TeachingTool.CONCEPT_MAPPING: "Concept Mapping",
        TeachingTool.METACOGNITIVE_PROMPT: "Metacognitive Reflection",
        TeachingTool.STEP_BY_STEP_GUIDANCE: "Step-by-Step Guidance",
        TeachingTool.PATTERN_RECOGNITION: "Pattern Recognition",
        TeachingTool.ASSUMPTION_TESTING: "Assumption Testing",
        TeachingTool.STOCK_FLOW_MODEL: "Stock & Flow Model",
        TeachingTool.FEEDBACK_LOOP_ANALYSIS: "Feedback Loop Analysis",
        TeachingTool.BOUNDARY_SETTING: "Boundary Setting",
        TeachingTool.TRANSFER_BRIDGE: "Transfer Bridge",
        TeachingTool.ERROR_PATTERN_ANALYSIS: "Error Pattern Analysis",
        TeachingTool.CASE_STUDY_ANALYSIS: "Case Study Analysis",
        TeachingTool.SIMULATION_MODELING: "Simulation Modeling",
        TeachingTool.DECOMPOSITION_TOOL: "Decomposition Tool",
        TeachingTool.VERIFICATION_TOOL: "Verification Tool",
        TeachingTool.MATHEMATICAL_FOUNDATION: "Mathematical Foundation",
        TeachingTool.HISTORICAL_CONTEXT: "Historical Context"
    }
    return tool_names.get(tool, tool.value.replace("_", " ").title())

def compute_reward_outcome(bb: Blackboard, user_feedback: Optional[str]) -> float:
    """
    Reward proxy (can be learned later):
    - thumbs_up: +1.0
    - thumbs_down: -0.5
    - else: derived from affect/confidence delta and progress signals
    """
    if user_feedback == "up": return 1.0
    if user_feedback == "down": return -0.5
    # Implicit: lower frustration & having a subgoal increases reward
    base = (0.2 if bb.subgoal else 0.0) + (0.2 if bb.affect.conf > 0.5 else 0.0) - (0.2 if bb.affect.fr > 0.6 else 0.0)
    return float(base)


# =============================================================================
# UI (Page)
# =============================================================================
def execute_learning_phase() -> Optional[str]:
    """
    Systems-thinking Learning Phase 2.0
    Returns: next phase key (e.g., 'GAP_ASSESSMENT') or None to stay here.
    """
    logger = get_phase_logger('learning_2_0')
    logger.info("Entering learning phase 2.0")
    
    # Initialize state first (before any sidebar access)
    if "enhanced_engine" not in st.session_state:
        st.session_state.enhanced_engine = build_learning_engine()
    if "conversation_manager" not in st.session_state:
        st.session_state.conversation_manager = ConversationManager()
    if "rag_manager" not in st.session_state:
        st.session_state.rag_manager = RAGDocumentManager()
    # Note: learning_mind_map will be initialized after we get the concept variable
    if "bb" not in st.session_state:
        st.session_state.bb = Blackboard()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if st.session_state.bb.deadline_ts <= 0:
        st.session_state.bb.deadline_ts = time.time() + st.session_state.bb.time_budget_min*60

    # Pre-populate topic and configuration from concept selection
    if not st.session_state.bb.topic and st.session_state.get("current_concept"):
        st.session_state.bb.topic = st.session_state.current_concept
    
    # Apply learning configuration from concept selection phase
    if st.session_state.get("learning_config") and not st.session_state.get("config_applied", False):
        config = st.session_state.learning_config
        st.session_state.bb.time_budget_min = config.get('time_budget', 25)
        st.session_state.bb.deadline_ts = time.time() + st.session_state.bb.time_budget_min * 60
        
        # Set focus area as problem statement if provided
        if config.get('focus_area') and not st.session_state.bb.problem:
            st.session_state.bb.problem = config['focus_area']
        
        st.session_state.config_applied = True

    st.header("2. 🎓 Learning Phase 2.0 (Systems Thinking)")
    
    # Sidebar for API keys and settings
    with st.sidebar:
        st.subheader("🔑 API Configuration")
        st.text_input("OpenAI API Key", type="password", key="OPENAI_API_KEY")
        
        st.markdown("---")
        st.subheader("📚 Document Upload (RAG)")
        uploaded_files = st.file_uploader(
            "Upload documents for enhanced learning",
            type=['txt', 'pdf', 'md', 'docx'],
            accept_multiple_files=True,
            help="Upload study materials, textbooks, or reference documents"
        )
        
        if uploaded_files:
            for uploaded_file in uploaded_files:
                if uploaded_file.name not in [doc.get('source', '') for doc in st.session_state.rag_manager.documents]:
                    try:
                        # Read file content
                        if uploaded_file.type == "text/plain":
                            content = uploaded_file.read().decode("utf-8")
                        elif uploaded_file.type == "application/pdf":
                            # Simple text extraction for PDF (in production, use proper PDF parser)
                            content = f"PDF content from {uploaded_file.name}"
                        else:
                            content = uploaded_file.read().decode("utf-8")
                        
                        # Add to RAG manager
                        st.session_state.rag_manager.add_document(
                            content=content,
                            source=uploaded_file.name,
                            metadata={"file_type": uploaded_file.type, "size": uploaded_file.size}
                        )
                        st.success(f"✅ Added {uploaded_file.name}")
                    except Exception as e:
                        st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")
        
        # Show uploaded documents
        if st.session_state.rag_manager.documents:
            st.markdown("**📖 Uploaded Documents:**")
            for doc in st.session_state.rag_manager.documents:
                st.caption(f"• {doc['source']} ({len(doc['content'])} chars)")
        
        st.markdown("---")
        st.subheader("⚙️ Session Settings")
        if st.button("Reset Session"):
            for k in ["bb","messages","enhanced_engine","tool_executor","conversation_manager","rag_manager","learning_mind_map","last_decision","feedback_flag","learning_intro_shown","config_applied","show_settings","decision_history","teacher_mode"]:
                st.session_state.pop(k, None)
            st.rerun()
    
    # Get OpenAI client
    client = st.session_state.get("openai_client", None)
    if not client:
        st.error("Please enter your OpenAI API key in the sidebar to continue.")
        st.stop()
    
    # Initialize tool executor after we have the client
    if "tool_executor" not in st.session_state:
        st.session_state.tool_executor = TeachingToolExecutor(
            client, 
            st.session_state.conversation_manager,
            st.session_state.rag_manager
        )
    
    concept = st.session_state.current_concept
    subject = st.session_state.get('current_subject', 'General')
    logger.info(f"Learning phase for concept: {concept}")
    
    # Initialize mind map after we have the concept
    if "learning_mind_map" not in st.session_state:
        st.session_state.learning_mind_map = LearningMindMap(concept, st.session_state.conversation_manager)

    # Show learning phase introduction if not shown yet
    if not st.session_state.get("learning_intro_shown", False):
        st.markdown("## 🎯 Welcome to Your Learning Session!")
        
        st.info(f"""
        **Topic:** {st.session_state.bb.topic or st.session_state.get("current_concept", "Not selected")}
        
        **How this works:**
        - 🤖 **AI Tutor**: I'll guide you through the topic with adaptive hints
        - 🎯 **Systems Thinking**: We'll break down complex concepts step by step
        - 💬 **Interactive Chat**: Ask questions, share your thoughts, get personalized help
        - ⏱️ **Time Management**: Set your pace with flexible time budgets
        - 📊 **Smart Adaptation**: The system learns from your feedback to improve
        """)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**🎯 Quick Start Options:**")
            st.markdown("• 📋 Study Plan - Structured learning path")
            st.markdown("• 🔍 Deep Dive - Explore specific aspects")
            st.markdown("• ❓ Ask Questions - Free-form learning")
        
        with col2:
            st.markdown("**💡 Tips for Success:**")
            st.markdown("• Be specific in your questions")
            st.markdown("• Share your thought process")
            st.markdown("• Use 👍/👎 to help me adapt")
        
        with col3:
            st.markdown("**🔄 Feedback System:**")
            st.markdown("• Rate responses to improve future help")
            st.markdown("• The AI learns your preferences")
            st.markdown("• Your feedback shapes the experience")
        
        if st.button("🚀 Start Learning Session", type="primary"):
            st.session_state.learning_intro_shown = True
            st.rerun()
        
        return None

    # Check if conversation has started
    if not st.session_state.get("conversation_started", False):
        # Display learning strategy options before starting conversation
        _display_learning_strategy_options(client, concept, logger)
        return None

    # Two-column layout with chat on left and panels on right
    col1, col2 = st.columns([2, 1])
    
    with col1:
        _render_learning_interface(client, concept, logger)
    
    with col2:
        # Right panel with tabs for teaching analysis, conversation context, and mind map
        tab1, tab2, tab3 = st.tabs(["🎓 Teaching Analysis", "💬 Conversation Context", "🧠 Learning Mind Map"])
        
        with tab1:
            _render_teaching_panel(client, concept, logger)
        
        with tab2:
            _render_conversation_context_panel(client, concept, logger)
        
        with tab3:
            # Enhanced mind map panel
            learning_mind_map = st.session_state.learning_mind_map
            learning_mind_map.render_mind_map_panel()
    
    # Assessment option only shows if conversation has started
    if st.session_state.get("conversation_started", False):
        # Add some space before the assessment option
        st.markdown("---")
        
        # Assessment option at bottom (less prominent but accessible)
        message_count = len([msg for msg in st.session_state.messages if msg["role"] == "user"])
        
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
                    if st.session_state.messages:
                        username = st.session_state.username if st.session_state.authenticated else ""
                        saved_file = save_conversation_to_file(
                            f"{concept}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                            concept,
                            st.session_state.messages,
                            username
                        )
                        if saved_file:
                            st.success(f"💾 Conversation saved")
                            logger.info(f"Conversation saved to {saved_file}")
                    
                    logger.info("Learning phase completed - transitioning to assessment")
                    return 'GAP_ASSESSMENT'
    
    return None


def _display_learning_strategy_options(client, concept, logger):
    """Display learning strategy options for the student to choose from."""
    st.markdown(f"### 🎯 How would you like to learn about {concept}?")
    st.markdown("Choose your preferred learning approach:")
    
    # Create three columns for the options
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📋 Create Study Plan", type="primary", help="I'll help you create a structured study plan and guide you through it step by step"):
            _start_conversation_with_strategy(client, concept, "study_plan", logger)
            st.rerun()
    
    with col2:
        if st.button("🔍 Dive Deep", type="primary", help="I'll start with explanations and dive deep into the topic step by step"):
            _start_conversation_with_strategy(client, concept, "deep_dive", logger)
            st.rerun()

    with col3:
        if st.button("❓ Ask Questions", type="secondary", help="Start by asking me any question about the topic"):
            _start_conversation_with_strategy(client, concept, "question_mode", logger)
            st.rerun()

    st.markdown("---")
    st.info("💡 **Tip:** Choose 'Create Study Plan' for structured learning, 'Dive Deep' for comprehensive explanations, or 'Ask Questions' to start with your own curiosity!")


def _start_conversation_with_strategy(client, concept, strategy, logger):
    """Start the conversation with the selected learning strategy."""
    if strategy == "study_plan":
        teacher_intro = _generate_study_plan_intro(client, concept)
    elif strategy == "deep_dive":
        teacher_intro = _generate_deep_dive_intro(client, concept)
    elif strategy == "question_mode":
        teacher_intro = _generate_question_mode_intro(concept)
    
    # Add the introduction to messages and start conversation
    st.session_state.messages.append({"role": "assistant", "content": teacher_intro})
    st.session_state.conversation_started = True
    logger.info(f"Learning conversation started with strategy: {strategy}")
    st.rerun()


def _generate_study_plan_intro(client, concept):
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

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Create a structured study plan for learning {concept}."}
            ],
            temperature=0.7,
            max_tokens=200
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        return f"Let's create a structured study plan for {concept}! I'll help you break this down into manageable steps and guide you through each part systematically. What's your current understanding of this topic?"


def _generate_deep_dive_intro(client, concept):
    """Generate introduction for deep dive strategy."""
    system_prompt = f"""You are a knowledgeable teacher introducing a deep dive into {concept}.

Teaching approach:
- Start with a compelling overview
- Highlight key areas we'll explore
- Use engaging, accessible language
- Show enthusiasm for the topic
- Encourage curiosity and questions
- Be conversational but educational

IMPORTANT: Keep your response to exactly 120-150 words. End with a complete sentence."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Create an engaging introduction for a deep dive into {concept}."}
            ],
            temperature=0.7,
            max_tokens=200
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        return f"Let's dive deep into {concept}! I'm excited to explore this topic with you and help you understand it thoroughly. What aspect of {concept} interests you most?"


def _generate_question_mode_intro(concept):
    """Generate introduction for question mode strategy."""
    return f"Perfect! I'm here to answer any questions you have about {concept}. Feel free to ask anything - whether it's about basic concepts, advanced applications, real-world examples, or anything else that comes to mind. What would you like to know?"


def _render_learning_interface(client, concept, logger):
    """Render the left column learning interface."""
    st.markdown(f"### 💬 Learning Session: {concept}")
    
    # Display chat history
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Add TTS button for assistant messages
            if message["role"] == "assistant":
                unique_key = f"learning_history_{i}_{hash(message['content'][:50])}"
                add_simple_tts_button(message["content"], client, unique_key)
    
    # Handle new user input
    if prompt := st.chat_input("Ask questions, share thoughts, or tell me what you'd like to learn..."):
        # Process the user input
        _process_user_input(client, concept, prompt, logger)
        st.rerun()

    # Show feedback buttons for the last response if available
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
        bb = st.session_state.bb
        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            if st.button("👍", help="This response was helpful", key=f"up_{bb.user_turns}"):
                _reward("up")
                st.rerun()
        with col2:
            if st.button("👎", help="This response wasn't helpful", key=f"down_{bb.user_turns}"):
                _reward("down")
                st.rerun()
        with col3:
            st.caption(f"Session: {bb.user_turns} questions • {bb.ai_turns} responses")


def _process_user_input(client, concept, prompt, logger):
    """Process user input and generate AI response using enhanced contextual bandits."""
    # Add user message to conversation manager
    conversation_manager = st.session_state.conversation_manager
    conversation_manager.add_message("user", prompt)
    
    # Also add to legacy messages for compatibility
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    logger.info(f"Student input: {prompt[:100]}...")

    # Track time spent since last turn
    try:
        if st.session_state.get('authenticated') and st.session_state.get('username'):
            if 'last_turn_time' in st.session_state:
                delta_min = max(0.0, (datetime.now() - st.session_state.last_turn_time).total_seconds() / 60.0)
            else:
                delta_min = 0.5
            st.session_state.last_turn_time = datetime.now()
    except Exception:
        pass
    
    # Update blackboard
    bb = st.session_state.bb
    bb.user_turns += 1
    bb = AffectTracker.update(bb, prompt)
    
    # Create context for decision making
    context = _create_decision_context(concept, prompt, bb)
    
    # Select teaching tool using enhanced decision engine
    enhanced_engine = st.session_state.enhanced_engine
    tool_executor = st.session_state.tool_executor
    
    selected_tool = enhanced_engine.select_teaching_tool(context)
    logger.info(f"Selected teaching tool: {selected_tool.value}")
    
    # Execute the selected tool
    logger.info(f"Executing tool: {selected_tool.value}")
    response_content = tool_executor.execute_tool(selected_tool, concept, prompt, context)
    logger.info(f"Tool execution completed. Response length: {len(response_content)}")
    
    # Store decision for feedback
    st.session_state.last_decision = {
        "tool": selected_tool,
        "tool_name": tool_name_from_enum(selected_tool),
        "context": context,
        "timestamp": datetime.now()
    }
    
    # Add response to conversation manager
    conversation_manager.add_message(
        "assistant", 
        response_content,
        tool_used=selected_tool.value,
        confidence_score=context.get("engagement_level", 0.5)
    )
    
    # Update mind map with the interaction
    learning_mind_map = st.session_state.learning_mind_map
    learning_mind_map.update_from_conversation(
        user_input=prompt,
        tool_used=selected_tool.value,
        confidence_score=context.get("engagement_level", 0.5)
    )
    
    # Also add to legacy messages for compatibility
    st.session_state.messages.append({"role": "assistant", "content": response_content})
    bb.ai_turns += 1
    st.session_state.bb = bb

def _create_decision_context(concept: str, user_input: str, bb: Blackboard) -> Dict[str, Any]:
    """Create context dictionary for decision making."""
    # Analyze user input for various signals
    user_input_lower = user_input.lower()
    
    # Detect confusion signals
    confusion_words = ["confused", "don't understand", "lost", "stuck", "help", "what", "how", "why"]
    student_confusion = sum(1 for word in confusion_words if word in user_input_lower) / len(confusion_words)
    
    # Detect engagement signals
    engagement_words = ["interesting", "cool", "wow", "amazing", "fascinating", "love", "enjoy"]
    engagement_level = sum(1 for word in engagement_words if word in user_input_lower) / len(engagement_words)
    
    # Detect complexity level
    complexity_indicators = ["complex", "complicated", "difficult", "hard", "advanced", "simple", "basic", "easy"]
    complexity_level = sum(1 for word in complexity_indicators if word in user_input_lower) / len(complexity_indicators)
    
    # Detect if applying concepts
    application_words = ["apply", "use", "practice", "solve", "implement", "example", "real-world"]
    applying_concepts = any(word in user_input_lower for word in application_words)
    
    return {
        "conversation_length": len(st.session_state.messages),
        "topic_familiarity": bb.affect.conf,  # Use confidence as proxy
        "student_confusion": student_confusion,
        "engagement_level": max(engagement_level, bb.affect.eng),
        "time_since_last_interaction": 0,  # Could be calculated from timestamps
        "complexity_level": complexity_level,
        "success_rate": bb.affect.conf,
        "error_frequency": bb.affect.fr,
        "applying_concepts": applying_concepts,
        "session_duration": bb.time_budget_min - bb.time_left_min(),
        "engagement_score": bb.affect.eng,
        "fatigue_level": bb.affect.fr
    }


def _render_teaching_panel(client, concept, logger):
    """Render the right column teaching analysis panel."""
    # Create a scrollable container for the teaching analysis
    with st.container(height=600):
        st.markdown("### 🎓 Teaching Analysis")
        
        # Display learning continuity information
        _display_learning_continuity_info(client, concept, logger)
        
        # Get enhanced decision engine from session state
        enhanced_engine = st.session_state.get('enhanced_engine')
        
        # Show latest decision if available
        if enhanced_engine:
            last_decision = st.session_state.get('last_decision')
            if last_decision:
                with st.container():
                    st.markdown("#### 🧠 Latest Teaching Decision")
                    
                    st.markdown("**Teaching Tool Selected:**")
                    tool_name = last_decision.get("tool_name", "Unknown")
                    st.markdown(f"🎯 {tool_name}")
                    
                    # Show learning phase
                    st.markdown("**Learning Phase:**")
                    phase = enhanced_engine.current_phase.title()
                    st.markdown(f"🔄 {phase} Phase (ε={enhanced_engine.epsilon:.2f})")
                    
                    # Show decision context
                    if 'context' in last_decision:
                        st.markdown("**Decision Context:**")
                        context = last_decision['context']
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Confusion", f"{round(context.get('student_confusion', 0) * 100)}%")
                            st.metric("Engagement", f"{round(context.get('engagement_level', 0) * 100)}%")
                        with col2:
                            st.metric("Complexity", f"{round(context.get('complexity_level', 0) * 100)}%")
                            st.metric("Conversation Length", context.get('conversation_length', 0))
                    
                    # Show bandit category used
                    bandit_category = enhanced_engine._determine_bandit_category(last_decision['context'])
                    st.markdown("**Bandit Category:**")
                    st.caption(f"📊 {bandit_category.replace('_', ' ').title()}")
                    
                    # Show tool performance
                    tool = last_decision.get('tool')
                    if tool and tool in enhanced_engine.tool_performance:
                        perf = enhanced_engine.tool_performance[tool]
                        if perf['total'] > 0:
                            success_rate = perf['success'] / perf['total']
                            st.metric("Tool Success Rate", f"{round(success_rate * 100)}%")
            else:
                st.info("🎯 Ready to make personalized teaching decisions! Send a message to see the AI adapt to your learning style.")
                st.caption("The system will choose between:")
                st.caption("• Systems Thinking Tools: Problem decomposition, causal loops, feedback analysis")
                st.caption("• Mental Model Tools: Concept mapping, metacognitive prompts, transfer bridges")
                st.caption("• Learning Scaffolding: Socratic questioning, step-by-step guidance, case studies")
                st.caption("• Entry Point Tools: Visual representations, physical analogies, mathematical foundations")
        
        # Decision history
        if "decision_history" in st.session_state and st.session_state.decision_history:
            st.markdown("#### 📊 Teaching Tool History")
            for i, hist in enumerate(st.session_state.decision_history[-5:]):  # Show last 5
                feedback_icon = ""
                if "feedback" in hist:
                    feedback_icon = "👍" if hist["feedback"] == "up" else "👎"
                
                phase_emoji = "🔍" if hist.get("phase") == "exploration" else "🧠" if hist.get("phase") == "learning" else "🎯"
                st.caption(f"{i+1}. {phase_emoji} {hist['tool_name']} {feedback_icon} - {hist['timestamp']}")
        
        # Personalization Dashboard
        st.markdown("#### 🎯 Personalization Dashboard")
        enhanced_engine = st.session_state.enhanced_engine
        
        # Show student profile insights
        profile = enhanced_engine.student_profile
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Learning Style", profile.learning_style.title())
            st.metric("Attention Span", f"{profile.attention_span} min")
        with col2:
            st.metric("Motivation Level", f"{profile.motivation_level}/10")
            st.metric("Cognitive Load", f"{round(profile.cognitive_load_capacity * 100)}%")
        
        # Show learning phase progress
        st.markdown("**Learning Phase Progress:**")
        phase_progress = enhanced_engine.phase_performance
        for phase, performance in phase_progress.items():
            if enhanced_engine.current_phase == phase:
                st.caption(f"🔄 {phase.title()}: {round(performance * 100)}% (Active)")
            else:
                st.caption(f"⏸️ {phase.title()}: {round(performance * 100)}%")
        
        # Show top performing tools
        st.markdown("**Top Performing Tools:**")
        tool_performance = enhanced_engine.tool_performance
        top_tools = sorted(
            [(tool, perf) for tool, perf in tool_performance.items() if perf['total'] > 0],
            key=lambda x: x[1]['success'] / x[1]['total'] if x[1]['total'] > 0 else 0,
            reverse=True
        )[:3]
        
        for tool, perf in top_tools:
            if perf['total'] > 0:
                success_rate = perf['success'] / perf['total']
                st.caption(f"🏆 {tool_name_from_enum(tool)}: {round(success_rate * 100)}% ({perf['total']} uses)")
        
        # Session summary
        st.markdown("#### 📋 Session Summary")
        bb = st.session_state.bb
        st.metric("Time Used", f"{bb.time_budget_min - bb.time_left_min()} min")
        st.metric("Questions", bb.user_turns)
        st.metric("Responses", bb.ai_turns)


def _display_learning_continuity_info(client, concept, logger):
    """Display learning continuity information."""
    st.markdown("#### 📚 Learning Progress")
    
    # Show current topic and focus
    bb = st.session_state.bb
    st.info(f"**Current Topic:** {bb.topic}")
    if bb.problem:
        st.caption(f"**Focus:** {bb.problem}")
    
    # Show time remaining
    st.metric("⏱️ Time Left", f"{bb.time_left_min()} min")
    
    # Show current subgoal if available
    if bb.subgoal:
        st.markdown("**Current Focus:**")
        st.caption(bb.subgoal)

def _render_conversation_context_panel(client, concept, logger):
    """Render the conversation context panel."""
    with st.container(height=600):
        st.markdown("### 💬 Conversation Context")
        
        # Show conversation summary
        conversation_manager = st.session_state.conversation_manager
        summary = conversation_manager.get_conversation_summary()
        st.info(f"**Conversation Summary:** {summary}")
        
        # Show conversation statistics
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Messages", len(conversation_manager.messages))
            st.metric("User Messages", len([m for m in conversation_manager.messages if m.role == "user"]))
        with col2:
            st.metric("Assistant Messages", len([m for m in conversation_manager.messages if m.role == "assistant"]))
            st.metric("Context Window", f"{len(conversation_manager.get_context_window())} messages")
        
        # Show recent conversation with tool usage
        st.markdown("#### 📝 Recent Conversation")
        recent_messages = conversation_manager.messages[-6:]  # Last 6 messages
        for msg in recent_messages:
            if msg.role == "user":
                st.markdown(f"**👤 You:** {msg.content[:100]}{'...' if len(msg.content) > 100 else ''}")
            else:
                tool_info = f" (Tool: {msg.tool_used})" if msg.tool_used else ""
                confidence_info = f" (Confidence: {msg.confidence_score:.2f})" if msg.confidence_score else ""
                st.markdown(f"**🤖 Assistant{tool_info}{confidence_info}:** {msg.content[:100]}{'...' if len(msg.content) > 100 else ''}")
        
        # Show RAG information
        rag_manager = st.session_state.rag_manager
        if rag_manager.documents:
            st.markdown("#### 📚 Document Context")
            st.caption(f"**{len(rag_manager.documents)} documents uploaded**")
            
            # Show recent document searches
            if hasattr(rag_manager, 'recent_searches'):
                st.markdown("**Recent Searches:**")
                for search in rag_manager.recent_searches[-3:]:
                    st.caption(f"• '{search['query']}' → {len(search['results'])} results")
        
        # Show conversation insights
        st.markdown("#### 🧠 Conversation Insights")
        
        # Analyze conversation patterns
        user_messages = [m.content for m in conversation_manager.messages if m.role == "user"]
        if user_messages:
            # Simple analysis
            avg_length = sum(len(msg) for msg in user_messages) / len(user_messages)
            st.caption(f"**Average message length:** {avg_length:.1f} characters")
            
            # Question analysis
            questions = [msg for msg in user_messages if '?' in msg]
            st.caption(f"**Questions asked:** {len(questions)}")
            
            # Tool usage analysis
            assistant_messages = [m for m in conversation_manager.messages if m.role == "assistant"]
            tool_usage = {}
            for msg in assistant_messages:
                if msg.tool_used:
                    tool_usage[msg.tool_used] = tool_usage.get(msg.tool_used, 0) + 1
            
            if tool_usage:
                st.markdown("**Most Used Tools:**")
                for tool, count in sorted(tool_usage.items(), key=lambda x: x[1], reverse=True)[:3]:
                    st.caption(f"• {tool}: {count} times")


def _reward(kind: str):
    """Thumbs up/down → reward the enhanced bandit system."""
    if "last_decision" not in st.session_state: return
    if "enhanced_engine" not in st.session_state: return
    
    last_decision = st.session_state.last_decision
    tool = last_decision.get("tool")
    context = last_decision.get("context", {})
    
    if not tool: return
    
    try:
        # Provide feedback to enhanced engine
        st.session_state.enhanced_engine.provide_feedback(tool, kind, context)
        
        # Update decision history
        if "decision_history" not in st.session_state:
            st.session_state.decision_history = []
        
        st.session_state.decision_history.append({
            "tool": tool.value,
            "tool_name": tool_name_from_enum(tool),
            "feedback": kind,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "phase": st.session_state.enhanced_engine.current_phase
        })
        
        st.success("Thanks! I'll adapt my teaching approach.")
        # Clear decision so same feedback isn't counted twice
        st.session_state.last_decision = {}
    except Exception as e:
        st.info("Couldn't record feedback; continuing.")


# =============================================================================
# Enhanced Mind Map Integration
# =============================================================================

class LearningMindMap:
    """Enhanced mind map for learning phase 2.0 with conversation integration."""
    
    def __init__(self, concept: str, conversation_manager: ConversationManager):
        self.concept = concept
        self.conversation_manager = conversation_manager
        self.learning_nodes = {}
        self.connections = []
        self.current_focus = None
        self.learning_progress = {}
        
        # Initialize with basic concept structure
        self._initialize_concept_structure()
    
    def _initialize_concept_structure(self):
        """Initialize the mind map with basic concept structure."""
        # Create main concept node
        self.learning_nodes[self.concept] = {
            "type": "main_concept",
            "knowledge_score": 0.0,
            "interactions": 0,
            "last_updated": datetime.now(),
            "confidence": 0.0,
            "engagement": 0.0
        }
        
        # Add common subtopics based on the concept
        subtopics = self._get_concept_subtopics()
        for subtopic in subtopics:
            self.learning_nodes[subtopic] = {
                "type": "subtopic",
                "knowledge_score": 0.0,
                "interactions": 0,
                "last_updated": datetime.now(),
                "confidence": 0.0,
                "engagement": 0.0,
                "parent": self.concept
            }
            self.connections.append((self.concept, subtopic, "contains"))
    
    def _get_concept_subtopics(self) -> List[str]:
        """Get relevant subtopics based on the main concept."""
        # This could be enhanced with AI-generated subtopics
        concept_subtopics = {
            "Classical Mechanics": [
                "Newton's Laws of Motion",
                "Energy and Work",
                "Momentum and Collisions",
                "Gravitation",
                "Circular Motion",
                "Oscillations and Waves"
            ],
            "Data Structures and Algorithms": [
                "Arrays and Lists",
                "Trees and Graphs",
                "Sorting Algorithms",
                "Search Algorithms",
                "Dynamic Programming",
                "Complexity Analysis"
            ],
            "Electromagnetism": [
                "Electric Fields",
                "Magnetic Fields",
                "Electromagnetic Induction",
                "Maxwell's Equations",
                "Electromagnetic Waves",
                "Circuit Analysis"
            ]
        }
        
        return concept_subtopics.get(self.concept, [
            "Basic Concepts",
            "Core Principles", 
            "Applications",
            "Advanced Topics"
        ])
    
    def update_from_conversation(self, user_input: str, tool_used: str, confidence_score: float):
        """Update mind map based on conversation interaction."""
        # Analyze user input to identify topics discussed
        discussed_topics = self._extract_topics_from_input(user_input)
        
        # Update knowledge scores based on tool effectiveness
        tool_effectiveness = self._get_tool_effectiveness(tool_used)
        
        for topic in discussed_topics:
            if topic in self.learning_nodes:
                node = self.learning_nodes[topic]
                node["interactions"] += 1
                node["last_updated"] = datetime.now()
                node["confidence"] = min(1.0, node["confidence"] + confidence_score * 0.1)
                node["engagement"] = min(1.0, node["engagement"] + 0.05)
                
                # Update knowledge score based on tool effectiveness
                knowledge_gain = tool_effectiveness * confidence_score * 0.1
                node["knowledge_score"] = min(1.0, node["knowledge_score"] + knowledge_gain)
        
        # Update current focus
        if discussed_topics:
            self.current_focus = discussed_topics[0]
    
    def _extract_topics_from_input(self, user_input: str) -> List[str]:
        """Extract relevant topics from user input."""
        user_input_lower = user_input.lower()
        discussed_topics = []
        
        # Check each subtopic for mentions
        for topic in self.learning_nodes.keys():
            if topic.lower() in user_input_lower:
                discussed_topics.append(topic)
        
        # If no specific topics found, infer from context
        if not discussed_topics:
            # Simple keyword matching
            keywords = {
                "motion": "Newton's Laws of Motion",
                "force": "Newton's Laws of Motion", 
                "energy": "Energy and Work",
                "momentum": "Momentum and Collisions",
                "gravity": "Gravitation",
                "circular": "Circular Motion",
                "wave": "Oscillations and Waves",
                "array": "Arrays and Lists",
                "tree": "Trees and Graphs",
                "sort": "Sorting Algorithms",
                "search": "Search Algorithms",
                "electric": "Electric Fields",
                "magnetic": "Magnetic Fields",
                "circuit": "Circuit Analysis"
            }
            
            for keyword, topic in keywords.items():
                if keyword in user_input_lower and topic in self.learning_nodes:
                    discussed_topics.append(topic)
        
        return discussed_topics if discussed_topics else [self.concept]
    
    def _get_tool_effectiveness(self, tool_used: str) -> float:
        """Get effectiveness score for different teaching tools."""
        tool_effectiveness = {
            "problem_decomposition": 0.8,
            "causal_loop_diagram": 0.7,
            "socratic_questioning": 0.9,
            "visual_representation": 0.8,
            "physical_analogy": 0.9,
            "concept_mapping": 0.8,
            "metacognitive_prompt": 0.7,
            "step_by_step_guidance": 0.8,
            "pattern_recognition": 0.7,
            "assumption_testing": 0.6
        }
        
        return tool_effectiveness.get(tool_used, 0.5)
    
    def get_learning_insights(self) -> Dict[str, Any]:
        """Get insights about learning progress."""
        total_nodes = len(self.learning_nodes)
        if total_nodes == 0:
            return {"message": "No learning data available"}
        
        # Calculate overall progress
        total_knowledge = sum(node["knowledge_score"] for node in self.learning_nodes.values())
        avg_knowledge = total_knowledge / total_nodes
        
        # Find strongest and weakest areas
        sorted_nodes = sorted(
            self.learning_nodes.items(),
            key=lambda x: x[1]["knowledge_score"],
            reverse=True
        )
        
        strongest_area = sorted_nodes[0] if sorted_nodes else None
        weakest_area = sorted_nodes[-1] if sorted_nodes else None
        
        # Find most engaged topics
        most_engaged = sorted(
            self.learning_nodes.items(),
            key=lambda x: x[1]["interactions"],
            reverse=True
        )[:3]
        
        return {
            "overall_progress": avg_knowledge,
            "strongest_area": strongest_area,
            "weakest_area": weakest_area,
            "most_engaged": most_engaged,
            "total_interactions": sum(node["interactions"] for node in self.learning_nodes.values()),
            "current_focus": self.current_focus
        }
    
    def get_next_recommendation(self) -> str:
        """Get recommendation for next topic to focus on."""
        insights = self.get_learning_insights()
        
        if insights["weakest_area"]:
            weakest_topic = insights["weakest_area"][0]
            weakest_score = insights["weakest_area"][1]["knowledge_score"]
            
            if weakest_score < 0.3:
                return f"Focus on {weakest_topic} (knowledge score: {weakest_score:.1%})"
        
        # Recommend based on engagement
        if insights["most_engaged"]:
            most_engaged = insights["most_engaged"][0][0]
            return f"Continue exploring {most_engaged} (most engaged topic)"
        
        return f"Explore any aspect of {self.concept} that interests you"
    
    def render_mind_map_panel(self):
        """Render the mind map panel for Streamlit."""
        st.markdown("### 🧠 Learning Mind Map")
        
        # Show overall progress
        insights = self.get_learning_insights()
        if "overall_progress" in insights:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Overall Progress", f"{insights['overall_progress']:.1%}")
            with col2:
                st.metric("Total Interactions", insights["total_interactions"])
            with col3:
                st.metric("Topics Covered", len(self.learning_nodes))
        
        # Show current focus
        if self.current_focus:
            st.info(f"🎯 **Current Focus:** {self.current_focus}")
        
        # Show topic progress
        st.markdown("#### 📊 Topic Progress")
        for topic, data in self.learning_nodes.items():
            if topic != self.concept:  # Skip main concept for cleaner view
                col1, col2, col3 = st.columns([3, 1, 1])
                with col1:
                    st.progress(data["knowledge_score"])
                    st.caption(f"**{topic}**")
                with col2:
                    st.caption(f"Score: {data['knowledge_score']:.1%}")
                with col3:
                    st.caption(f"Interactions: {data['interactions']}")
        
        # Show learning insights
        st.markdown("#### 💡 Learning Insights")
        if insights["strongest_area"]:
            st.success(f"🏆 **Strongest Area:** {insights['strongest_area'][0]} ({insights['strongest_area'][1]['knowledge_score']:.1%})")
        
        if insights["weakest_area"]:
            st.warning(f"⚠️ **Needs Focus:** {insights['weakest_area'][0]} ({insights['weakest_area'][1]['knowledge_score']:.1%})")
        
        # Show next recommendation
        st.markdown("#### 🎯 Next Steps")
        recommendation = self.get_next_recommendation()
        st.info(recommendation)
        
        # Show recent learning activity
        st.markdown("#### 📈 Recent Activity")
        recent_nodes = sorted(
            self.learning_nodes.items(),
            key=lambda x: x[1]["last_updated"],
            reverse=True
        )[:5]
        
        for topic, data in recent_nodes:
            if data["interactions"] > 0:
                time_ago = datetime.now() - data["last_updated"]
                minutes_ago = int(time_ago.total_seconds() / 60)
                st.caption(f"• {topic}: {data['interactions']} interactions ({minutes_ago} min ago)")

