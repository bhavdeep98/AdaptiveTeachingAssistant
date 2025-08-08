import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
import json
import numpy as np
from dataclasses import dataclass
from enum import Enum

# =============================
# Observer Pattern - Progress Tracking
# =============================

class LearningProgressObserver(ABC):
    """Abstract observer for learning progress updates."""
    
    @abstractmethod
    def update(self, subtopic: str, progress_data: Dict[str, Any]):
        """Called when learning progress changes."""
        pass

class MindMapVisualization(LearningProgressObserver):
    """Observer that updates mind map visualization."""
    
    def __init__(self):
        self.current_data = {}
        self.fig = None
    
    def update(self, subtopic: str, progress_data: Dict[str, Any]):
        """Update mind map when progress changes."""
        self.current_data[subtopic] = progress_data
        self._update_visualization()
    
    def _update_visualization(self):
        """Update the mind map visualization."""
        if not self.current_data:
            return
        
        # Create hierarchical tree structure
        fig = go.Figure()
        
        # Add nodes for each subtopic
        for subtopic, data in self.current_data.items():
            # Color based on knowledge score
            color = self._get_progress_color(data.get('knowledge_score', 0))
            
            fig.add_trace(go.Scatter(
                x=[data.get('x', 0)],
                y=[data.get('y', 0)],
                mode='markers+text',
                marker=dict(
                    size=20 + (data.get('interactions', 0) * 2),
                    color=color,
                    line=dict(width=2, color='white')
                ),
                text=[subtopic],
                textposition="middle center",
                name=subtopic,
                hovertemplate=f"<b>{subtopic}</b><br>" +
                             f"Knowledge: {data.get('knowledge_score', 0):.1f}%<br>" +
                             f"Time: {data.get('time_spent', 0):.1f}m<br>" +
                             f"Interactions: {data.get('interactions', 0)}<br>" +
                             "<extra></extra>"
            ))
        
        fig.update_layout(
            title="Learning Progress Mind Map",
            showlegend=False,
            plot_bgcolor='white',
            height=400
        )
        
        self.fig = fig
    
    def _get_progress_color(self, knowledge_score: float) -> str:
        """Get color based on knowledge score."""
        if knowledge_score >= 80:
            return '#2E8B57'  # Green
        elif knowledge_score >= 60:
            return '#FFD700'  # Gold
        elif knowledge_score >= 40:
            return '#FFA500'  # Orange
        else:
            return '#FF6347'  # Red
    
    def render(self):
        """Render the mind map."""
        if self.fig:
            st.plotly_chart(self.fig, use_container_width=True)
        else:
            st.info("No learning progress data available yet.")

class ProgressAnalytics(LearningProgressObserver):
    """Observer that analyzes learning progress patterns."""
    
    def __init__(self):
        self.progress_history = {}
    
    def update(self, subtopic: str, progress_data: Dict[str, Any]):
        """Track progress history for analytics."""
        if subtopic not in self.progress_history:
            self.progress_history[subtopic] = []
        
        self.progress_history[subtopic].append({
            'timestamp': datetime.now(),
            'data': progress_data
        })
    
    def get_learning_insights(self) -> Dict[str, Any]:
        """Generate learning insights."""
        insights = {
            'weakest_topics': [],
            'strongest_topics': [],
            'learning_pace': 'steady',
            'recommendations': []
        }
        
        if not self.progress_history:
            return insights
        
        # Find weakest and strongest topics
        topic_scores = {}
        for subtopic, history in self.progress_history.items():
            if history:
                latest = history[-1]['data']
                topic_scores[subtopic] = latest.get('knowledge_score', 0)
        
        if topic_scores:
            sorted_topics = sorted(topic_scores.items(), key=lambda x: x[1])
            insights['weakest_topics'] = [topic for topic, score in sorted_topics[:3]]
            insights['strongest_topics'] = [topic for topic, score in sorted_topics[-3:]]
        
        return insights

# =============================
# Strategy Pattern - Topic Selection
# =============================

class TopicSelectionStrategy(ABC):
    """Abstract strategy for selecting next topic to focus on."""
    
    @abstractmethod
    def select_next_topic(self, subtopics_progress: Dict[str, Dict[str, Any]]) -> Optional[str]:
        """Select the next topic to focus on."""
        pass

class KnowledgeGapStrategy(TopicSelectionStrategy):
    """Select topic with lowest knowledge score."""
    
    def select_next_topic(self, subtopics_progress: Dict[str, Dict[str, Any]]) -> Optional[str]:
        if not subtopics_progress:
            return None
        
        # Find topic with lowest knowledge score
        weakest_topic = min(
            subtopics_progress.items(),
            key=lambda x: x[1].get('knowledge_score', 0)
        )
        
        return weakest_topic[0]

class SpacedRepetitionStrategy(TopicSelectionStrategy):
    """Select topic based on time since last interaction."""
    
    def select_next_topic(self, subtopics_progress: Dict[str, Dict[str, Any]]) -> Optional[str]:
        if not subtopics_progress:
            return None
        
        now = datetime.now()
        oldest_topic = None
        oldest_time = timedelta.max
        
        for subtopic, data in subtopics_progress.items():
            last_updated = data.get('last_updated')
            if last_updated:
                try:
                    last_time = datetime.fromisoformat(last_updated.replace('Z', '+00:00'))
                    time_diff = now - last_time
                    if time_diff > oldest_time:
                        oldest_time = time_diff
                        oldest_topic = subtopic
                except:
                    continue
        
        return oldest_topic

class AdaptiveStrategy(TopicSelectionStrategy):
    """Combine multiple factors for topic selection."""
    
    def __init__(self, knowledge_weight: float = 0.6, time_weight: float = 0.4):
        self.knowledge_weight = knowledge_weight
        self.time_weight = time_weight
    
    def select_next_topic(self, subtopics_progress: Dict[str, Dict[str, Any]]) -> Optional[str]:
        if not subtopics_progress:
            return None
        
        now = datetime.now()
        topic_scores = {}
        
        for subtopic, data in subtopics_progress.items():
            # Knowledge gap score (lower is better)
            knowledge_score = data.get('knowledge_score', 0)
            knowledge_gap = 100 - knowledge_score
            
            # Time gap score (higher is better for selection)
            time_score = 0
            last_updated = data.get('last_updated')
            if last_updated:
                try:
                    last_time = datetime.fromisoformat(last_updated.replace('Z', '+00:00'))
                    hours_since = (now - last_time).total_seconds() / 3600
                    time_score = min(hours_since / 24, 1.0)  # Normalize to 0-1
                except:
                    time_score = 0
            
            # Combined score
            combined_score = (knowledge_gap * self.knowledge_weight + 
                            time_score * self.time_weight)
            
            topic_scores[subtopic] = combined_score
        
        # Return topic with highest combined score
        return max(topic_scores.items(), key=lambda x: x[1])[0]

# =============================
# State Pattern - Learning States
# =============================

class LearningState(ABC):
    """Abstract learning state."""
    
    @abstractmethod
    def select_teaching_method(self, context: Dict[str, Any]) -> str:
        """Select appropriate teaching method for current state."""
        pass
    
    @abstractmethod
    def get_state_name(self) -> str:
        """Get the name of this state."""
        pass

class ExplorationState(LearningState):
    """State for exploring new topics."""
    
    def select_teaching_method(self, context: Dict[str, Any]) -> str:
        return "deep_dive"
    
    def get_state_name(self) -> str:
        return "Exploration"

class ReinforcementState(LearningState):
    """State for reinforcing learned topics."""
    
    def select_teaching_method(self, context: Dict[str, Any]) -> str:
        return "practice_focused"
    
    def get_state_name(self) -> str:
        return "Reinforcement"

class MasteryState(LearningState):
    """State for mastering topics."""
    
    def select_teaching_method(self, context: Dict[str, Any]) -> str:
        return "assessment"
    
    def get_state_name(self) -> str:
        return "Mastery"

class LearningStateManager:
    """Manages learning state transitions."""
    
    def __init__(self):
        self.current_state = ExplorationState()
        self.states = {
            'exploration': ExplorationState(),
            'reinforcement': ReinforcementState(),
            'mastery': MasteryState()
        }
    
    def update_state(self, subtopics_progress: Dict[str, Dict[str, Any]]):
        """Update state based on learning progress."""
        if not subtopics_progress:
            return
        
        # Calculate average knowledge score
        total_score = 0
        topic_count = 0
        
        for data in subtopics_progress.values():
            score = data.get('knowledge_score', 0)
            total_score += score
            topic_count += 1
        
        if topic_count == 0:
            return
        
        avg_score = total_score / topic_count
        
        # State transition logic
        if avg_score < 40:
            self.current_state = self.states['exploration']
        elif avg_score < 70:
            self.current_state = self.states['reinforcement']
        else:
            self.current_state = self.states['mastery']
    
    def get_current_teaching_method(self, context: Dict[str, Any]) -> str:
        """Get teaching method for current state."""
        return self.current_state.select_teaching_method(context)
    
    def get_current_state_name(self) -> str:
        """Get current state name."""
        return self.current_state.get_state_name()

# =============================
# Composite Pattern - Mind Map Structure
# =============================

class MindMapNode:
    """Represents a node in the mind map hierarchy."""
    
    def __init__(self, name: str, progress_data: Optional[Dict[str, Any]] = None):
        self.name = name
        self.progress_data = progress_data or {}
        self.children: List[MindMapNode] = []
        self.parent: Optional[MindMapNode] = None
    
    def add_child(self, child: 'MindMapNode'):
        """Add a child node."""
        child.parent = self
        self.children.append(child)
    
    def get_progress_summary(self) -> Dict[str, Any]:
        """Get aggregated progress summary."""
        if not self.children:
            return self.progress_data
        
        # Aggregate from children
        total_time = 0
        total_interactions = 0
        total_score = 0
        child_count = 0
        
        for child in self.children:
            child_summary = child.get_progress_summary()
            total_time += child_summary.get('time_spent', 0)
            total_interactions += child_summary.get('interactions', 0)
            total_score += child_summary.get('knowledge_score', 0)
            child_count += 1
        
        if child_count > 0:
            avg_score = total_score / child_count
        else:
            avg_score = 0
        
        return {
            'time_spent': total_time,
            'interactions': total_interactions,
            'knowledge_score': avg_score,
            'child_count': child_count
        }
    
    def find_node(self, name: str) -> Optional['MindMapNode']:
        """Find a node by name."""
        if self.name == name:
            return self
        
        for child in self.children:
            result = child.find_node(name)
            if result:
                return result
        
        return None

class MindMapStructure:
    """Manages the complete mind map structure."""
    
    def __init__(self, root_name: str = "Learning Topic"):
        self.root = MindMapNode(root_name)
        self.node_positions = {}  # Cache for node positions
    
    def add_subtopic(self, subtopic_name: str, progress_data: Dict[str, Any]):
        """Add or update a subtopic node."""
        # Check if node already exists
        existing_node = self.root.find_node(subtopic_name)
        if existing_node:
            existing_node.progress_data = progress_data
        else:
            # Create new node
            new_node = MindMapNode(subtopic_name, progress_data)
            self.root.add_child(new_node)
    
    def get_all_subtopics(self) -> Dict[str, Dict[str, Any]]:
        """Get all subtopics with their progress data."""
        result = {}
        
        def collect_nodes(node: MindMapNode):
            if node != self.root:  # Skip root node
                result[node.name] = node.progress_data
            for child in node.children:
                collect_nodes(child)
        
        collect_nodes(self.root)
        return result
    
    def get_root_summary(self) -> Dict[str, Any]:
        """Get overall progress summary."""
        return self.root.get_progress_summary()

# =============================
# Factory Pattern - Visualization Components
# =============================

class MindMapVisualizationFactory:
    """Factory for creating different types of mind map visualizations."""
    
    @staticmethod
    def create_visualization(visualization_type: str, data: Dict[str, Any]):
        """Create a visualization based on type."""
        if visualization_type == "tree":
            return TreeVisualization(data)
        elif visualization_type == "radial":
            return RadialVisualization(data)
        elif visualization_type == "hierarchical":
            return HierarchicalVisualization(data)
        else:
            return DefaultVisualization(data)

class BaseVisualization:
    """Base class for mind map visualizations."""
    
    def __init__(self, data: Dict[str, Any]):
        self.data = data
        self.fig = None
    
    def create_visualization(self):
        """Create the visualization."""
        raise NotImplementedError
    
    def render(self):
        """Render the visualization."""
        if self.fig:
            st.plotly_chart(self.fig, use_container_width=True)
        else:
            st.info("No data available for visualization.")

class TreeVisualization(BaseVisualization):
    """Tree-based mind map visualization."""
    
    def create_visualization(self):
        """Create tree visualization."""
        if not self.data:
            return
        
        # Create tree structure
        fig = go.Figure()
        
        # Add nodes
        for subtopic, progress in self.data.items():
            color = self._get_progress_color(progress.get('knowledge_score', 0))
            size = 20 + (progress.get('interactions', 0) * 2)
            
            fig.add_trace(go.Scatter(
                x=[progress.get('x', 0)],
                y=[progress.get('y', 0)],
                mode='markers+text',
                marker=dict(size=size, color=color),
                text=[subtopic],
                name=subtopic,
                hovertemplate=f"<b>{subtopic}</b><br>" +
                             f"Knowledge: {progress.get('knowledge_score', 0):.1f}%<br>" +
                             f"Time: {progress.get('time_spent', 0):.1f}m<br>" +
                             "<extra></extra>"
            ))
        
        fig.update_layout(
            title="Learning Progress Tree",
            showlegend=False,
            plot_bgcolor='white',
            height=400
        )
        
        self.fig = fig
    
    def _get_progress_color(self, knowledge_score: float) -> str:
        """Get color based on knowledge score."""
        if knowledge_score >= 80:
            return '#2E8B57'
        elif knowledge_score >= 60:
            return '#FFD700'
        elif knowledge_score >= 40:
            return '#FFA500'
        else:
            return '#FF6347'

class RadialVisualization(BaseVisualization):
    """Radial mind map visualization."""
    
    def create_visualization(self):
        """Create radial visualization."""
        if not self.data:
            return
        
        # Create radial layout
        fig = go.Figure()
        
        # Calculate positions in a circle
        items = list(self.data.items())
        n_items = len(items)
        
        for i, (subtopic, progress) in enumerate(items):
            angle = (2 * np.pi * i) / n_items
            radius = 1.0
            
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)
            
            color = self._get_progress_color(progress.get('knowledge_score', 0))
            size = 20 + (progress.get('interactions', 0) * 2)
            
            fig.add_trace(go.Scatter(
                x=[x],
                y=[y],
                mode='markers+text',
                marker=dict(size=size, color=color),
                text=[subtopic],
                name=subtopic,
                hovertemplate=f"<b>{subtopic}</b><br>" +
                             f"Knowledge: {progress.get('knowledge_score', 0):.1f}%<br>" +
                             "<extra></extra>"
            ))
        
        fig.update_layout(
            title="Learning Progress Radial View",
            showlegend=False,
            plot_bgcolor='white',
            height=400,
            xaxis=dict(range=[-1.5, 1.5]),
            yaxis=dict(range=[-1.5, 1.5])
        )
        
        self.fig = fig
    
    def _get_progress_color(self, knowledge_score: float) -> str:
        """Get color based on knowledge score."""
        if knowledge_score >= 80:
            return '#2E8B57'
        elif knowledge_score >= 60:
            return '#FFD700'
        elif knowledge_score >= 40:
            return '#FFA500'
        else:
            return '#FF6347'

class HierarchicalVisualization(BaseVisualization):
    """Hierarchical mind map visualization."""
    
    def create_visualization(self):
        """Create hierarchical visualization."""
        if not self.data:
            return
        
        # Create hierarchical layout
        fig = go.Figure()
        
        # Sort by knowledge score for hierarchical display
        sorted_items = sorted(
            self.data.items(),
            key=lambda x: x[1].get('knowledge_score', 0)
        )
        
        for i, (subtopic, progress) in enumerate(sorted_items):
            y_pos = i
            x_pos = progress.get('knowledge_score', 0) / 100  # Scale to 0-1
            
            color = self._get_progress_color(progress.get('knowledge_score', 0))
            size = 20 + (progress.get('interactions', 0) * 2)
            
            fig.add_trace(go.Scatter(
                x=[x_pos],
                y=[y_pos],
                mode='markers+text',
                marker=dict(size=size, color=color),
                text=[subtopic],
                name=subtopic,
                hovertemplate=f"<b>{subtopic}</b><br>" +
                             f"Knowledge: {progress.get('knowledge_score', 0):.1f}%<br>" +
                             "<extra></extra>"
            ))
        
        fig.update_layout(
            title="Learning Progress Hierarchy",
            showlegend=False,
            plot_bgcolor='white',
            height=400,
            xaxis_title="Knowledge Score (%)",
            yaxis_title="Topics"
        )
        
        self.fig = fig
    
    def _get_progress_color(self, knowledge_score: float) -> str:
        """Get color based on knowledge score."""
        if knowledge_score >= 80:
            return '#2E8B57'
        elif knowledge_score >= 60:
            return '#FFD700'
        elif knowledge_score >= 40:
            return '#FFA500'
        else:
            return '#FF6347'

class DefaultVisualization(BaseVisualization):
    """Default visualization when no specific type is specified."""
    
    def create_visualization(self):
        """Create default visualization."""
        if not self.data:
            return
        
        # Create simple bar chart
        topics = list(self.data.keys())
        scores = [data.get('knowledge_score', 0) for data in self.data.values()]
        
        fig = px.bar(
            x=topics,
            y=scores,
            title="Learning Progress Overview",
            labels={'x': 'Topics', 'y': 'Knowledge Score (%)'},
            color=scores,
            color_continuous_scale='RdYlGn'
        )
        
        fig.update_layout(height=400)
        self.fig = fig

# =============================
# Main Learning Tracking System
# =============================

class LearningTrackingSystem:
    """Main system that coordinates all components."""
    
    def __init__(self):
        # Initialize components
        self.mind_map_viz = MindMapVisualization()
        self.progress_analytics = ProgressAnalytics()
        self.state_manager = LearningStateManager()
        self.mind_map_structure = MindMapStructure()
        
        # Topic selection strategies
        self.strategies = {
            'knowledge_gap': KnowledgeGapStrategy(),
            'spaced_repetition': SpacedRepetitionStrategy(),
            'adaptive': AdaptiveStrategy()
        }
        self.current_strategy = self.strategies['adaptive']
        
        # Register observers
        self.observers = [self.mind_map_viz, self.progress_analytics]
    
    def update_progress(self, subtopic: str, progress_data: Dict[str, Any]):
        """Update progress for a subtopic."""
        # Add position data for visualization if not present
        if 'x' not in progress_data or 'y' not in progress_data:
            # Generate simple positions for visualization
            all_progress = self.mind_map_structure.get_all_subtopics()
            num_topics = len(all_progress)
            
            # Simple grid layout
            import math
            if num_topics > 0:
                index = list(all_progress.keys()).index(subtopic) if subtopic in all_progress else num_topics
                angle = (2 * math.pi * index) / max(num_topics, 1)
                radius = 1.0
                progress_data['x'] = radius * math.cos(angle)
                progress_data['y'] = radius * math.sin(angle)
            else:
                progress_data['x'] = 0
                progress_data['y'] = 0
        
        # Update mind map structure
        self.mind_map_structure.add_subtopic(subtopic, progress_data)
        
        # Notify observers
        for observer in self.observers:
            observer.update(subtopic, progress_data)
        
        # Update learning state
        all_progress = self.mind_map_structure.get_all_subtopics()
        self.state_manager.update_state(all_progress)
    
    def get_next_topic(self) -> Optional[str]:
        """Get the next topic to focus on."""
        all_progress = self.mind_map_structure.get_all_subtopics()
        return self.current_strategy.select_next_topic(all_progress)
    
    def get_teaching_method(self, context: Dict[str, Any] = None) -> str:
        """Get the appropriate teaching method for current state."""
        if context is None:
            context = {}
        return self.state_manager.get_current_teaching_method(context)
    
    def get_current_state(self) -> str:
        """Get current learning state name."""
        return self.state_manager.get_current_state_name()
    
    def get_learning_insights(self) -> Dict[str, Any]:
        """Get learning insights and recommendations."""
        return self.progress_analytics.get_learning_insights()
    
    def render_mind_map(self, visualization_type: str = "tree"):
        """Render the mind map visualization."""
        all_progress = self.mind_map_structure.get_all_subtopics()
        
        # Create visualization using factory
        viz = MindMapVisualizationFactory.create_visualization(
            visualization_type, all_progress
        )
        viz.create_visualization()
        viz.render()
    
    def get_progress_summary(self) -> Dict[str, Any]:
        """Get overall progress summary."""
        return self.mind_map_structure.get_root_summary()
    
    def set_strategy(self, strategy_name: str):
        """Set the topic selection strategy."""
        if strategy_name in self.strategies:
            self.current_strategy = self.strategies[strategy_name]
    
    def get_available_strategies(self) -> List[str]:
        """Get list of available strategies."""
        return list(self.strategies.keys())
