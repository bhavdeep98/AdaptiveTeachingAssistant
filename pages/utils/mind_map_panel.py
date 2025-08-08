import streamlit as st
from typing import Dict, Any, Optional
from pages.utils.learning_tracking_system import LearningTrackingSystem
import plotly.graph_objects as go
import plotly.express as px

class MindMapPanel:
    """UI component for displaying the mind map and learning progress."""
    
    def __init__(self, learning_system: LearningTrackingSystem):
        self.learning_system = learning_system
    
    def render(self):
        """Render the complete mind map panel."""
        with st.container(height=600):
            st.markdown("### 🧠 Learning Mind Map")
            
            # Debug information
            all_progress = self.learning_system.mind_map_structure.get_all_subtopics()
            st.caption(f"Debug: {len(all_progress)} topics loaded in mind map")
            if all_progress:
                st.caption(f"Topics: {list(all_progress.keys())}")
            
            # If no data, add sample data for demonstration
            if not all_progress:
                st.info("📊 No learning data available. Adding sample data for demonstration.")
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
                    self.learning_system.update_progress(subtopic, data)
                
                st.success("✅ Sample data loaded for demonstration")
                st.rerun()
            
            # Strategy selection
            self._render_strategy_selector()
            
            # Mind map visualization
            self._render_mind_map()
            
            # Learning insights
            self._render_learning_insights()
            
            # Progress summary
            self._render_progress_summary()
            
            # Next topic recommendation
            self._render_next_topic_recommendation()
    
    def _render_strategy_selector(self):
        """Render the topic selection strategy selector."""
        st.markdown("#### 🎯 Topic Selection Strategy")
        
        available_strategies = self.learning_system.get_available_strategies()
        strategy_descriptions = {
            'knowledge_gap': 'Focus on topics with lowest knowledge scores',
            'spaced_repetition': 'Focus on topics not recently studied',
            'adaptive': 'Balance knowledge gaps and time since last study'
        }
        
        selected_strategy = st.selectbox(
            "Choose strategy:",
            options=available_strategies,
            format_func=lambda x: x.replace('_', ' ').title(),
            help="Select how the system should choose which topic to focus on next"
        )
        
        if selected_strategy:
            self.learning_system.set_strategy(selected_strategy)
            st.caption(f"📝 {strategy_descriptions.get(selected_strategy, '')}")
    
    def _render_mind_map(self):
        """Render the mind map visualization."""
        st.markdown("#### 📊 Learning Progress Visualization")
        
        # Visualization type selector
        viz_type = st.selectbox(
            "Visualization type:",
            options=["tree", "radial", "hierarchical", "default"],
            format_func=lambda x: x.title(),
            help="Choose how to display your learning progress"
        )
        
        # Render the mind map
        self.learning_system.render_mind_map(viz_type)
        
        # Add interactive features
        self._render_interactive_features()
    
    def _render_interactive_features(self):
        """Render interactive features for the mind map."""
        all_progress = self.learning_system.mind_map_structure.get_all_subtopics()
        
        if all_progress:
            st.markdown("#### 🎯 Focus on Specific Topic")
            
            # Create a list of topics with their progress
            topic_options = []
            for topic, progress in all_progress.items():
                score = progress.get('knowledge_score', 0)
                time_spent = progress.get('time_spent', 0)
                interactions = progress.get('interactions', 0)
                
                display_text = f"{topic} (Score: {score:.1f}%, Time: {time_spent:.1f}m, Interactions: {interactions})"
                topic_options.append((display_text, topic))
            
            if topic_options:
                selected_topic_display = st.selectbox(
                    "Select a topic to focus on:",
                    options=[opt[0] for opt in topic_options],
                    help="Choose a specific topic to focus your learning on"
                )
                
                # Find the actual topic name
                selected_topic = None
                for display, topic in topic_options:
                    if display == selected_topic_display:
                        selected_topic = topic
                        break
                
                if selected_topic and st.button("Focus on this topic", type="secondary"):
                    st.session_state.current_focus_subtopic = selected_topic
                    st.success(f"🎯 Now focusing on: {selected_topic}")
                    st.rerun()
    
    def _render_learning_insights(self):
        """Render learning insights and analytics."""
        st.markdown("#### 📈 Learning Insights")
        
        insights = self.learning_system.get_learning_insights()
        
        if insights['weakest_topics']:
            st.markdown("**🔴 Areas needing attention:**")
            for topic in insights['weakest_topics'][:3]:
                st.caption(f"• {topic}")
        
        if insights['strongest_topics']:
            st.markdown("**🟢 Strong areas:**")
            for topic in insights['strongest_topics'][:3]:
                st.caption(f"• {topic}")
        
        # Learning pace indicator
        current_state = self.learning_system.get_current_state()
        st.markdown(f"**🎓 Current Learning State:** {current_state}")
        
        # State-specific recommendations
        self._render_state_recommendations(current_state)
    
    def _render_state_recommendations(self, current_state: str):
        """Render recommendations based on current learning state."""
        recommendations = {
            'Exploration': [
                "Focus on understanding fundamental concepts",
                "Ask questions to clarify unclear areas",
                "Take time to build strong foundations"
            ],
            'Reinforcement': [
                "Practice applying concepts you've learned",
                "Review and connect related topics",
                "Focus on areas where you need more practice"
            ],
            'Mastery': [
                "Challenge yourself with advanced applications",
                "Help others understand the concepts",
                "Consider moving to more advanced topics"
            ]
        }
        
        if current_state in recommendations:
            st.markdown("**💡 Recommendations:**")
            for rec in recommendations[current_state]:
                st.caption(f"• {rec}")
    
    def _render_progress_summary(self):
        """Render overall progress summary."""
        st.markdown("#### 📊 Overall Progress")
        
        summary = self.learning_system.get_progress_summary()
        all_progress = self.learning_system.mind_map_structure.get_all_subtopics()
        
        if all_progress:
            # Calculate overall statistics
            total_topics = len(all_progress)
            avg_score = summary.get('knowledge_score', 0)
            total_time = summary.get('time_spent', 0)
            total_interactions = summary.get('interactions', 0)
            
            # Create progress metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Topics Studied", total_topics)
            
            with col2:
                st.metric("Avg Knowledge Score", f"{avg_score:.1f}%")
            
            with col3:
                st.metric("Total Time", f"{total_time:.1f}m")
            
            # Progress bar for overall completion
            if total_topics > 0:
                completion_percentage = min(avg_score, 100)
                st.progress(completion_percentage / 100)
                st.caption(f"Overall completion: {completion_percentage:.1f}%")
        
        else:
            st.info("No learning progress data available yet.")
    
    def _render_next_topic_recommendation(self):
        """Render next topic recommendation."""
        st.markdown("#### 🎯 Next Topic Recommendation")
        
        next_topic = self.learning_system.get_next_topic()
        
        if next_topic:
            st.success(f"**Recommended focus:** {next_topic}")
            
            # Get current progress for this topic
            all_progress = self.learning_system.mind_map_structure.get_all_subtopics()
            topic_progress = all_progress.get(next_topic, {})
            
            if topic_progress:
                score = topic_progress.get('knowledge_score', 0)
                time_spent = topic_progress.get('time_spent', 0)
                interactions = topic_progress.get('interactions', 0)
                
                st.caption(f"Current progress: {score:.1f}% knowledge, {time_spent:.1f}m spent, {interactions} interactions")
            
            # Reason for recommendation
            strategy_name = type(self.learning_system.current_strategy).__name__
            if "KnowledgeGap" in strategy_name:
                st.caption("📝 Selected because it has the lowest knowledge score")
            elif "SpacedRepetition" in strategy_name:
                st.caption("📝 Selected because it hasn't been studied recently")
            elif "Adaptive" in strategy_name:
                st.caption("📝 Selected based on knowledge gaps and time since last study")
            
            # Action button
            if st.button("Focus on this topic", type="primary"):
                st.session_state.current_focus_subtopic = next_topic
                st.success(f"🎯 Now focusing on: {next_topic}")
                st.rerun()
        
        else:
            st.info("No specific topic recommendation available. Continue exploring!")
    
    def render_compact_view(self):
        """Render a compact version for smaller spaces."""
        with st.container(height=400):
            st.markdown("### 🧠 Learning Progress")
            
            # Debug information
            all_progress = self.learning_system.mind_map_structure.get_all_subtopics()
            st.caption(f"Debug: {len(all_progress)} topics loaded")
            if all_progress:
                st.caption(f"Topics: {list(all_progress.keys())}")
            
            # If no data, add sample data for demonstration
            if not all_progress:
                st.info("📊 No learning data available. Adding sample data for demonstration.")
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
                    self.learning_system.update_progress(subtopic, data)
                
                st.success("✅ Sample data loaded for demonstration")
                st.rerun()
            
            # Quick strategy selector
            available_strategies = self.learning_system.get_available_strategies()
            selected_strategy = st.selectbox(
                "Strategy:",
                options=available_strategies,
                format_func=lambda x: x.replace('_', ' ').title(),
                key="compact_strategy"
            )
            
            if selected_strategy:
                self.learning_system.set_strategy(selected_strategy)
            
            # Compact mind map
            self.learning_system.render_mind_map("default")
            
            # Quick next topic
            next_topic = self.learning_system.get_next_topic()
            if next_topic:
                st.caption(f"🎯 Next: {next_topic}")
                if st.button("Focus", key="compact_focus"):
                    st.session_state.current_focus_subtopic = next_topic
                    st.rerun()
