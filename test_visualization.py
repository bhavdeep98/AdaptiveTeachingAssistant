#!/usr/bin/env python3
"""
Test script for the mind map visualization.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pages.utils.learning_tracking_system import LearningTrackingSystem

def test_visualization():
    """Test the mind map visualization with sample data."""
    print("🧪 Testing Mind Map Visualization...")
    
    # Initialize the system
    system = LearningTrackingSystem()
    print("✅ Learning tracking system initialized")
    
    # Add sample data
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
    
    # Add data to system
    for subtopic, data in sample_data.items():
        system.update_progress(subtopic, data)
        print(f"✅ Added data for: {subtopic}")
    
    # Check if data is loaded
    all_progress = system.mind_map_structure.get_all_subtopics()
    print(f"✅ Total topics loaded: {len(all_progress)}")
    print(f"✅ Topics: {list(all_progress.keys())}")
    
    # Test next topic recommendation
    next_topic = system.get_next_topic()
    print(f"✅ Next topic recommendation: {next_topic}")
    
    # Test learning insights
    insights = system.get_learning_insights()
    print(f"✅ Learning insights: {insights}")
    
    # Test current state
    current_state = system.get_current_state()
    print(f"✅ Current learning state: {current_state}")
    
    print("\n🎉 Visualization test completed successfully!")

if __name__ == "__main__":
    test_visualization()
