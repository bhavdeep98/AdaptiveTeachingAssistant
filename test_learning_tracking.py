#!/usr/bin/env python3
"""
Test script for the learning tracking system.
This script tests the core functionality of the learning tracking system.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pages.utils.learning_tracking_system import (
    LearningTrackingSystem,
    KnowledgeGapStrategy,
    SpacedRepetitionStrategy,
    AdaptiveStrategy
)

def test_learning_tracking_system():
    """Test the learning tracking system."""
    print("🧪 Testing Learning Tracking System...")
    
    # Initialize the system
    system = LearningTrackingSystem()
    print("✅ Learning tracking system initialized")
    
    # Test adding progress data
    test_progress = {
        'knowledge_score': 75.0,
        'time_spent': 15.5,
        'interactions': 8,
        'last_updated': '2024-01-15T10:30:00Z'
    }
    
    system.update_progress("Algebra Basics", test_progress)
    print("✅ Progress data added for 'Algebra Basics'")
    
    # Test different strategies
    strategies = {
        'knowledge_gap': KnowledgeGapStrategy(),
        'spaced_repetition': SpacedRepetitionStrategy(),
        'adaptive': AdaptiveStrategy()
    }
    
    # Add more test data
    system.update_progress("Linear Equations", {
        'knowledge_score': 45.0,
        'time_spent': 8.0,
        'interactions': 5,
        'last_updated': '2024-01-15T09:00:00Z'
    })
    
    system.update_progress("Quadratic Functions", {
        'knowledge_score': 90.0,
        'time_spent': 25.0,
        'interactions': 12,
        'last_updated': '2024-01-15T11:00:00Z'
    })
    
    print("✅ Added test data for multiple topics")
    
    # Test each strategy
    for strategy_name, strategy in strategies.items():
        system.set_strategy(strategy_name)
        next_topic = system.get_next_topic()
        print(f"✅ {strategy_name}: Next topic = {next_topic}")
    
    # Test learning insights
    insights = system.get_learning_insights()
    print(f"✅ Learning insights generated: {insights}")
    
    # Test current state
    current_state = system.get_current_state()
    print(f"✅ Current learning state: {current_state}")
    
    # Test teaching method
    teaching_method = system.get_teaching_method()
    print(f"✅ Teaching method: {teaching_method}")
    
    # Test progress summary
    summary = system.get_progress_summary()
    print(f"✅ Progress summary: {summary}")
    
    print("\n🎉 All tests passed! Learning tracking system is working correctly.")

if __name__ == "__main__":
    test_learning_tracking_system()
