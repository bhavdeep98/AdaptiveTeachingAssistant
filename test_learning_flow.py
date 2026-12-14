#!/usr/bin/env python3
"""
Test script to verify the learning phase flow
"""
import sys
import os
sys.path.append('.')

# Mock streamlit session state
class MockSessionState:
    def __init__(self):
        self.data = {}
    
    def get(self, key, default=None):
        return self.data.get(key, default)
    
    def __setattr__(self, key, value):
        if key == 'data':
            super().__setattr__(key, value)
        else:
            self.data[key] = value
    
    def __getattr__(self, key):
        return self.data.get(key)

# Test the learning phase initialization
def test_learning_phase_flow():
    print("Testing learning phase flow...")
    
    # Check if the main flow conditions would be met
    mock_session = MockSessionState()
    
    # Test condition 1: cs_explanation_shown
    explanation_shown = mock_session.get('cs_explanation_shown', False)
    print(f"1. cs_explanation_shown: {explanation_shown}")
    if not explanation_shown:
        print("   -> Would show explanation and return None")
        return False
    
    # Test condition 2: cs_subtopic_selected  
    subtopic_selected = mock_session.get('cs_subtopic_selected', False)
    print(f"2. cs_subtopic_selected: {subtopic_selected}")
    if not subtopic_selected:
        print("   -> Would show subtopic selection and return None")
        return False
    
    print("3. All conditions met - would proceed to main interface")
    return True

def test_imports():
    print("Testing imports...")
    try:
        from pages.phases.learning_phase_3_0 import execute_learning_phase_3_0
        print("✅ learning_phase_3_0 import successful")
        
        from decision_engine import DecisionEngine, DecisionCategory
        print("✅ decision_engine import successful")
        
        from pages.phases.utils.topic_adherence_system import TopicAdherenceSystem
        print("✅ topic_adherence_system import successful")
        
        return True
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("LEARNING PHASE FLOW TEST")
    print("=" * 50)
    
    imports_ok = test_imports()
    flow_ok = test_learning_phase_flow()
    
    print("\n" + "=" * 50)
    print("SUMMARY:")
    print(f"Imports: {'✅ OK' if imports_ok else '❌ FAILED'}")
    print(f"Flow Logic: {'✅ OK' if flow_ok else '❌ BLOCKED'}")
    
    if not flow_ok:
        print("\nThe learning phase is returning None early because:")
        print("- cs_explanation_shown is False (blocks at explanation)")
        print("- cs_subtopic_selected is False (blocks at subtopic selection)")
        print("\nUser needs to click through both phases to reach main interface.")
