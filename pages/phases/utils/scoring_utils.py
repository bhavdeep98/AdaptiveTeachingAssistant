"""
Scoring and achievement utility functions for the learning system.
Contains functions for score calculation, sigil assignment, and level progression.
"""

import streamlit as st
import pandas as pd
from datetime import datetime
import re
from openai import OpenAI

# Import other utilities
from pages.phases.utils.ai_functions import add_token_usage


def get_sigil_for_score(score):
    """Returns appropriate sigil based on score."""
    if score >= 100:
        return "🏆", "Master", "You have achieved complete mastery of this concept!"
    elif score >= 90:
        return "🌟", "Expert", "Exceptional understanding demonstrated!"
    elif score >= 80:
        return "⭐", "Advanced", "Strong grasp of the material!"
    elif score >= 70:
        return "✨", "Proficient", "Good understanding with room for growth."
    elif score >= 60:
        return "💫", "Competent", "Basic understanding achieved."
    elif score >= 50:
        return "🌱", "Developing", "Some understanding, needs more practice."
    else:
        return "🌱", "Beginner", "Starting the learning journey!"


def get_level_and_features(score):
    """Returns level and unlocked features based on score."""
    if score >= 100:
        return 5, "Diamond", [
            "All features unlocked",
            "Access to advanced materials",
            "Priority support",
            "Exclusive content access"
        ]
    elif score >= 80:
        return 4, "Gold", [
            "Chat with Teacher and Model",
            "Access advanced analytics",
            "Access advanced subtopics",
            "Access Olympiad Level Exams"
        ]
    elif score >= 60:
        return 3, "Silver", [
            "Access advanced subtopics",
            "Chat with Model",
            "Access Olympiad Level Exams"
        ]
    elif score >= 50:
        return 2, "Bronze", [
            "View hints",
            "Chat with Model"
        ]
    else:
        return 1, "Starter", [
            "Basic learning only"
        ]


def calculate_final_score_from_chat(client, concept, chat_history_str, rubric):
    """Calculate final score based on chat interactions using AI evaluation."""
    
    prompt = f"""Analyze this learning conversation about {concept} and provide a final assessment.

Conversation History:
{chat_history_str}

Rubric: {rubric}

Based on the conversation, evaluate the student's understanding and provide:
1. A detailed feedback summary
2. **Final Score:** [number between 0-100]

Be fair but thorough in your assessment."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=500
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        return f"Error calculating score: {str(e)}\n\n**Final Score:** 75"


def get_detailed_feedback_on_answer(client, question, answer, rubric):
    """Get detailed feedback on a specific answer."""
    prompt = f"""Evaluate this student answer:

Question: {question}
Answer: {answer}

Rubric: {rubric}

Provide constructive feedback and a score (0-100)."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=300
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        return f"Error getting feedback: {str(e)}"


def extract_score_from_assessment(assessment_text):
    """Extract numerical score from assessment text."""
    score_match = re.search(r'\*\*Final Score:\*\*\s*(\d+)', assessment_text)
    return int(score_match.group(1)) if score_match else 75


def calculate_session_metrics():
    """Calculate metrics for the current learning session."""
    return {
        'prompt_tokens': st.session_state.get('total_prompt_tokens', 0),
        'completion_tokens': st.session_state.get('total_completion_tokens', 0),
        'session_duration': _get_session_duration(),
        'total_decision_cost': _get_total_decision_cost(),
        'openai_cost': _calculate_openai_cost()
    }


def _get_session_duration():
    """Calculate session duration in minutes."""
    start_time = st.session_state.get('session_start_time')
    if start_time:
        return int((datetime.now() - start_time).total_seconds() / 60)
    return 0


def _get_total_decision_cost():
    """Calculate total cost from decision engine history."""
    if st.session_state.get('history'):
        return sum([h['Cost'] for h in st.session_state.history])
    return 0.0


def _calculate_openai_cost():
    """Calculate OpenAI API cost based on token usage."""
    prompt_tokens = st.session_state.get('total_prompt_tokens', 0)
    completion_tokens = st.session_state.get('total_completion_tokens', 0)
    
    # Pricing as of June 2024 for gpt-4-turbo
    prompt_cost = prompt_tokens / 1000 * 0.01
    completion_cost = completion_tokens / 1000 * 0.03
    
    return prompt_cost + completion_cost


def display_cost_breakdown():
    """Display detailed cost breakdown in Streamlit."""
    if st.session_state.get('history'):
        # Show breakdown
        cost_breakdown = pd.DataFrame(st.session_state.history)[['Turn', 'Concept', 'Decision', 'Cost']].set_index('Turn')
        st.markdown("**Cost Breakdown by Turn:**")
        st.dataframe(cost_breakdown)


def get_improvement_tips(score):
    """Get personalized improvement tips based on score."""
    if score >= 100:
        return "You have mastered this concept! Try teaching it to someone else or explore more advanced topics."
    elif score >= 80:
        return "You understand the core concepts well. To reach full mastery, review minor details and try explaining the concept in your own words."
    elif score >= 60:
        return "Some key misunderstandings remain. Revisit the explanation, focus on the areas you missed, and try answering the questions again."
    else:
        return "Major concepts are still unclear. Carefully review the feedback, ask clarifying questions, and consider seeking a different explanation or more examples."


def highlight_rubric_score(rubric, score):
    """Highlight the appropriate rubric band for the student's score."""
    rubric_lines = rubric.split('\n')
    highlighted = False
    highlighted_lines = []
    
    for line in rubric_lines:
        # Try to extract the score threshold from the start of the line
        match = re.match(r"(\d+):", line.strip())
        if match:
            threshold = int(match.group(1))
            if not highlighted and score >= threshold:
                highlighted_lines.append(f"<span style='background-color:#d1ffd6; padding:2px 6px; border-radius:4px; font-weight:bold;'>{line}</span>")
                highlighted = True
            else:
                highlighted_lines.append(line)
        else:
            highlighted_lines.append(line)
    
    # Add special case for very low scores
    if not highlighted and score < 50:
        highlighted_lines.append("<span style='background-color:#fff3cd; padding:2px 6px; border-radius:4px; font-weight:bold;'>Below 50: Major concepts are still unclear.</span>")
    
    return highlighted_lines