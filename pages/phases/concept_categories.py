"""
Concept Categories Module
Contains curated learning topics organized by subject areas.
"""

from typing import Dict, List

def get_concept_categories() -> Dict[str, List[str]]:
    """
    Get curated concept categories organized by subject.
    
    Returns:
        Dict[str, List[str]]: Dictionary with subject names as keys and lists of topics as values
    """
    return {
        "Mathematics": [
            "Linear Algebra Fundamentals",
            "Calculus: Derivatives and Applications", 
            "Probability and Statistics",
            "Geometry: Euclidean and Non-Euclidean",
            "Number Theory Basics"
        ],
        "Physics": [
            "Classical Mechanics",
            "Electromagnetism",
            "Quantum Mechanics Basics",
            "Thermodynamics",
            "Wave Physics"
        ],
        "Computer Science": [
            "Data Structures and Algorithms",
            "Object-Oriented Programming",
            "Database Design",
            "Machine Learning Fundamentals",
            "Web Development Basics"
        ],
        "Biology": [
            "Cell Biology",
            "Genetics and Inheritance",
            "Evolutionary Biology",
            "Ecology and Ecosystems",
            "Human Anatomy"
        ],
        "Chemistry": [
            "Atomic Structure",
            "Chemical Bonding",
            "Organic Chemistry",
            "Biochemistry",
            "Chemical Kinetics"
        ]
    }

def get_subject_names() -> List[str]:
    """
    Get list of available subject names.
    
    Returns:
        List[str]: List of subject names
    """
    return list(get_concept_categories().keys())

def get_topics_for_subject(subject: str) -> List[str]:
    """
    Get topics for a specific subject.
    
    Args:
        subject (str): Name of the subject
        
    Returns:
        List[str]: List of topics for the subject
    """
    categories = get_concept_categories()
    return categories.get(subject, []) 