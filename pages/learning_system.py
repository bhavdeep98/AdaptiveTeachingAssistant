import os
import streamlit as st
import numpy as np
import pandas as pd
import re
from sentence_transformers import SentenceTransformer
from openai import OpenAI
import sqlite3
from datetime import datetime

# Import UserDatabase from shared module
try:
    from shared_database import UserDatabase
except ImportError:
    # Fallback if shared_database is not available
    class UserDatabase:
        def save_learning_progress(self, username, concept, score, time_spent=0):
            return True

# Import decision engine
try:
    from decision_engine import (
        initialize_decision_engine, 
        DecisionEngine, 
        DecisionCategory, 
        ContextVector
    )
except ImportError:
    # Fallback if decision_engine is not available
    from enum import Enum
    class DecisionCategory(Enum):
        TEACHER_AI_DECISION = "teacher_ai_decision"
    class ContextVector:
        def __init__(self, **kwargs):
            pass
        def to_vector(self):
            return np.zeros(11)
    
    class DecisionEngine:
        def __init__(self, *args, **kwargs):
            # Initialize a simple fallback decision engine
            self.algorithms = {}
            self.category_arms = {
                DecisionCategory.TEACHER_AI_DECISION: 2,  # AI vs Human Teacher
            }
            # Initialize simple algorithm for TEACHER_AI_DECISION
            self.algorithms[DecisionCategory.TEACHER_AI_DECISION] = self._create_simple_algorithm(2)
        
        def _create_simple_algorithm(self, n_arms):
            """Create a simple fallback algorithm."""
            class SimpleAlgorithm:
                def __init__(self, n_arms):
                    self.n_arms = n_arms
                    self.counts = np.zeros(n_arms)
                    self.rewards = np.zeros(n_arms)
                
                def predict(self, context):
                    # Simple random choice for fallback
                    return np.array([0])  # Always choose arm 0 (AI Model)
                
                def partial_fit(self, context, actions, rewards):
                    # Simple update for fallback
                    pass
                
                def get_statistics(self):
                    return {
                        'total_pulls': 0,
                        'arm_pulls': [0, 0],
                        'avg_rewards': [0.0, 0.0]
                    }
            
            return SimpleAlgorithm(n_arms)
        
        def make_decision(self, category, context_vector, algorithm_type=None):
            if category == DecisionCategory.TEACHER_AI_DECISION:
                return 0, "AI Model", 0.01  # Default to AI model
            else:
                return 0, "Default", 0.01
        
        def update_with_feedback(self, *args, **kwargs):
            pass
        
        def get_statistics(self, category=None):
            if category == DecisionCategory.TEACHER_AI_DECISION:
                return {
                    'total_pulls': 0,
                    'arm_pulls': [0, 0],
                    'avg_rewards': [0.0, 0.0]
                }
            return {}
        
        def reset(self, category=None):
            pass
    
    def initialize_decision_engine(session_state, embedding_model, algorithm_type="BootstrappedUCB"):
        """Fallback initialize_decision_engine function."""
        if 'decision_engine' not in session_state:
            session_state.decision_engine = DecisionEngine()
        return session_state.decision_engine

# Open Education Philosophy:
# This application is built on the core ideology of open education: making high-quality learning resources, explanations, and adaptive feedback accessible to all students, regardless of background or ability to pay. All core learning content is open and accessible. Special curated Olympiad-level exams are unlocked as rewards for mastery, but the main learning journey remains open to everyone.

# --- Core Components ---

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# LinUCB class moved to decision_engine.py module

# --- OpenAI Agent Functions ---

def process_learning_materials(client, concept_materials):
    """
    Process uploaded files and web links to extract relevant context for learning.
    
    Args:
        client: OpenAI client
        concept_materials: Dictionary containing uploaded_files, web_links, and selected_concept
    
    Returns:
        str: Processed context information
    """
    context_parts = []
    
    # Process uploaded files
    if concept_materials.get('uploaded_files'):
        context_parts.append("### 📁 Uploaded Materials Analysis")
        
        for file in concept_materials['uploaded_files']:
            try:
                if file.type == "text/plain" or file.name.endswith('.txt'):
                    # Process text files
                    content = file.read().decode('utf-8')
                    context_parts.append(f"**File: {file.name}**\n{content[:1000]}...")
                    
                elif file.type == "application/pdf" or file.name.endswith('.pdf'):
                    # Process PDF files
                    try:
                        import PyPDF2
                        pdf_reader = PyPDF2.PdfReader(file)
                        content = ""
                        for page in pdf_reader.pages[:3]:  # First 3 pages
                            content += page.extract_text() + "\n"
                        context_parts.append(f"**PDF File: {file.name}**\n{content[:1000]}...")
                    except ImportError:
                        context_parts.append(f"**PDF File: {file.name}** (PDF processing not available)")
                    except Exception as e:
                        context_parts.append(f"**PDF File: {file.name}** (Error: {str(e)})")
                    
                elif file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document" or file.name.endswith('.docx'):
                    # Process DOCX files
                    try:
                        from docx import Document
                        doc = Document(file)
                        content = ""
                        for paragraph in doc.paragraphs[:20]:  # First 20 paragraphs
                            content += paragraph.text + "\n"
                        context_parts.append(f"**DOCX File: {file.name}**\n{content[:1000]}...")
                    except ImportError:
                        context_parts.append(f"**DOCX File: {file.name}** (DOCX processing not available)")
                    except Exception as e:
                        context_parts.append(f"**DOCX File: {file.name}** (Error: {str(e)})")
                    
                elif file.type.startswith('image/'):
                    # Process images using OpenAI Vision API
                    try:
                        from PIL import Image
                        import io
                        
                        # Convert to PIL Image
                        image = Image.open(file)
                        
                        # Use OpenAI Vision API to analyze image
                        response = client.chat.completions.create(
                            model="gpt-4-vision-preview",
                            messages=[
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": "Describe the content of this image in detail, focusing on any educational or learning-related information."},
                                        {
                                            "type": "image_url",
                                            "image_url": {
                                                "url": f"data:image/{file.type};base64,{file.read().hex()}"
                                            }
                                        }
                                    ]
                                }
                            ],
                            max_tokens=500
                        )
                        
                        image_description = response.choices[0].message.content
                        context_parts.append(f"**Image File: {file.name}**\n{image_description}")
                        
                    except Exception as e:
                        context_parts.append(f"**Image File: {file.name}** (Error analyzing image: {str(e)})")
                    
            except Exception as e:
                context_parts.append(f"**Error processing {file.name}**: {str(e)}")
    
    # Process web links
    if concept_materials.get('web_links'):
        context_parts.append("### 🌐 Web Resources")
        for link in concept_materials['web_links']:
            try:
                import requests
                from bs4 import BeautifulSoup
                
                response = requests.get(link, timeout=10)
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Extract text content
                text_content = ""
                for paragraph in soup.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6'])[:10]:  # First 10 elements
                    text_content += paragraph.get_text() + "\n"
                
                context_parts.append(f"**Resource**: {link}")
                context_parts.append(f"**Content**: {text_content[:800]}...")
                
            except Exception as e:
                context_parts.append(f"**Resource**: {link}")
                context_parts.append(f"**Error fetching content**: {str(e)}")
    
    if context_parts:
        return "\n\n".join(context_parts)
    else:
        return "No additional materials provided."

def add_token_usage(response):
    """Helper to add token usage from OpenAI response to session state."""
    usage = getattr(response, 'usage', None)
    if usage:
        st.session_state.total_prompt_tokens = st.session_state.get('total_prompt_tokens', 0) + usage.prompt_tokens
        st.session_state.total_completion_tokens = st.session_state.get('total_completion_tokens', 0) + usage.completion_tokens

def get_feynman_explanation(client, concept, previous_feedback="", grade_level=10):
    """Generates a structured explanation using the improved Feynman prompt, tailored to grade_level."""
    context_prompt = ""
    if previous_feedback:
        context_prompt = f"""
        <prior_feedback>
        The student previously struggled with this topic. Here is the feedback from their last attempt. Pay special attention to clarifying these specific points of confusion in your new explanation.
        Feedback: {previous_feedback}
        </prior_feedback>
        """

    # Check if concept contains additional context from uploaded materials
    materials_context = ""
    if "\n\nAdditional Context:\n" in concept:
        # Split concept and materials context
        parts = concept.split("\n\nAdditional Context:\n")
        concept = parts[0]
        materials_context = parts[1]
        
        context_prompt += f"""
        <student_materials>
        The student has provided additional learning materials. Use this context to make your explanation more relevant and personalized:
        {materials_context}
        </student_materials>
        """

    prompt = f"""
    You are FeynmanGPT, an elite educational AI that transforms complex concepts into crystal-clear explanations. Your explanations are so good that students remember them months later and can teach them to others.

    <mission>
    Create an explanation of "{concept}" that a class {grade_level} student with zero background knowledge can understand, remember, and teach back to a friend within 5 minutes.
    </mission>
    {context_prompt}
    <output_format>
    Structure your response exactly like this:

    🧠 **CORE IDEA**
    [One punchy sentence that captures the essence - no jargon allowed]

    🔗 **MENTAL MODEL**
    [A vivid analogy using something from their daily life - think Netflix, Instagram, gaming, sports, cooking]

    ⚙️ **THE PROCESS**
    Step 1: [What happens first - use action words]
    Step 2: [What happens next - be specific]
    Step 3: [The final result - make it concrete]

    🎯 **REAL-WORLD EXAMPLE**
    [A specific example they can picture in their head - use names, numbers, colors, sizes]

    ❌ **WHAT PEOPLE GET WRONG**
    [The #1 misconception - address it head-on]

    💡 **WHY YOU CARE**
    [Connect to their world - money, grades, relationships, future, survival]
    </output_format>

    <quality_standards>
    CRITICAL REQUIREMENTS:
    - Use zero jargon - if a 13-year-old couldn't understand it, rewrite it
    - Every analogy must connect to Gen Z experiences (apps, games, social media, streaming)
    - Keep each section to 2-3 sentences maximum
    - Test: Could they explain this concept back to their friend after one read?
    - Tailor the explanation to a class {grade_level} student.
    - If student materials are provided, reference them naturally in your explanation.
    </quality_standards>

    Now explain "{concept}" following this exact structure and style.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=1000
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error generating explanation: {e}")
        return f"Error generating explanation for {concept}. Please try again."

def generate_gap_questions(client, explanation):
    """Generates gap assessment questions based on the explanation."""
    prompt = f"""
    Based on this explanation, generate 3 multiple-choice questions that test understanding of the key concepts:

    {explanation}

    Format each question as:
    Q1: [Question text]
    A) [Option A]
    B) [Option B] 
    C) [Option C]
    D) [Option D]
    Correct: [Letter of correct answer]

    Make questions that test deep understanding, not just memorization.
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=800
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error generating questions: {e}")
        return "Error generating questions. Please try again."

def get_detailed_feedback_on_answer(client, question, answer, rubric):
    """Provides detailed feedback on a student's answer."""
    prompt = f"""
    Question: {question}
    Student Answer: {answer}
    Rubric: {rubric}

    Provide detailed feedback on the student's answer. Consider:
    1. Accuracy of the response
    2. Understanding demonstrated
    3. Areas for improvement
    4. Specific suggestions for better understanding

    Format your response as:
    **Score:** [0-100]
    **Feedback:** [Detailed feedback]
    **Suggestions:** [Specific improvement suggestions]
    """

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
        st.error(f"Error generating feedback: {e}")
        return "Error generating feedback. Please try again."

def calculate_final_score_from_chat(client, concept, chat_history_str, rubric):
    """Calculates final score based on chat interaction."""
    prompt = f"""
    Concept: {concept}
    Chat History: {chat_history_str}
    Rubric: {rubric}

    Based on the chat interaction, assess the student's understanding of the concept.
    Consider:
    1. Depth of questions asked
    2. Quality of responses
    3. Engagement level
    4. Demonstrated understanding

    Provide a final score (0-100) and detailed feedback.
    Format as:
    **Final Score:** [0-100]
    **Assessment:** [Detailed assessment]
    **Strengths:** [What they did well]
    **Areas for Improvement:** [What they can improve]
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=600
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error calculating final score: {e}")
        return "Error calculating final score. Please try again."

def get_subtopics_for_concept(client, concept, grade_level=10):
    """Gets related subtopics for a concept."""
    prompt = f"""
    For the concept "{concept}" at grade level {grade_level}, provide 5 related subtopics that would help deepen understanding.
    Format as a simple list:
    1. [Subtopic 1]
    2. [Subtopic 2]
    3. [Subtopic 3]
    4. [Subtopic 4]
    5. [Subtopic 5]
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=300
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        st.error(f"Error getting subtopics: {e}")
        return "Error getting subtopics. Please try again."

def save_conversation_to_file(conversation_id, concept, messages, username=""):
    """Saves the learning conversation to a local file."""
    try:
        # Create conversations directory if it doesn't exist
        import os
        conversations_dir = "conversations"
        if not os.path.exists(conversations_dir):
            os.makedirs(conversations_dir)
        
        # Create filename with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{conversations_dir}/{conversation_id}_{timestamp}.txt"
        
        # Format conversation for saving
        conversation_text = f"""Learning Conversation: {concept}
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Student: {username if username else 'Anonymous'}

Conversation:
"""
        
        for message in messages:
            role = "Teacher" if message["role"] == "assistant" else "Student"
            conversation_text += f"\n{role}: {message['content']}\n"
        
        # Save to file
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(conversation_text)
        
        return filename
    except Exception as e:
        st.error(f"Error saving conversation: {e}")
        return None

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

# --- Authentication Check ---
if 'authenticated' not in st.session_state or not st.session_state.authenticated:
    st.warning("Please login to access the learning system.")
    if st.button("Go to Login"):
        st.switch_page("pages/login_dashboard.py")
    st.stop()

# --- Streamlit UI ---

st.set_page_config(layout="wide", page_title="Advanced Adaptive Learning System")

# --- Sidebar for Settings ---
with st.sidebar:
    st.header("⚙️ System Settings")
    
    # User info and navigation
    if st.session_state.authenticated and st.session_state.username:
        st.markdown(f"**Welcome, {st.session_state.username}!**")
        if st.button("📊 Dashboard"):
            st.switch_page("pages/login_dashboard.py")
        st.divider()
    
    api_key = st.text_input("OpenAI API Key", type="password")
    client = OpenAI(api_key=api_key) if api_key else None

    st.subheader("Decision Engine Parameters")
    alpha = st.slider("Alpha (α)", 0.1, 5.0, 1.0, 0.1)
    st.caption("Controls exploration. Higher alpha encourages the system to try the less-chosen option to see if it's better.")

    lambda_val = st.slider("Lambda (λ)", 1, 20, 10)
    st.caption("Represents the 'value of learning'. A higher lambda means the system will heavily prioritize high-quality answers from the Teacher, even if it costs more.")

    st.subheader("Cost Settings")
    cost_model = st.number_input("Cost to Ask AI Model", 0.0, 1.0, 0.05, 0.01)
    st.caption("The cost assigned when the system chooses the AI model to provide an explanation.")
    cost_teacher = st.number_input("Cost to Ask Teacher", 0.0, 5.0, 1.0, 0.1)
    st.caption("The high cost assigned when the system decides it needs a human Teacher's expertise.")

    st.subheader("Learning Goal")
    acceptable_score = st.slider("Acceptable Gap Score", 50, 100, 90)
    rubric = st.text_area("Evaluation Rubric", "100: All concepts are fully understood and can be explained with nuance.\n80: Core concepts are correct, minor details might be shaky.\n60: Some key misunderstandings remain.\n<50: Major concepts are still unclear.", height=150)

    st.subheader("Student Grade Level")
    grade_level = st.slider("Grade/Class", 6, 12, 10)
    st.session_state.grade_level = grade_level
    
    # Decision Engine Statistics
    if 'decision_engine' in st.session_state:
        st.subheader("🤖 Decision Engine Stats")
        
        # Get statistics for teacher/ai decisions
        stats = st.session_state.decision_engine.get_statistics(DecisionCategory.TEACHER_AI_DECISION)
        
        if stats:
            st.metric("Total Decisions", stats.get('total_pulls', 0))
            
            if stats.get('arm_pulls'):
                ai_pulls = stats['arm_pulls'][0] if len(stats['arm_pulls']) > 0 else 0
                teacher_pulls = stats['arm_pulls'][1] if len(stats['arm_pulls']) > 1 else 0
                
                st.metric("AI Model Used", ai_pulls)
                st.metric("Human Teacher Used", teacher_pulls)
                
                if stats.get('avg_rewards'):
                    ai_avg = stats['avg_rewards'][0] if len(stats['avg_rewards']) > 0 else 0
                    teacher_avg = stats['avg_rewards'][1] if len(stats['avg_rewards']) > 1 else 0
                    
                    st.metric("AI Avg Reward", f"{ai_avg:.3f}")
                    st.metric("Teacher Avg Reward", f"{teacher_avg:.3f}")
        
        # Algorithm selection
        st.subheader("🧠 Algorithm Settings")
        algorithm_type = st.selectbox(
            "Algorithm Type",
            ["BootstrappedUCB", "LinUCB", "EpsilonGreedy", "AdaptiveGreedy", "LogisticUCB", "ExploreFirst"],
            format_func=lambda x: x.replace('UCB', ' UCB').replace('Greedy', ' Greedy')
        )
        
        if st.button("Reset Decision Engine"):
            st.session_state.decision_engine.reset(DecisionCategory.TEACHER_AI_DECISION)
            st.success("Decision engine reset!")
            st.rerun()

# --- Initialize Session State ---
if 'app_state' not in st.session_state:
    st.session_state.app_state = 'WELCOME'
    st.session_state.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    # Decision engine will be initialized when needed
    st.session_state.history = []
    st.session_state.turn = 0
    st.session_state.last_feedback_summary = ""
    st.session_state.total_prompt_tokens = 0
    st.session_state.total_completion_tokens = 0
    st.session_state.session_start_time = datetime.now()
    st.session_state.current_concept = ""

# --- Main App Logic ---

if st.session_state.app_state == 'WELCOME':
    st.title("🚀 Welcome to the Adaptive Learning System")
    st.markdown("### An AI-powered tutor that learns how to teach you best.")
    st.info("""
    This application is an intelligent tutoring system designed to optimize your learning experience. It features a smart decision engine that chooses the best way to teach you a concept—either by using a powerful AI agent or by requesting help from a human teacher. It then tests your knowledge, identifies gaps in your understanding, and provides a personalized feedback loop to help you master any topic.
    """)
    if st.button("▶️ Try Me!", type="primary"):
        st.session_state.app_state = 'CONCEPT_SELECTION'
        st.rerun()

elif st.session_state.app_state == 'CONCEPT_SELECTION':
    st.header("1. Choose a Concept to Learn")
    
    # Initialize session state for concept materials
    if 'concept_materials' not in st.session_state:
        st.session_state.concept_materials = {
            'uploaded_files': [],
            'web_links': [],
            'selected_concept': None
        }
    
    # Create tabs for different input methods
    tab1, tab2, tab3 = st.tabs(["📚 Curated Concepts", "📁 Upload Materials", "🌐 Web Links"])
    
    with tab1:
        st.subheader("Select from Curated Learning Topics")
        
        # Curated concept categories
        concept_categories = {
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
        
        # Display concept selection
        selected_category = st.selectbox("Choose a subject area:", list(concept_categories.keys()))
        
        if selected_category:
            selected_concept = st.selectbox(
                f"Select a {selected_category} topic:",
                concept_categories[selected_category]
            )
            
            if selected_concept:
                st.session_state.concept_materials['selected_concept'] = selected_concept
                st.success(f"✅ Selected: {selected_concept}")
    
    with tab2:
        st.subheader("Upload Learning Materials")
        st.info("Upload PDFs, text files, or images to provide context for your learning session.")
        
        uploaded_files = st.file_uploader(
            "Choose files to upload",
            type=['pdf', 'txt', 'docx', 'png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT, DOCX, PNG, JPG"
        )
        
        if uploaded_files:
            st.session_state.concept_materials['uploaded_files'] = uploaded_files
            st.success(f"✅ Uploaded {len(uploaded_files)} file(s)")
            
            # Display uploaded files
            for i, file in enumerate(uploaded_files):
                st.write(f"📄 {file.name} ({file.size} bytes)")
    
    with tab3:
        st.subheader("Add Web Links for Context")
        st.info("Provide URLs to web pages, articles, or resources that relate to your learning topic.")
        
        web_link = st.text_input(
            "Enter a web URL:",
            placeholder="https://example.com/article",
            help="Enter a valid URL to provide additional context"
        )
        
        if web_link:
            if web_link not in st.session_state.concept_materials['web_links']:
                st.session_state.concept_materials['web_links'].append(web_link)
                st.success("✅ Link added!")
        
        # Display added links
        if st.session_state.concept_materials['web_links']:
            st.subheader("Added Links:")
            for i, link in enumerate(st.session_state.concept_materials['web_links']):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(f"🔗 {link}")
                with col2:
                    if st.button(f"Remove", key=f"remove_link_{i}"):
                        st.session_state.concept_materials['web_links'].pop(i)
                        st.rerun()
    
    # Concept input fallback
    st.divider()
    st.subheader("Or Enter Your Own Concept")
    concept_input = st.text_input(
        "What concept would you like to learn today?", 
        key="concept_input",
        placeholder="e.g., Machine Learning, Quantum Physics, Shakespeare..."
    )
    
    if concept_input:
        st.session_state.current_concept = concept_input
        st.session_state.concept_materials['selected_concept'] = concept_input
    
    # Display selected concept and materials
    if (st.session_state.concept_materials['selected_concept'] or 
        st.session_state.concept_materials['uploaded_files'] or 
        st.session_state.concept_materials['web_links']):
        
        st.divider()
        st.subheader("📋 Your Learning Session Summary")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.session_state.concept_materials['selected_concept']:
                st.info(f"**Topic:** {st.session_state.concept_materials['selected_concept']}")
            
            if st.session_state.concept_materials['uploaded_files']:
                st.info(f"**Files:** {len(st.session_state.concept_materials['uploaded_files'])} uploaded")
            
            if st.session_state.concept_materials['web_links']:
                st.info(f"**Links:** {len(st.session_state.concept_materials['web_links'])} added")
        
        with col2:
            st.markdown("**Next Steps:**")
            st.markdown("1. The system will analyze your materials")
            st.markdown("2. Choose the best explanation method")
            st.markdown("3. Provide personalized learning content")
    
    # System explanation
    with st.container(border=True):
        st.subheader("How This System Works")

        cols = st.columns(2)
        with cols[0]:
            st.markdown("""
            #### The Problem
            Not every student learns the same way, and not every question requires a human expert. Our system addresses a core challenge in education: **When should a student use an AI tutor, and when is it better to ask a human teacher?**

            #### The Actors
            - **The Student (You!):** The learner at the center of the experience.
            - **The AI Agent:** An advanced AI (FeynmanGPT) that provides clear, memorable explanations. It's fast and cheap but might not be perfect.
            - **The Teacher:** A human expert who provides gold-standard explanations at a higher "cost."

            #### How It Learns
            The system uses a **Reinforcement Learning** algorithm (`LinUCB`) to make its decision. With every topic you learn, it gets smarter. It learns a policy to balance the **cost** of asking the teacher against the **learning gain** you achieve. The goal is to maximize your learning efficiently.
            """)
        with cols[1]:
            st.markdown("""
            #### The Learning Journey
            1. **Concept Selection:** Choose what you want to learn
            2. **Learning Phase:** Chat with your friendly AI teacher
            3. **Assessment:** Test your understanding with questions
            4. **Final Report:** See your progress and achievements

            #### Teaching Approach
            - **Student-Focused:** Learn from YOUR uploaded materials
            - **Conversational Learning:** Natural chat-based interaction
            - **Personalized Support:** Adapts to your learning style
            - **Active Engagement:** Encourages questions and participation
            """)

    # Start learning button
    if (st.session_state.concept_materials['selected_concept'] or concept_input):
        if st.button("🚀 Start Learning Session", type="primary"):
            # Set the current concept
            if st.session_state.concept_materials['selected_concept']:
                st.session_state.current_concept = st.session_state.concept_materials['selected_concept']
            elif concept_input:
                st.session_state.current_concept = concept_input
            
            st.session_state.app_state = 'LEARNING_PHASE'
            st.rerun()

elif st.session_state.app_state == 'LEARNING_PHASE':
    st.header("2. 🎓 Learning Phase")
    
    if not client:
        st.error("Please enter your OpenAI API key in the sidebar to continue.")
        st.stop()
    
    concept = st.session_state.current_concept
    
    # Process uploaded materials and web links for context
    materials_context = ""
    if 'concept_materials' in st.session_state:
        with st.spinner("Processing your learning materials..."):
            materials_context = process_learning_materials(client, st.session_state.concept_materials)
    
    # Display materials analysis if available
    if materials_context and materials_context != "No additional materials provided.":
        with st.expander("📁 Your Learning Materials Analysis", expanded=True):
            st.markdown(materials_context)
    
    # Initialize decision engine if not already done
    if 'decision_engine' not in st.session_state:
        st.session_state.decision_engine = initialize_decision_engine(
            st.session_state, 
            st.session_state.embed_model, 
            "BootstrappedUCB"
        )
    
    # Create context vector from student information
    if st.session_state.authenticated:
        # Get user data for context
        db = UserDatabase()
        user_info, progress = db.get_user_data(st.session_state.username)
        
        context_vector = ContextVector(
            gpa=user_info[10] if user_info and user_info[10] else 3.0,
            past_grades_subject=user_info[10] if user_info and user_info[10] else 75.0,
            past_grades_category=75.0,  # Default for now
            consecutive_days_study=1,  # Default for now
            total_study_time=sum([p[3] for p in progress]) / 60.0 if progress else 0.0,  # Convert minutes to hours
            preferred_learning_style="visual",  # Default for now
            attention_span=30,  # Default for now
            previous_success_rate=0.75,  # Default for now
            motivation_level=7,  # Default for now
            time_of_day=datetime.now().hour,
            day_of_week=datetime.now().weekday()
        )
    else:
        # Default context for anonymous users
        context_vector = ContextVector(
            time_of_day=datetime.now().hour,
            day_of_week=datetime.now().weekday()
        )
    
    # Make decision using the decision engine
    arm_index, decision_name, decision_cost = st.session_state.decision_engine.make_decision(
        DecisionCategory.TEACHER_AI_DECISION,
        context_vector
    )
    
    st.info(f"🤖 System Decision: Using {decision_name} (Cost: ${decision_cost:.2f})")
    
    # Initialize learning chat session
    if "learning_messages" not in st.session_state:
        st.session_state.learning_messages = []
        st.session_state.conversation_started = False
        st.session_state.conversation_id = f"{concept}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Enhanced explanation with materials context
    enhanced_concept = concept
    if materials_context and materials_context != "No additional materials provided.":
        enhanced_concept = f"{concept}\n\nAdditional Context:\n{materials_context}"
    
    # Start conversation if not already started
    if not st.session_state.conversation_started:
        with st.spinner(f"Preparing your personalized learning session with {decision_name}..."):
            # Create natural, step-by-step teacher introduction
            if materials_context and materials_context != "No additional materials provided.":
                teacher_intro = f"""Hey! 👋 I'm here to help you understand **{concept}**. I can see you've uploaded some materials - that's great! 

Let me start with a simple example to get us going. Think of this like we're just chatting about something you're curious about.

What's one thing about {concept} that you'd like to understand better? Or should I start with a basic example? 😊"""
            else:
                # For curated concepts without uploaded materials
                teacher_intro = f"""Hey! 👋 I'm here to help you understand **{concept}**. 

Let me start with a simple example to get us going. Think of this like we're just chatting about something you're curious about.

What's one thing about {concept} that you'd like to understand better? Or should I start with a basic example? 😊"""
            
            st.session_state.learning_messages.append({"role": "assistant", "content": teacher_intro})
            st.session_state.conversation_started = True
    
    # Display chat interface
    st.markdown("### 💬 Chat with Your Teacher")
    
    # Display chat history
    for message in st.session_state.learning_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Share your thoughts, ask questions, or let me know how you're feeling..."):
        st.session_state.learning_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get AI response focused on student's materials
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                # Create system prompt for natural, step-by-step teaching
                system_prompt = f"""You are a friendly teacher who knows this student personally. You're not giving a lecture - you're having a natural conversation to help them understand {concept}.

Your teaching style:
- Start with simple examples, not complex explanations
- Ask questions to understand what they know
- Build understanding step by step
- Use everyday language, not academic jargon
- Reference their uploaded materials naturally if they have any
- Keep responses short and conversational
- Adapt your explanation based on their responses

Think of this as a casual chat where you're helping a friend understand something. Don't overwhelm them with information - start simple and go deeper only if they're ready."""
                
                response = client.chat.completions.create(
                    model="gpt-4-turbo",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        *[{"role": m["role"], "content": m["content"]} for m in st.session_state.learning_messages]
                    ],
                    temperature=0.7,
                    max_tokens=400
                )
                add_token_usage(response)
                response_content = response.choices[0].message.content
                st.markdown(response_content)
        
        st.session_state.learning_messages.append({"role": "assistant", "content": response_content})
    
    # Continue to assessment
    if st.button("✅ I'm Ready for Assessment", type="primary"):
        # Save conversation before moving to assessment
        if st.session_state.learning_messages:
            username = st.session_state.username if st.session_state.authenticated else ""
            saved_file = save_conversation_to_file(
                st.session_state.conversation_id,
                concept,
                st.session_state.learning_messages,
                username
            )
            if saved_file:
                st.success(f"💾 Conversation saved to {saved_file}")
        
        st.session_state.app_state = 'GAP_ASSESSMENT'
        st.rerun()

elif st.session_state.app_state == 'GAP_ASSESSMENT':
    st.header("3. 🎯 Knowledge Gap Assessment")
    
    if not client:
        st.error("Please enter your OpenAI API key in the sidebar to continue.")
        st.stop()
    
    concept = st.session_state.current_concept
    
    # Initialize assessment chat session
    if "assessment_messages" not in st.session_state:
        st.session_state.assessment_messages = []
        st.session_state.assessment_started = False
    
    # Start assessment if not already started
    if not st.session_state.assessment_started:
        # Load conversation context from learning phase
        learning_context = ""
        if st.session_state.learning_messages:
            # Get the last few messages from learning phase for context
            recent_messages = st.session_state.learning_messages[-5:]  # Last 5 messages
            learning_context = "\n".join([f"{m['role']}: {m['content']}" for m in recent_messages])
        
        # Create assessment introduction
        assessment_intro = f"""Great! Now let's see how well you understand **{concept}**. 

I'll ask you a few questions to check your understanding. Don't worry - this is just to see what we should focus on next. 

Ready to start? 😊"""
        
        st.session_state.assessment_messages.append({"role": "assistant", "content": assessment_intro})
        st.session_state.assessment_started = True
    
    # Display assessment chat interface
    st.markdown("### 💬 Assessment Chat")
    
    # Display chat history
    for message in st.session_state.assessment_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input for assessment
    if prompt := st.chat_input("Answer the question or ask for clarification..."):
        st.session_state.assessment_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get AI response for assessment
        with st.chat_message("assistant"):
            with st.spinner("Evaluating your understanding..."):
                # Get context from learning phase
                learning_context = ""
                if st.session_state.learning_messages:
                    recent_messages = st.session_state.learning_messages[-5:]  # Last 5 messages
                    learning_context = "\n".join([f"Learning: {m['role']}: {m['content']}" for m in recent_messages])
                
                # Create system prompt for assessment
                system_prompt = f"""You are a friendly teacher assessing a student's understanding of {concept}.

Your assessment approach:
- Ask follow-up questions to test understanding
- Provide gentle feedback on answers
- Identify knowledge gaps
- Keep the conversation encouraging and supportive
- Ask 2-3 questions total to assess understanding

Previous learning conversation context:
{learning_context}

Current assessment conversation:
{chr(10).join([f"{m['role']}: {m['content']}" for m in st.session_state.assessment_messages])}

Ask your next assessment question or provide feedback on their answer."""
                
                response = client.chat.completions.create(
                    model="gpt-4-turbo",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        *[{"role": m["role"], "content": m["content"]} for m in st.session_state.assessment_messages]
                    ],
                    temperature=0.7,
                    max_tokens=300
                )
                add_token_usage(response)
                response_content = response.choices[0].message.content
                st.markdown(response_content)
        
        st.session_state.assessment_messages.append({"role": "assistant", "content": response_content})
    
    # Continue to final report
    if st.button("✅ Assessment Complete", type="primary"):
        st.session_state.app_state = 'FINAL_REPORT'
        st.rerun()



elif st.session_state.app_state == 'FINAL_REPORT':
    st.header("5. 📊 Final Report")
    
    if not client:
        st.error("Please enter your OpenAI API key in the sidebar to continue.")
        st.stop()
    
    concept = st.session_state.current_concept
    
    # Calculate final score based on all chat interactions
    all_conversations = []
    
    if st.session_state.learning_messages:
        all_conversations.extend([f"Learning: {m['role']}: {m['content']}" for m in st.session_state.learning_messages])
    
    if st.session_state.assessment_messages:
        all_conversations.extend([f"Assessment: {m['role']}: {m['content']}" for m in st.session_state.assessment_messages])
    

    
    chat_history = "\n".join(all_conversations)
    
    with st.spinner("Calculating final assessment..."):
        final_assessment = calculate_final_score_from_chat(client, concept, chat_history, rubric)
    
    # Extract score from assessment
    import re
    score_match = re.search(r'\*\*Final Score:\*\*\s*(\d+)', final_assessment)
    score = int(score_match.group(1)) if score_match else 75
    
    st.session_state.final_score = score
    st.session_state.final_feedback = final_assessment
    
    # Update decision engine with feedback
    if 'decision_engine' in st.session_state and st.session_state.history:
        try:
            # Get the last decision from history
            last_decision = st.session_state.history[-1]
            arm_index = last_decision.get('Arm_Index', 0)
            
            # Calculate time spent
            time_spent = st.session_state.get('session_start_time', 0)
            if time_spent:
                time_spent = int((datetime.now() - time_spent).total_seconds() / 60)
            else:
                time_spent = 0
            
            # Create proper context vector for decision engine
            context_vector = ContextVector(
                gpa=st.session_state.get('student_gpa', 3.0),
                past_grades_subject=st.session_state.get('past_grades_subject', 75.0),
                past_grades_category=st.session_state.get('past_grades_category', 75.0),
                consecutive_days_study=st.session_state.get('consecutive_days_study', 0),
                total_study_time=st.session_state.get('total_study_time', 0.0),
                preferred_learning_style=st.session_state.get('preferred_learning_style', 'visual'),
                attention_span=st.session_state.get('attention_span', 30),
                previous_success_rate=st.session_state.get('previous_success_rate', 0.75),
                motivation_level=st.session_state.get('motivation_level', 7),
                time_of_day=datetime.now().hour,
                day_of_week=datetime.now().weekday()
            )
            
            # Update decision engine with feedback
            st.session_state.decision_engine.update_with_feedback(
                category=DecisionCategory.TEACHER_AI_DECISION,
                arm_index=arm_index,
                context_vector=context_vector,
                learning_score=score,
                cost=last_decision.get('Cost', 0.01),
                time_spent=time_spent,
                student_satisfaction=1.0,  # You can make this dynamic based on user feedback
                engagement_level=1.0  # You can make this dynamic based on user feedback
            )
            
            st.success("🤖 Decision engine updated with your learning outcomes!")
            
        except Exception as e:
            st.warning(f"Could not update decision engine: {e}")
    
    sigil_icon, sigil_name, sigil_desc = get_sigil_for_score(score)
    level, level_name, unlocked_features = get_level_and_features(score)
    
    st.markdown(f"# {sigil_icon} {sigil_name}")
    st.info(sigil_desc)
    st.caption(f"(You earned this for your performance on this concept. Score: {score}%)")

    st.subheader(f"🎮 Your Level: {level} — {level_name}")
    st.markdown("**Unlocked Features:**")
    for feat in unlocked_features:
        st.markdown(f"- {feat}")
    st.caption("Unlock higher levels by mastering more concepts!")

    # Olympiad Level Exams unlock
    if level >= 3:
        st.success("🎯 You have unlocked access to curated, manually verified Olympiad Level Exams!")
        st.button("View Olympiad Level Exams (Coming Soon)", disabled=True)
    else:
        st.info("Reach Silver level or higher to unlock access to curated Olympiad Level Exams!")

    st.subheader("Final Evaluation Summary")
    st.info(st.session_state.final_feedback)

    # --- Rubric Explanation and Highlight ---
    st.subheader("📝 Evaluation Rubric & Analysis")
    st.markdown("Your answers are evaluated using the following rubric. The feedback and score you receive are based on these criteria:")
    rubric_lines = rubric.split('\n')
    highlighted = False
    for line in rubric_lines:
        # Try to extract the score threshold from the start of the line
        import re
        match = re.match(r"(\d+):", line.strip())
        if match:
            threshold = int(match.group(1))
            if not highlighted and score >= threshold:
                st.markdown(f"<span style='background-color:#d1ffd6; padding:2px 6px; border-radius:4px; font-weight:bold;'>{line}</span>", unsafe_allow_html=True)
                highlighted = True
            else:
                st.markdown(line)
        else:
            st.markdown(line)
    if not highlighted and score < 50:
        st.markdown(f"<span style='background-color:#fff3cd; padding:2px 6px; border-radius:4px; font-weight:bold;'>Below 50: Major concepts are still unclear.</span>", unsafe_allow_html=True)

    st.caption("The highlighted band above shows where your score fits in the rubric.")

    # --- Save Learning Progress ---
    if st.session_state.authenticated and st.session_state.username:
        try:
            db = UserDatabase()
            concept = st.session_state.get('current_concept', 'Unknown Concept')
            time_spent = st.session_state.get('session_start_time', 0)
            if time_spent:
                time_spent = int((datetime.now() - time_spent).total_seconds() / 60)
            else:
                time_spent = 0
            
            success = db.save_learning_progress(
                st.session_state.username, 
                concept, 
                score, 
                time_spent
            )
            if success:
                st.success("✅ Your learning progress has been saved!")
            else:
                st.warning("⚠️ Could not save progress. Please try again.")
        except Exception as e:
            st.error(f"Error saving progress: {e}")

    # --- Actionable Tips for Improvement ---
    st.subheader("💡 Tips to Improve")
    if score >= 100:
        st.success("You have mastered this concept! Try teaching it to someone else or explore more advanced topics.")
    elif score >= 80:
        st.info("You understand the core concepts well. To reach full mastery, review minor details and try explaining the concept in your own words.")
    elif score >= 60:
        st.warning("Some key misunderstandings remain. Revisit the explanation, focus on the areas you missed, and try answering the questions again.")
    else:
        st.error("Major concepts are still unclear. Carefully review the feedback, ask clarifying questions, and consider seeking a different explanation or more examples.")

    # --- Cost Metrics ---
    st.subheader("💰 Cost Metrics for This Session")
    if st.session_state.history:
        # Calculate total cost (old, model-based)
        total_cost = sum([h['Cost'] for h in st.session_state.history])
        st.metric("Total Cost (Model Reward System)", f"${total_cost:.2f}")
        # Show breakdown
        cost_breakdown = pd.DataFrame(st.session_state.history)[['Turn', 'Concept', 'Decision', 'Cost']].set_index('Turn')
        st.markdown("**Cost Breakdown by Turn:**")
        st.dataframe(cost_breakdown)

    # --- OpenAI API Token Usage and Real Cost ---
    prompt_tokens = st.session_state.get('total_prompt_tokens', 0)
    completion_tokens = st.session_state.get('total_completion_tokens', 0)
    st.markdown(f"**OpenAI API Token Usage:**  ")
    st.markdown(f"- Prompt tokens: `{prompt_tokens}`  ")
    st.markdown(f"- Completion tokens: `{completion_tokens}`  ")
    # Pricing as of June 2024 for gpt-4-turbo
    prompt_cost = prompt_tokens / 1000 * 0.01
    completion_cost = completion_tokens / 1000 * 0.03
    total_openai_cost = prompt_cost + completion_cost
    st.metric("OpenAI API Cost (gpt-4-turbo)", f"${total_openai_cost:.4f}")
    st.caption("Pricing: $0.01/1K prompt tokens, $0.03/1K completion tokens (gpt-4-turbo, June 2024)")

    if score < acceptable_score:
        if st.button("Continue Learning This Concept"):
             st.session_state.app_state = 'LEARNING_PHASE' # Loop back to refine
             st.rerun()

    if st.button("Learn a New Concept"):
        st.session_state.app_state = 'WELCOME'
        st.session_state.last_feedback_summary = ""
        st.rerun()

    st.divider()
    st.subheader("Decision History")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history).set_index('Turn')
        st.dataframe(df) 