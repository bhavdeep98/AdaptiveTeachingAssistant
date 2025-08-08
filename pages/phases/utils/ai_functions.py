"""
AI-related utility functions for the learning system.
Contains functions for processing materials, token tracking, and conversation management.
"""

import streamlit as st
import os
from datetime import datetime
from openai import OpenAI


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


def save_conversation_to_file(conversation_id, concept, messages, username=""):
    """Saves the learning conversation to a local file (if possible)."""
    try:
        # Check if running on Streamlit Cloud (no persistent file system)
        if _is_streamlit_cloud():
            # Store in session state instead of file system
            _save_to_session_state(conversation_id, concept, messages, username)
            return "session_storage"
        
        # Create conversations directory if it doesn't exist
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
        # Fallback to session storage if file saving fails
        _save_to_session_state(conversation_id, concept, messages, username)
        return "session_storage"


def _is_streamlit_cloud():
    """Check if running on Streamlit Cloud."""
    import os
    # Streamlit Cloud sets this environment variable
    return os.getenv("STREAMLIT_SHARING_MODE") is not None or os.getenv("STREAMLIT_CLOUD") is not None


def _save_to_session_state(conversation_id, concept, messages, username):
    """Save conversation to session state as fallback."""
    if 'saved_conversations' not in st.session_state:
        st.session_state.saved_conversations = []
    
    conversation_data = {
        'id': conversation_id,
        'concept': concept,
        'messages': messages,
        'username': username,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    st.session_state.saved_conversations.append(conversation_data)


def get_feynman_explanation(client, concept, previous_feedback="", grade_level=10):
    """Generates a structured explanation using the improved Feynman prompt, tailored to grade_level."""
    teacher_instructions = st.session_state.get('teacher_instructions', '').strip()
    ti_block = f"\n\n<teacher_instructions>\n{teacher_instructions}\n</teacher_instructions>\n" if teacher_instructions else ""
    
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
        base_concept, materials_context = concept.split("\n\nAdditional Context:\n", 1)
        concept = base_concept

    # Define grade-level appropriate language
    language_guidance = {
        8: "Use simple language, basic analogies, and short sentences. Avoid technical jargon.",
        9: "Use clear language with some technical terms, but explain them. Use relatable examples.",
        10: "Standard high school level. You can use academic terms but explain complex concepts.",
        11: "More advanced vocabulary. Can handle complex ideas but break them down step by step.", 
        12: "Pre-college level. Use sophisticated language but maintain clarity.",
        13: "College freshman level. More technical depth is appropriate."
    }.get(grade_level, "Use clear, accessible language appropriate for a high school student.")

    prompt = f"""{context_prompt}

    <instructions>
    You are an expert teacher using the Feynman Technique to explain {concept} to a grade {grade_level} student.{ti_block}

    Language Level: {language_guidance}

    Structure your explanation using these steps:

    1. **Simple Explanation** (2-3 sentences)
       Start with the most basic, intuitive explanation possible. What is the core idea?

    2. **Analogy** (2-3 sentences) 
       Provide a relatable, everyday analogy that captures the essence of the concept.

    3. **Key Components** (3-4 bullet points)
       Break down the main parts or aspects of the concept.

    4. **Example** (1 paragraph)
       Give a concrete example that demonstrates the concept in action.

    5. **Why It Matters** (2-3 sentences)
       Explain why this concept is important or useful to understand.

    6. **Common Misconceptions** (2-3 bullet points)
       Address typical misunderstandings students have about this topic.

    Remember: If you can't explain it simply, you don't understand it well enough. Focus on clarity over complexity.
    </instructions>

    {f"Additional context from student materials: {materials_context}" if materials_context else ""}
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=800
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        return f"Error generating explanation: {str(e)}"