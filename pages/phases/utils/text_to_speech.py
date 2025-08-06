"""
Text-to-Speech Utility using OpenAI's TTS API

Provides functionality to convert agent responses to speech and display 
play buttons in the UI for audio playback.
"""

import streamlit as st
import base64
import io
import tempfile
import os
from typing import Optional
from openai import OpenAI

from .ai_functions import add_token_usage


def generate_speech(client: OpenAI, text: str, voice: str = "alloy") -> Optional[bytes]:
    """
    Generate speech audio from text using OpenAI's TTS API.
    
    Args:
        client: OpenAI client instance
        text: Text to convert to speech
        voice: Voice to use (alloy, echo, fable, onyx, nova, shimmer)
        
    Returns:
        Audio bytes if successful, None if failed
    """
    try:
        # Clean text for better speech output
        clean_text = _clean_text_for_speech(text)
        
        # Generate speech using OpenAI TTS
        response = client.audio.speech.create(
            model="tts-1",
            voice=voice,
            input=clean_text,
            response_format="mp3"
        )
        
        # Track usage (TTS doesn't return usage info, so we estimate)
        # Approximate: 1000 characters = ~1 request unit
        estimated_usage = len(clean_text) / 1000.0
        if hasattr(st.session_state, 'total_tokens'):
            st.session_state.total_tokens += estimated_usage
        
        return response.content
        
    except Exception as e:
        st.error(f"Failed to generate speech: {str(e)}")
        return None


def _clean_text_for_speech(text: str) -> str:
    """Clean text to make it more suitable for speech synthesis."""
    import re
    
    # Remove markdown formatting
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Bold
    text = re.sub(r'\*(.*?)\*', r'\1', text)      # Italic
    text = re.sub(r'`(.*?)`', r'\1', text)        # Code
    text = re.sub(r'#{1,6}\s*', '', text)         # Headers
    text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)  # Links
    
    # Remove emojis and special characters that don't speak well
    text = re.sub(r'[🎯🧠📊📈📍💬🎓⚙️✅❌]', '', text)
    
    # Replace bullet points with spoken equivalents
    text = re.sub(r'^\s*[•\-\*]\s*', 'Point: ', text, flags=re.MULTILINE)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Limit length for TTS (OpenAI has a 4096 character limit)
    if len(text) > 4000:
        text = text[:4000] + "..."
    
    return text


def render_audio_player(audio_bytes: bytes, key: str) -> None:
    """
    Render an audio player in Streamlit.
    
    Args:
        audio_bytes: Audio data as bytes
        key: Unique key for the audio player widget
    """
    try:
        # Convert bytes to base64 for HTML audio element
        audio_b64 = base64.b64encode(audio_bytes).decode()
        
        # Create HTML audio player with custom styling
        audio_html = f"""
        <div style="margin: 10px 0;">
            <audio controls style="width: 100%; max-width: 300px; height: 30px;">
                <source src="data:audio/mp3;base64,{audio_b64}" type="audio/mp3">
                Your browser does not support the audio element.
            </audio>
        </div>
        """
        
        st.markdown(audio_html, unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"Failed to render audio player: {str(e)}")


def add_tts_to_response(response_text: str, client: OpenAI, unique_key: str, voice: str = "alloy") -> None:
    """
    Add text-to-speech functionality to an agent response.
    
    Args:
        response_text: The agent's text response
        client: OpenAI client instance
        unique_key: Unique identifier for this response
        voice: TTS voice to use
    """
    # Create a container for the TTS controls
    tts_container = st.container()
    
    with tts_container:
        col1, col2, col3 = st.columns([1, 2, 4])
        
        with col1:
            # Play button
            if st.button("🔊 Play", key=f"play_{unique_key}", help="Listen to this response"):
                # Generate speech
                with st.spinner("Generating audio..."):
                    audio_bytes = generate_speech(client, response_text, voice)
                
                if audio_bytes:
                    # Store audio in session state for playback
                    st.session_state[f"audio_{unique_key}"] = audio_bytes
                    st.rerun()
        
        with col2:
            # Voice selection (optional)
            if st.session_state.get('show_voice_options', False):
                voices = ["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
                selected_voice = st.selectbox(
                    "Voice", 
                    voices, 
                    index=voices.index(voice),
                    key=f"voice_{unique_key}"
                )
        
        # Show audio player if audio is available
        if f"audio_{unique_key}" in st.session_state:
            with col3:
                render_audio_player(st.session_state[f"audio_{unique_key}"], unique_key)


def add_simple_tts_button(response_text: str, client: OpenAI, unique_key: str) -> None:
    """
    Add a simple play button for text-to-speech without extra controls.
    
    Args:
        response_text: The agent's text response  
        client: OpenAI client instance
        unique_key: Unique identifier for this response
    """
    # Check if audio is already generated
    audio_key = f"audio_{unique_key}"
    
    if audio_key not in st.session_state:
        # Show play button to generate audio
        if st.button("🔊", key=f"tts_{unique_key}", help="Listen to this response"):
            with st.spinner("Generating audio..."):
                audio_bytes = generate_speech(client, response_text, "alloy")
            
            if audio_bytes:
                st.session_state[audio_key] = audio_bytes
                st.rerun()
    else:
        # Show audio player
        render_audio_player(st.session_state[audio_key], unique_key)


def get_voice_settings() -> dict:
    """Get current voice settings from session state or defaults."""
    return {
        "voice": st.session_state.get('tts_voice', 'alloy'),
        "enabled": st.session_state.get('tts_enabled', True),
        "auto_generate": st.session_state.get('tts_auto_generate', False)
    }


def render_tts_settings():
    """Render TTS settings in sidebar."""
    st.sidebar.markdown("### 🔊 Text-to-Speech Settings")
    
    # Enable/disable TTS
    tts_enabled = st.sidebar.checkbox(
        "Enable Text-to-Speech", 
        value=st.session_state.get('tts_enabled', True),
        key='tts_enabled'
    )
    
    if tts_enabled:
        # Voice selection
        voices = {
            "alloy": "Alloy (Neutral)",
            "echo": "Echo (Male)", 
            "fable": "Fable (British Male)",
            "onyx": "Onyx (Deep Male)",
            "nova": "Nova (Female)",
            "shimmer": "Shimmer (Soft Female)"
        }
        
        selected_voice = st.sidebar.selectbox(
            "Voice",
            options=list(voices.keys()),
            format_func=lambda x: voices[x],
            index=0,
            key='tts_voice'
        )
        
        # Auto-generate option
        auto_generate = st.sidebar.checkbox(
            "Auto-generate audio", 
            value=st.session_state.get('tts_auto_generate', False),
            help="Automatically generate audio for new responses",
            key='tts_auto_generate'
        )
        
        # Show voice options in main UI
        show_voice_options = st.sidebar.checkbox(
            "Show voice options in chat",
            value=st.session_state.get('show_voice_options', False),
            key='show_voice_options'
        )


def auto_generate_tts_if_enabled(response_text: str, client: OpenAI, unique_key: str) -> None:
    """
    Automatically generate TTS if auto-generation is enabled.
    
    Args:
        response_text: The agent's text response
        client: OpenAI client instance  
        unique_key: Unique identifier for this response
    """
    settings = get_voice_settings()
    
    if settings['enabled'] and settings['auto_generate']:
        audio_key = f"audio_{unique_key}"
        
        if audio_key not in st.session_state:
            # Generate audio in background
            audio_bytes = generate_speech(client, response_text, settings['voice'])
            
            if audio_bytes:
                st.session_state[audio_key] = audio_bytes