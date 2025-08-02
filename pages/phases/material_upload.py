"""
Material Upload Module
Handles file uploads and material processing for learning sessions.
"""

import streamlit as st
from typing import List, Optional
from pages.utils.logging_config import get_phase_logger

def handle_material_upload() -> Optional[List]:
    """
    Handle material upload functionality.
    
    Returns:
        Optional[List]: List of uploaded files or None if no files uploaded
    """
    logger = get_phase_logger('material_upload')
    logger.info("Handling material upload")
    
    try:
        st.subheader("Upload Learning Materials")
        st.info("Upload PDFs, text files, or images to provide context for your learning session.")
        
        uploaded_files = st.file_uploader(
            "Choose files to upload",
            type=['pdf', 'txt', 'docx', 'png', 'jpg', 'jpeg'],
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT, DOCX, PNG, JPG"
        )
        
        if uploaded_files:
            logger.info(f"User uploaded {len(uploaded_files)} file(s)")
            st.success(f"✅ Uploaded {len(uploaded_files)} file(s)")
            
            # Display uploaded files
            for i, file in enumerate(uploaded_files):
                st.write(f"📄 {file.name} ({file.size} bytes)")
                logger.info(f"Uploaded file: {file.name} ({file.size} bytes)")
            
            return uploaded_files
        else:
            logger.info("No files uploaded")
            return None
            
    except Exception as e:
        logger.error(f"Error in material upload: {e}")
        st.error(f"Error uploading files: {e}")
        return None

def get_supported_file_types() -> List[str]:
    """
    Get list of supported file types for upload.
    
    Returns:
        List[str]: List of supported file extensions
    """
    return ['pdf', 'txt', 'docx', 'png', 'jpg', 'jpeg']

def validate_file_type(filename: str) -> bool:
    """
    Validate if a file type is supported.
    
    Args:
        filename (str): Name of the file to validate
        
    Returns:
        bool: True if file type is supported, False otherwise
    """
    supported_types = get_supported_file_types()
    file_extension = filename.split('.')[-1].lower()
    return file_extension in supported_types 