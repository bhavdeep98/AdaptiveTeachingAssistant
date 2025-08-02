import logging
import os
from datetime import datetime

def setup_logging():
    """Setup logging configuration for the learning system."""
    
    # Create logs directory if it doesn't exist
    if not os.path.exists('logs'):
        os.makedirs('logs')
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/learning_system.log'),
            logging.StreamHandler()  # Also log to console
        ]
    )
    
    # Create logger for learning system
    logger = logging.getLogger('learning_system')
    logger.setLevel(logging.INFO)
    
    return logger

def get_phase_logger(phase_name: str):
    """Get a logger for a specific learning phase."""
    return logging.getLogger(f'learning_system.{phase_name}') 