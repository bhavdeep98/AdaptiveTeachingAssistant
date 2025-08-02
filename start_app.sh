#!/bin/bash

# Startup script for Adaptive Learning Assistant

echo "🎓 Starting Adaptive Learning Assistant..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies if needed
echo "Installing dependencies..."
pip install -r requirements.txt

# Start the application
echo "Starting Streamlit app..."
echo "The app will be available at: http://localhost:8501"
echo "Press Ctrl+C to stop the application"
echo ""

streamlit run app.py --server.port 8502 