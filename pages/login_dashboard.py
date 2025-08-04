import streamlit as st
import os
from datetime import datetime, timedelta
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Hardcoded credentials
HARDCODED_USERNAME = "BhavdeepSingh"
HARDCODED_PASSWORD = "bekjyg-toqfuF-vitba6"

# Initialize session state
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'username' not in st.session_state:
    st.session_state.username = None
if 'user_data' not in st.session_state:
    st.session_state.user_data = {}
if 'learning_progress' not in st.session_state:
    st.session_state.learning_progress = []

class SimpleAuth:
    """Simplified authentication system with hardcoded credentials"""
    
    def authenticate_user(self, username, password):
        """Authenticate against hardcoded credentials"""
        # Strip whitespace from inputs to handle any accidental spaces
        username = username.strip() if username else ""
        password = password.strip() if password else ""
        
        return username == HARDCODED_USERNAME and password == HARDCODED_PASSWORD
    
    def get_user_data(self, username):
        """Get hardcoded user data and learning progress from session state"""
        if username == HARDCODED_USERNAME:
            # Create mock user info tuple to match expected format
            user_info = (
                1,  # id
                HARDCODED_USERNAME,  # username
                "",  # password_hash (not needed)
                "bhavdeep@example.com",  # email
                "Bhavdeep Singh",  # full_name
                12,  # grade_level
                "2024-01-01 00:00:00",  # created_at
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),  # last_login
                len(st.session_state.learning_progress),  # total_sessions
                len(set([p[0] for p in st.session_state.learning_progress])),  # unique concepts studied
                sum([p[1] for p in st.session_state.learning_progress]) / len(st.session_state.learning_progress) if st.session_state.learning_progress else 0.0  # average_score
            )
            return user_info, st.session_state.learning_progress
        return None, []
    
    def save_learning_progress(self, username, concept, score, time_spent=0):
        """Save learning progress to session state"""
        if username == HARDCODED_USERNAME:
            progress_entry = (concept, score, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), time_spent)
            st.session_state.learning_progress.append(progress_entry)
            return True
        return False

def login_page():
    """Simplified login page with hardcoded credentials"""
    st.set_page_config(page_title="Adaptive Learning Assistant - Login", layout="wide")
    
    # Initialize simple auth
    auth = SimpleAuth()
    
    st.title("🎓 Adaptive Learning Assistant")
    st.markdown("---")
    
    st.header("Welcome!")
    st.markdown("Sign in to access your personalized learning dashboard.")
    
    with st.form("login_form"):
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        submit_button = st.form_submit_button("Login")
        
        if submit_button:
            if username and password:
                if auth.authenticate_user(username, password):
                    st.session_state.authenticated = True
                    st.session_state.username = username
                    st.session_state.user_data = auth.get_user_data(username)
                    st.success("Login successful! Redirecting to dashboard...")
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
            else:
                st.error("Please fill in all fields.")
    


def dashboard():
    """User dashboard with learning analytics"""
    st.set_page_config(page_title="Dashboard - Adaptive Learning Assistant", layout="wide")
    
    if not st.session_state.authenticated:
        st.warning("Please login to access the dashboard.")
        st.stop()
    
    auth = SimpleAuth()
    user_data = st.session_state.user_data
    
    if not user_data:
        st.error("Unable to load user data.")
        st.stop()
    
    # user_data is a tuple (user_info, progress)
    user_info, progress = user_data
    
    # Header
    col1, col2, col3 = st.columns([2, 1, 1])
    
    with col1:
        st.title(f"Welcome back, {user_info[4] or user_info[1]}! 👋")
        st.markdown(f"**Grade Level:** {user_info[5]} | **Member since:** {user_info[6][:10]}")
    
    with col2:
        st.metric("Total Sessions", user_info[8])
        st.metric("Concepts Studied", user_info[9])
    
    with col3:
        st.metric("Average Score", f"{user_info[10]:.1f}%")
        if user_info[7]:
            last_login = datetime.fromisoformat(user_info[7].replace('Z', '+00:00'))
            st.metric("Last Login", last_login.strftime("%m/%d"))
    
    st.markdown("---")
    
    # Learning Analytics
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📊 Learning Progress")
        
        if progress:
            # Convert progress to DataFrame
            df = pd.DataFrame(progress, columns=['concept', 'score', 'session_date', 'time_spent'])
            df['session_date'] = pd.to_datetime(df['session_date'])
            
            # Recent progress chart
            fig = px.line(df.tail(10), x='session_date', y='score', 
                         title="Recent Learning Scores",
                         labels={'score': 'Score (%)', 'session_date': 'Date'})
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Concept performance
            concept_avg = df.groupby('concept')['score'].mean().reset_index()
            fig2 = px.bar(concept_avg, x='concept', y='score',
                          title="Performance by Concept",
                          labels={'score': 'Average Score (%)', 'concept': 'Concept'})
            fig2.update_layout(height=400)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("No learning progress yet. Start studying to see your analytics!")
    
    with col2:
        st.subheader("🎯 Quick Stats")
        
        if progress:
            recent_scores = [p[1] for p in progress[:5]]
            avg_recent = sum(recent_scores) / len(recent_scores) if recent_scores else 0
            
            st.metric("Recent Average", f"{avg_recent:.1f}%")
            st.metric("Best Score", f"{max([p[1] for p in progress]):.1f}%")
            st.metric("Total Study Time", f"{sum([p[3] for p in progress])} min")
            
            # Progress trend
            if len(progress) >= 2:
                recent_trend = recent_scores[0] - recent_scores[-1]
                trend_emoji = "📈" if recent_trend > 0 else "📉" if recent_trend < 0 else "➡️"
                st.metric("Progress Trend", f"{trend_emoji} {abs(recent_trend):.1f}%")
        else:
            st.info("Complete your first lesson to see stats!")
    
    # User Profile Section
    st.markdown("---")
    st.subheader("👤 Profile Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write(f"**Username:** {user_info[1]}")
        st.write(f"**Email:** {user_info[3]}")
        st.write(f"**Full Name:** {user_info[4]}")
    
    with col2:
        st.write(f"**Grade Level:** {user_info[5]}")
        st.write(f"**Account Created:** {user_info[6][:10]}")
        if user_info[7]:
            last_login = datetime.fromisoformat(user_info[7].replace('Z', '+00:00'))
            st.write(f"**Last Login:** {last_login.strftime('%Y-%m-%d %H:%M')}")
    
    # Action Buttons
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🚀 Start Learning", use_container_width=True):
            st.switch_page("pages/learning_system.py")
    
    with col2:
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.username = None
            st.session_state.user_data = {}
            st.success("Logged out successfully!")
            st.rerun()

def main():
    """Main application entry point"""
    if st.session_state.authenticated:
        dashboard()
    else:
        login_page()

if __name__ == "__main__":
    main() 