import streamlit as st
import yaml
import bcrypt
import sqlite3
import os
from datetime import datetime, timedelta
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Initialize session state
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'username' not in st.session_state:
    st.session_state.username = None
if 'user_data' not in st.session_state:
    st.session_state.user_data = {}

# Import UserDatabase from shared module
try:
    from shared_database import UserDatabase
except ImportError:
    # Fallback if shared_database is not available
    class UserDatabase:
        def __init__(self, db_path="users.db"):
            self.db_path = db_path
            self.init_database()
        
        def init_database(self):
            """Initialize the database with users table"""
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create users table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    email TEXT,
                    full_name TEXT,
                    grade_level INTEGER DEFAULT 10,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    last_login TIMESTAMP,
                    total_sessions INTEGER DEFAULT 0,
                    total_concepts_studied INTEGER DEFAULT 0,
                    average_score REAL DEFAULT 0.0
                )
            ''')
            
            # Create learning progress table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS learning_progress (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    concept TEXT NOT NULL,
                    score REAL NOT NULL,
                    session_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    time_spent INTEGER DEFAULT 0,
                    FOREIGN KEY (user_id) REFERENCES users (id)
                )
            ''')
            
            conn.commit()
            conn.close()
        
        def hash_password(self, password):
            """Hash a password using bcrypt"""
            return bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
        
        def verify_password(self, password, hashed):
            """Verify a password against its hash"""
            return bcrypt.checkpw(password.encode('utf-8'), hashed.encode('utf-8'))
        
        def register_user(self, username, password, email, full_name, grade_level=10):
            """Register a new user"""
            try:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                password_hash = self.hash_password(password)
                
                cursor.execute('''
                    INSERT INTO users (username, password_hash, email, full_name, grade_level)
                    VALUES (?, ?, ?, ?, ?)
                ''', (username, password_hash, email, full_name, grade_level))
                
                conn.commit()
                conn.close()
                return True
            except sqlite3.IntegrityError:
                return False  # Username already exists
            except Exception as e:
                st.error(f"Registration error: {e}")
                return False
        
        def authenticate_user(self, username, password):
            """Authenticate a user"""
            try:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                cursor.execute('SELECT * FROM users WHERE username = ?', (username,))
                user = cursor.fetchone()
                
                conn.close()
                
                if user and self.verify_password(password, user[2]):
                    # Update last login
                    conn = sqlite3.connect(self.db_path)
                    cursor = conn.cursor()
                    cursor.execute('UPDATE users SET last_login = CURRENT_TIMESTAMP WHERE username = ?', (username,))
                    conn.commit()
                    conn.close()
                    return True
                return False
            except Exception as e:
                st.error(f"Authentication error: {e}")
                return False
        
        def get_user_data(self, username):
            """Get user data and learning progress"""
            try:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                # Get user info
                cursor.execute('SELECT * FROM users WHERE username = ?', (username,))
                user_info = cursor.fetchone()
                
                if not user_info:
                    conn.close()
                    return None, []
                
                # Get learning progress
                cursor.execute('''
                    SELECT concept, score, session_date, time_spent 
                    FROM learning_progress 
                    WHERE user_id = ? 
                    ORDER BY session_date DESC
                ''', (user_info[0],))
                progress = cursor.fetchall()
                
                conn.close()
                return user_info, progress
            except Exception as e:
                st.error(f"Error fetching user data: {e}")
                return None, []
        
        def save_learning_progress(self, username, concept, score, time_spent=0):
            """Save learning progress for a user"""
            try:
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                # Get user ID
                cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
                user = cursor.fetchone()
                
                if user:
                    cursor.execute('''
                        INSERT INTO learning_progress (user_id, concept, score, time_spent)
                        VALUES (?, ?, ?, ?)
                    ''', (user[0], concept, score, time_spent))
                    
                    # Update user stats
                    cursor.execute('''
                        UPDATE users 
                        SET total_sessions = total_sessions + 1,
                            total_concepts_studied = total_concepts_studied + 1
                        WHERE id = ?
                    ''', (user[0],))
                    
                    conn.commit()
                    conn.close()
                    return True
                return False
            except Exception as e:
                st.error(f"Error saving progress: {e}")
                return False

def login_page():
    """Main login page"""
    st.set_page_config(page_title="Adaptive Learning Assistant - Login", layout="wide")
    
    # Initialize database
    db = UserDatabase()
    
    st.title("🎓 Adaptive Learning Assistant")
    st.markdown("---")
    
    # Create tabs for login and registration
    tab1, tab2 = st.tabs(["🔐 Login", "📝 Register"])
    
    with tab1:
        st.header("Welcome Back!")
        st.markdown("Sign in to continue your learning journey.")
        
        with st.form("login_form"):
            username = st.text_input("Username", key="login_username")
            password = st.text_input("Password", type="password", key="login_password")
            submit_button = st.form_submit_button("Login")
            
            if submit_button:
                if username and password:
                    user = db.authenticate_user(username, password)
                    if user:
                        st.session_state.authenticated = True
                        st.session_state.username = username
                        st.session_state.user_data = db.get_user_data(username)
                        st.success("Login successful! Redirecting to dashboard...")
                        st.rerun()
                    else:
                        st.error("Invalid username or password.")
                else:
                    st.error("Please fill in all fields.")
    
    with tab2:
        st.header("Create Your Account")
        st.markdown("Join our adaptive learning community!")
        
        with st.form("register_form"):
            new_username = st.text_input("Username", key="register_username")
            new_password = st.text_input("Password", type="password", key="register_password")
            confirm_password = st.text_input("Confirm Password", type="password", key="confirm_password")
            email = st.text_input("Email", key="register_email")
            full_name = st.text_input("Full Name", key="register_full_name")
            grade_level = st.selectbox("Grade Level", range(1, 13), index=9, key="register_grade")
            
            register_button = st.form_submit_button("Register")
            
            if register_button:
                if not all([new_username, new_password, confirm_password, email, full_name]):
                    st.error("Please fill in all fields.")
                elif new_password != confirm_password:
                    st.error("Passwords do not match.")
                elif len(new_password) < 6:
                    st.error("Password must be at least 6 characters long.")
                else:
                    success = db.register_user(new_username, new_password, email, full_name, grade_level + 1)
                    if success:
                        st.success("Registration successful! You can now login.")
                    else:
                        st.error("Username already exists. Please choose a different username.")

def dashboard():
    """User dashboard with learning analytics"""
    st.set_page_config(page_title="Dashboard - Adaptive Learning Assistant", layout="wide")
    
    if not st.session_state.authenticated:
        st.warning("Please login to access the dashboard.")
        st.stop()
    
    db = UserDatabase()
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
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🚀 Start Learning", use_container_width=True):
            st.switch_page("pages/learning_system.py")
    
    with col2:
        if st.button("📚 View Progress", use_container_width=True):
            st.info("You're already viewing your progress!")
    
    with col3:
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