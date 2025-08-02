import streamlit as st
import bcrypt
import sqlite3
import os
from datetime import datetime, timedelta
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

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