import streamlit as st
import bcrypt
import sqlite3
import os
from datetime import datetime, timedelta
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import numpy as np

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

        # Create policy events table for per-user/subject/topic policy persistence
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS policy_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                category TEXT NOT NULL,
                arm_index INTEGER NOT NULL,
                decision_name TEXT,
                cost REAL,
                learning_score REAL,
                time_spent REAL,
                reward REAL,
                context_json TEXT,        -- JSON-encoded dict of ContextVector fields
                conversation_context TEXT, -- JSON-encoded conversation context for analysis
                decision_reasoning TEXT,  -- Explanation of why this decision was made
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')

        # Create algorithm state table for persisting bandit algorithm parameters
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS algorithm_state (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                category TEXT NOT NULL,
                algorithm_type TEXT NOT NULL,
                arm_count INTEGER NOT NULL,
                feature_dimension INTEGER NOT NULL,
                A_matrices_json TEXT,     -- JSON-encoded list of A matrices for each arm
                b_vectors_json TEXT,      -- JSON-encoded list of b vectors for each arm
                arm_pulls_json TEXT,      -- JSON-encoded list of pull counts for each arm
                arm_rewards_json TEXT,    -- JSON-encoded list of total rewards for each arm
                algorithm_params_json TEXT, -- JSON-encoded algorithm-specific parameters
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, subject, topic, category),
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')

        # Create conversation context table for detailed analysis
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversation_context (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                session_id TEXT NOT NULL,
                message_index INTEGER NOT NULL,
                student_input TEXT,
                ai_response TEXT,
                context_vector_json TEXT, -- JSON-encoded context vector at this point
                decision_metadata_json TEXT, -- JSON-encoded decision details
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')

        # Helpful index for warm starts
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_policy_events_lookup
            ON policy_events (user_id, subject, topic, category, created_at)
        ''')

        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_algorithm_state_lookup
            ON algorithm_state (user_id, subject, topic, category)
        ''')

        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_conversation_context_lookup
            ON conversation_context (user_id, subject, topic, session_id, message_index)
        ''')

        # Subtopic progress tracking (per user/subject/topic/subtopic)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS subtopic_progress (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                subject TEXT NOT NULL,
                topic TEXT NOT NULL,
                subtopic TEXT NOT NULL,
                time_spent REAL DEFAULT 0.0,        -- minutes
                interactions INTEGER DEFAULT 0,
                knowledge_score REAL DEFAULT 0.0,   -- 0-100
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(user_id, subject, topic, subtopic),
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_subtopic_lookup
            ON subtopic_progress (user_id, subject, topic, last_updated)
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

    # =============================
    # Policy Persistence (New)
    # =============================
    def save_policy_event(self,
                          username: str,
                          subject: str,
                          topic: str,
                          category: str,
                          arm_index: int,
                          decision_name: str = None,
                          cost: float = None,
                          learning_score: float = None,
                          time_spent: float = None,
                          reward: float = None,
                          context_fields: dict = None,
                          conversation_context: dict = None,
                          decision_reasoning: str = None) -> bool:
        """Persist a single policy feedback event for warm-starting future sessions."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Resolve user id
            cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
            user = cursor.fetchone()
            if not user:
                conn.close()
                return False

            cursor.execute('''
                INSERT INTO policy_events (
                    user_id, subject, topic, category, arm_index, decision_name, cost,
                    learning_score, time_spent, reward, context_json, conversation_context, decision_reasoning
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                user[0], subject, topic, category, arm_index, decision_name, cost,
                learning_score, time_spent, reward,
                json.dumps(context_fields or {}),
                json.dumps(conversation_context or {}),
                decision_reasoning
            ))

            conn.commit()
            conn.close()
            return True
        except Exception as e:
            st.error(f"Error saving policy event: {e}")
            return False

    def load_policy_events(self,
                           username: str,
                           subject: str,
                           topic: str,
                           category: str,
                           limit: int = 500):
        """Load historical policy events for warm starting a decision engine."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
            user = cursor.fetchone()
            if not user:
                conn.close()
                return []

            cursor.execute('''
                SELECT arm_index, decision_name, cost, learning_score, time_spent, reward, context_json, created_at
                FROM policy_events
                WHERE user_id = ? AND subject = ? AND topic = ? AND category = ?
                ORDER BY created_at ASC
                LIMIT ?
            ''', (user[0], subject, topic, category, limit))

            rows = cursor.fetchall()
            conn.close()

            events = []
            for row in rows:
                arm_index, decision_name, cost, learning_score, time_spent, reward, context_json, created_at = row
                try:
                    context_fields = json.loads(context_json) if context_json else {}
                except Exception:
                    context_fields = {}
                events.append({
                    'arm_index': arm_index,
                    'decision_name': decision_name,
                    'cost': cost,
                    'learning_score': learning_score,
                    'time_spent': time_spent,
                    'reward': reward,
                    'context_fields': context_fields,
                    'created_at': created_at,
                })
            return events
        except Exception as e:
            st.error(f"Error loading policy events: {e}")
            return []

    # =============================
    # Subtopic Progress (New)
    # =============================
    def upsert_subtopic_progress(self,
                                 username: str,
                                 subject: str,
                                 topic: str,
                                 subtopic: str,
                                 add_time_minutes: float = 0.0,
                                 add_interactions: int = 0,
                                 knowledge_score: float | None = None) -> bool:
        """Incrementally update progress for a subtopic. Creates row if missing."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
            user = cursor.fetchone()
            if not user:
                conn.close()
                return False

            # Ensure row exists
            cursor.execute('''
                INSERT OR IGNORE INTO subtopic_progress (user_id, subject, topic, subtopic)
                VALUES (?, ?, ?, ?)
            ''', (user[0], subject, topic, subtopic))

            # Build dynamic update
            if knowledge_score is None:
                cursor.execute('''
                    UPDATE subtopic_progress
                    SET time_spent = time_spent + ?,
                        interactions = interactions + ?,
                        last_updated = CURRENT_TIMESTAMP
                    WHERE user_id = ? AND subject = ? AND topic = ? AND subtopic = ?
                ''', (max(add_time_minutes, 0.0), max(add_interactions, 0), user[0], subject, topic, subtopic))
            else:
                # Clamp knowledge_score to [0, 100]
                ks = max(0.0, min(100.0, float(knowledge_score)))
                cursor.execute('''
                    UPDATE subtopic_progress
                    SET time_spent = time_spent + ?,
                        interactions = interactions + ?,
                        knowledge_score = ?,
                        last_updated = CURRENT_TIMESTAMP
                    WHERE user_id = ? AND subject = ? AND topic = ? AND subtopic = ?
                ''', (max(add_time_minutes, 0.0), max(add_interactions, 0), ks, user[0], subject, topic, subtopic))

            conn.commit()
            conn.close()
            return True
        except Exception as e:
            st.error(f"Error updating subtopic progress: {e}")
            return False

    def get_subtopic_progress(self,
                               username: str,
                               subject: str,
                               topic: str):
        """Return a dict of subtopic -> {time_spent, interactions, knowledge_score, last_updated}"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
            user = cursor.fetchone()
            if not user:
                conn.close()
                return {}

            cursor.execute('''
                SELECT subtopic, time_spent, interactions, knowledge_score, last_updated
                FROM subtopic_progress
                WHERE user_id = ? AND subject = ? AND topic = ?
                ORDER BY last_updated DESC
            ''', (user[0], subject, topic))
            rows = cursor.fetchall()
            conn.close()

            result = {}
            for subtopic, time_spent, interactions, ks, last_updated in rows:
                result[subtopic] = {
                    'time_spent': float(time_spent or 0.0),
                    'interactions': int(interactions or 0),
                    'knowledge_score': float(ks or 0.0),
                    'last_updated': last_updated
                }
            return result
        except Exception as e:
            st.error(f"Error fetching subtopic progress: {e}")
            return {}

    def save_algorithm_state(self,
                            username: str,
                            subject: str,
                            topic: str,
                            category: str,
                            algorithm_type: str,
                            arm_count: int,
                            feature_dimension: int,
                            A_matrices: list,
                            b_vectors: list,
                            arm_pulls: list = None,
                            arm_rewards: list = None,
                            algorithm_params: dict = None) -> bool:
        """Save the complete algorithm state for persistence across sessions."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Resolve user id
            cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
            user = cursor.fetchone()
            if not user:
                conn.close()
                return False

            # Convert numpy arrays to lists for JSON serialization
            A_matrices_list = [matrix.tolist() if hasattr(matrix, 'tolist') else matrix for matrix in A_matrices]
            b_vectors_list = [vector.tolist() if hasattr(vector, 'tolist') else vector for vector in b_vectors]

            cursor.execute('''
                INSERT OR REPLACE INTO algorithm_state (
                    user_id, subject, topic, category, algorithm_type, arm_count, feature_dimension,
                    A_matrices_json, b_vectors_json, arm_pulls_json, arm_rewards_json, algorithm_params_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                user[0], subject, topic, category, algorithm_type, arm_count, feature_dimension,
                json.dumps(A_matrices_list),
                json.dumps(b_vectors_list),
                json.dumps(arm_pulls or []),
                json.dumps(arm_rewards or []),
                json.dumps(algorithm_params or {})
            ))

            conn.commit()
            conn.close()
            return True
        except Exception as e:
            st.error(f"Error saving algorithm state: {e}")
            return False

    def load_algorithm_state(self,
                            username: str,
                            subject: str,
                            topic: str,
                            category: str) -> dict:
        """Load the complete algorithm state for warm-starting."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Resolve user id
            cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
            user = cursor.fetchone()
            if not user:
                conn.close()
                return None

            cursor.execute('''
                SELECT algorithm_type, arm_count, feature_dimension, A_matrices_json, 
                       b_vectors_json, arm_pulls_json, arm_rewards_json, algorithm_params_json
                FROM algorithm_state
                WHERE user_id = ? AND subject = ? AND topic = ? AND category = ?
            ''', (user[0], subject, topic, category))

            row = cursor.fetchone()
            conn.close()

            if not row:
                return None

            algorithm_type, arm_count, feature_dimension, A_matrices_json, b_vectors_json, arm_pulls_json, arm_rewards_json, algorithm_params_json = row

            # Parse JSON data
            A_matrices = [np.array(matrix) for matrix in json.loads(A_matrices_json)]
            b_vectors = [np.array(vector) for vector in json.loads(b_vectors_json)]
            arm_pulls = json.loads(arm_pulls_json)
            arm_rewards = json.loads(arm_rewards_json)
            algorithm_params = json.loads(algorithm_params_json)

            return {
                'algorithm_type': algorithm_type,
                'arm_count': arm_count,
                'feature_dimension': feature_dimension,
                'A_matrices': A_matrices,
                'b_vectors': b_vectors,
                'arm_pulls': arm_pulls,
                'arm_rewards': arm_rewards,
                'algorithm_params': algorithm_params
            }
        except Exception as e:
            st.error(f"Error loading algorithm state: {e}")
            return None

    def save_conversation_context(self,
                                 username: str,
                                 subject: str,
                                 topic: str,
                                 session_id: str,
                                 message_index: int,
                                 student_input: str,
                                 ai_response: str,
                                 context_vector: dict,
                                 decision_metadata: dict) -> bool:
        """Save conversation context for detailed analysis."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Resolve user id
            cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
            user = cursor.fetchone()
            if not user:
                conn.close()
                return False

            cursor.execute('''
                INSERT INTO conversation_context (
                    user_id, subject, topic, session_id, message_index, student_input, 
                    ai_response, context_vector_json, decision_metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                user[0], subject, topic, session_id, message_index, student_input,
                ai_response, json.dumps(context_vector), json.dumps(decision_metadata)
            ))

            conn.commit()
            conn.close()
            return True
        except Exception as e:
            st.error(f"Error saving conversation context: {e}")
            return False

    def load_conversation_context(self,
                                 username: str,
                                 subject: str,
                                 topic: str,
                                 session_id: str = None,
                                 limit: int = 50) -> list:
        """Load conversation context for analysis."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Resolve user id
            cursor.execute('SELECT id FROM users WHERE username = ?', (username,))
            user = cursor.fetchone()
            if not user:
                conn.close()
                return []

            if session_id:
                cursor.execute('''
                    SELECT session_id, message_index, student_input, ai_response, 
                           context_vector_json, decision_metadata_json, timestamp
                    FROM conversation_context
                    WHERE user_id = ? AND subject = ? AND topic = ? AND session_id = ?
                    ORDER BY message_index ASC
                    LIMIT ?
                ''', (user[0], subject, topic, session_id, limit))
            else:
                cursor.execute('''
                    SELECT session_id, message_index, student_input, ai_response, 
                           context_vector_json, decision_metadata_json, timestamp
                    FROM conversation_context
                    WHERE user_id = ? AND subject = ? AND topic = ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                ''', (user[0], subject, topic, limit))

            rows = cursor.fetchall()
            conn.close()

            contexts = []
            for row in rows:
                session_id, message_index, student_input, ai_response, context_vector_json, decision_metadata_json, timestamp = row
                try:
                    context_vector = json.loads(context_vector_json) if context_vector_json else {}
                    decision_metadata = json.loads(decision_metadata_json) if decision_metadata_json else {}
                except Exception:
                    context_vector = {}
                    decision_metadata = {}

                contexts.append({
                    'session_id': session_id,
                    'message_index': message_index,
                    'student_input': student_input,
                    'ai_response': ai_response,
                    'context_vector': context_vector,
                    'decision_metadata': decision_metadata,
                    'timestamp': timestamp
                })

            return contexts
        except Exception as e:
            st.error(f"Error loading conversation context: {e}")
            return []