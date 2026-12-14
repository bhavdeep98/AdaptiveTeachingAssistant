# learning_phase_3_0.py
# Computer Science Learning Phase 3.0: Limited interactions, contextual bandits, teacher intervention

import os, math, json, time, re
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Tuple, Sequence
from enum import Enum

import streamlit as st
import numpy as np
import requests

# Import decision engine (same as assessment phase)
from decision_engine import DecisionEngine, DecisionCategory, ContextVector

# Import utilities
from pages.utils.logging_config import get_phase_logger
from pages.phases.utils.ai_functions import add_token_usage, save_conversation_to_file
from pages.phases.utils.session_utils import initialize_session_variables
from pages.phases.utils.text_to_speech import add_simple_tts_button
from pages.phases.utils.topic_adherence_system import TopicAdherenceSystem

# Import database
try:
    from shared_database import UserDatabase
except ImportError:
    pass

# =============================================================================
# Computer Science Learning Configuration
# =============================================================================

@dataclass
class CSLearningConfig:
    """Configuration for Computer Science learning phase."""
    max_interactions: int = 10  # Limited number of interactions
    subject: str = "Computer Science"
    topic_category: str = "Data Structures and Algorithms"
    current_topic: str = ""
    interaction_count: int = 0
    teacher_intervention_triggered: bool = False
    session_start_time: datetime = field(default_factory=datetime.now)
    
    # Problem-solving specific
    problem_type: str = ""  # "leetcode", "concept", "implementation"
    difficulty_level: str = "medium"  # "easy", "medium", "hard"
    solution_approach: str = ""  # "brute_force", "optimized", "multiple_approaches"
    
    # Learning progress tracking
    student_level_assessed: bool = False
    current_phase: str = "assessment"  # "assessment", "discussion", "implementation", "testing"
    scaffolding_level: int = 1  # 1-5, higher means more support
    
    def to_context_vector(self) -> np.ndarray:
        """Convert config to context vector for bandit decisions."""
        return np.array([
            self.interaction_count / self.max_interactions,
            1.0 if self.student_level_assessed else 0.0,
            self.scaffolding_level / 5.0,
            1.0 if self.teacher_intervention_triggered else 0.0,
            (datetime.now() - self.session_start_time).total_seconds() / 3600.0,  # hours
        ], dtype=float)

class TeachingStrategy(Enum):
    """Teaching strategies for CS learning."""
    # Assessment strategies
    QUICK_ASSESSMENT = "quick_assessment"
    LEVEL_PROBING = "level_probing"
    CONCEPT_CHECK = "concept_check"
    
    # Discussion strategies
    PROBLEM_DECOMPOSITION = "problem_decomposition"
    APPROACH_DISCUSSION = "approach_discussion"
    ALGORITHM_EXPLANATION = "algorithm_explanation"
    
    # Implementation strategies
    CODE_SCAFFOLDING = "code_scaffolding"
    STEP_BY_STEP_CODING = "step_by_step_coding"
    DEBUGGING_GUIDANCE = "debugging_guidance"
    
    # Testing strategies
    TEST_CASE_GENERATION = "test_case_generation"
    EDGE_CASE_ANALYSIS = "edge_case_analysis"
    PERFORMANCE_ANALYSIS = "performance_analysis"

class CodeExecutor:
    """Simple code execution for CS learning."""
    
    def __init__(self):
        self.safe_globals = {
            '__builtins__': {
                'print': print,
                'len': len,
                'range': range,
                'list': list,
                'dict': dict,
                'set': set,
                'tuple': tuple,
                'str': str,
                'int': int,
                'float': float,
                'bool': bool,
                'max': max,
                'min': min,
                'sum': sum,
                'sorted': sorted,
                'reversed': reversed,
                'enumerate': enumerate,
                'zip': zip,
                'map': map,
                'filter': filter,
                'abs': abs,
                'round': round,
                'pow': pow,
                'divmod': divmod,
                'all': all,
                'any': any,
                'chr': chr,
                'ord': ord,
                'bin': bin,
                'hex': hex,
                'oct': oct,
                'isinstance': isinstance,
                'type': type,
                'id': id,
                'hash': hash,
                'repr': repr,
                'ascii': ascii,
                'format': format,
                'vars': vars,
                'dir': dir,
                'getattr': getattr,
                'setattr': setattr,
                'hasattr': hasattr,
                'delattr': delattr,
                'property': property,
                'staticmethod': staticmethod,
                'classmethod': classmethod,
                'super': super,
                'object': object,
                'Exception': Exception,
                'BaseException': BaseException,
                'TypeError': TypeError,
                'ValueError': ValueError,
                'IndexError': IndexError,
                'KeyError': KeyError,
                'AttributeError': AttributeError,
                'NameError': NameError,
                'ZeroDivisionError': ZeroDivisionError,
                'OverflowError': OverflowError,
                'MemoryError': MemoryError,
                'RecursionError': RecursionError,
                'SyntaxError': SyntaxError,
                'IndentationError': IndentationError,
                'TabError': TabError,
                'UnboundLocalError': UnboundLocalError,
                'ImportError': ImportError,
                'ModuleNotFoundError': ModuleNotFoundError,
                'FileNotFoundError': FileNotFoundError,
                'PermissionError': PermissionError,
                'TimeoutError': TimeoutError,
                'OSError': OSError,
                'EOFError': EOFError,
                'KeyboardInterrupt': KeyboardInterrupt,
                'SystemExit': SystemExit,
                'GeneratorExit': GeneratorExit,
                'StopIteration': StopIteration,
                'ArithmeticError': ArithmeticError,
                'BufferError': BufferError,
                'LookupError': LookupError,
                'AssertionError': AssertionError,
                'FloatingPointError': FloatingPointError,
                'NotImplementedError': NotImplementedError,
                'RuntimeError': RuntimeError,
                'UnicodeError': UnicodeError,
                'UnicodeDecodeError': UnicodeDecodeError,
                'UnicodeEncodeError': UnicodeEncodeError,
                'UnicodeTranslateError': UnicodeTranslateError,
                'Warning': Warning,
                'UserWarning': UserWarning,
                'DeprecationWarning': DeprecationWarning,
                'PendingDeprecationWarning': PendingDeprecationWarning,
                'SyntaxWarning': SyntaxWarning,
                'RuntimeWarning': RuntimeWarning,
                'FutureWarning': FutureWarning,
                'ImportWarning': ImportWarning,
                'UnicodeWarning': UnicodeWarning,
                'BytesWarning': BytesWarning,
                'ResourceWarning': ResourceWarning,
                'ConnectionError': ConnectionError,
                'BlockingIOError': BlockingIOError,
                'BrokenPipeError': BrokenPipeError,
                'ChildProcessError': ChildProcessError,
                'ConnectionAbortedError': ConnectionAbortedError,
                'ConnectionRefusedError': ConnectionRefusedError,
                'ConnectionResetError': ConnectionResetError,
                'FileExistsError': FileExistsError,
                'FileNotFoundError': FileNotFoundError,
                'InterruptedError': InterruptedError,
                'IsADirectoryError': IsADirectoryError,
                'NotADirectoryError': NotADirectoryError,
                'PermissionError': PermissionError,
                'ProcessLookupError': ProcessLookupError,
                'TimeoutError': TimeoutError,
                'open': open,
                'input': lambda: "test_input",  # Mock input for safety
                'raw_input': lambda: "test_input",  # Python 2 compatibility
                'exec': exec,
                'eval': eval,
                'compile': compile,
                'help': help,
                'copyright': copyright,
                'credits': credits,
                'license': license,
                'exit': exit,
                'quit': quit,
                'True': True,
                'False': False,
                'None': None,
                'Ellipsis': Ellipsis,
                'NotImplemented': NotImplemented,
                '__debug__': __debug__,
                '__doc__': __doc__,
                '__file__': __file__,
                '__name__': __name__,
                '__package__': __package__,
                '__spec__': __spec__,
                '__loader__': __loader__,
                '__cached__': __cached__,
                '__builtins__': __builtins__,
            }
        }
    
    def execute_code(self, code: str, timeout: int = 5) -> Dict[str, Any]:
        """Execute code safely with timeout."""
        import signal
        import sys
        from io import StringIO
        
        result = {
            "success": False,
            "output": "",
            "error": "",
            "execution_time": 0,
            "return_value": None
        }
        
        # Capture stdout
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        
        start_time = time.time()
        
        try:
            # Set up timeout
            def timeout_handler(signum, frame):
                raise TimeoutError("Code execution timed out")
            
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)
            
            # Execute code
            exec_globals = self.safe_globals.copy()
            exec_locals = {}
            
            exec(code, exec_globals, exec_locals)
            
            # Get output
            result["output"] = sys.stdout.getvalue()
            result["success"] = True
            
            # Try to get return value if it's a simple expression
            if code.strip().startswith('return '):
                result["return_value"] = eval(code.strip()[7:], exec_globals, exec_locals)
            
        except TimeoutError:
            result["error"] = "Code execution timed out"
        except Exception as e:
            result["error"] = str(e)
        finally:
            # Restore stdout
            sys.stdout = old_stdout
            signal.alarm(0)  # Cancel alarm
            result["execution_time"] = time.time() - start_time
        
        return result
    
    def run_test_cases(self, function_code: str, test_cases: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Run test cases against a function."""
        results = {
            "total_tests": len(test_cases),
            "passed": 0,
            "failed": 0,
            "test_results": []
        }
        
        # Execute function code to define it
        exec_result = self.execute_code(function_code)
        if not exec_result["success"]:
            return {
                "total_tests": len(test_cases),
                "passed": 0,
                "failed": len(test_cases),
                "test_results": [{"error": exec_result["error"]}] * len(test_cases)
            }
        
        # Extract function name (simple heuristic)
        lines = function_code.split('\n')
        function_name = None
        for line in lines:
            if line.strip().startswith('def '):
                function_name = line.strip().split('def ')[1].split('(')[0]
                break
        
        if not function_name:
            return {
                "total_tests": len(test_cases),
                "passed": 0,
                "failed": len(test_cases),
                "test_results": [{"error": "Could not identify function name"}] * len(test_cases)
            }
        
        # Run test cases
        for i, test_case in enumerate(test_cases):
            test_result = {"test_case": i + 1, "passed": False, "error": ""}
            
            try:
                # Create test code
                args = test_case.get("args", [])
                expected = test_case.get("expected")
                
                if isinstance(args, (list, tuple)):
                    args_str = ", ".join(repr(arg) for arg in args)
                else:
                    args_str = repr(args)
                
                test_code = f"result = {function_name}({args_str})"
                exec_result = self.execute_code(test_code)
                
                if exec_result["success"]:
                    # Get the result
                    exec_globals = self.safe_globals.copy()
                    exec_locals = {}
                    exec(test_code, exec_globals, exec_locals)
                    actual_result = exec_locals.get("result")
                    
                    # Compare with expected
                    if actual_result == expected:
                        test_result["passed"] = True
                        results["passed"] += 1
                    else:
                        test_result["error"] = f"Expected {expected}, got {actual_result}"
                        results["failed"] += 1
                else:
                    test_result["error"] = exec_result["error"]
                    results["failed"] += 1
                    
            except Exception as e:
                test_result["error"] = str(e)
                results["failed"] += 1
            
            results["test_results"].append(test_result)
        
        return results

# =============================================================================
# Main Learning Phase Function
# =============================================================================

def execute_learning_phase_3_0():
    """
    Computer Science Learning Phase 3.0 with limited interactions and teacher intervention.
    
    Returns:
        str: Next phase key or None to stay in this phase
    """
    logger = get_phase_logger('learning_3_0')
    logger.info("Entering Computer Science Learning Phase 3.0")
    
    # Initialize session variables
    if "cs_learning_config" not in st.session_state:
        st.session_state.cs_learning_config = CSLearningConfig()
    
    if "cs_decision_engine" not in st.session_state:
        # Create decision engine for CS learning using the same approach as assessment
        embed_model = st.session_state.get('embed_model')
        engine = DecisionEngine(
            embedding_model=embed_model,  # Can be None
            context_dim=11,  # Based on ContextVector dimensions (exactly 11 features)
            algorithm_type="LinUCB"
        )
        st.session_state.cs_decision_engine = engine
        logger.info("Initialized DecisionEngine for CS learning")
    
    if "cs_code_executor" not in st.session_state:
        st.session_state.cs_code_executor = CodeExecutor()
    
    if "cs_conversation" not in st.session_state:
        st.session_state.cs_conversation = []
    
    if "cs_topic_system" not in st.session_state:
        try:
            st.session_state.cs_topic_system = TopicAdherenceSystem(
                main_topic=st.session_state.get("current_concept", "Computer Science"),
                lookback_window=5,
                drift_threshold=0.6,
                steering_threshold=0.4,
                auto_steer=True
            )
        except Exception as e:
            logger.error(f"Failed to initialize CS TopicAdherenceSystem: {e}")
            st.session_state.cs_topic_system = None
    
    # Get OpenAI client
    client = st.session_state.get('openai_client')
    if not client:
        st.error("Please enter your OpenAI API key in the sidebar to continue.")
        st.stop()
    
    config = st.session_state.cs_learning_config
    concept = st.session_state.current_concept
    
    # Set current topic if not set
    if not config.current_topic:
        config.current_topic = concept
    
    st.header("💻 Computer Science Learning Phase 3.0")
    
    # Show explanation if not shown yet
    if not st.session_state.get('cs_explanation_shown', False):
        _show_cs_learning_explanation()
        return None
    
    # Show subtopic selection if not selected yet
    if not st.session_state.get('cs_subtopic_selected', False):
        _show_subtopic_selection(client, concept, logger)
        return None
    
    # Initialize AI conversation automatically when page loads
    if not st.session_state.cs_conversation:
        _initiate_ai_assessment(client, concept, logger)
    
    # Sidebar configuration
    with st.sidebar:
        st.subheader("⚙️ CS Learning Settings")
        
        # Topic selection
        st.markdown("**📚 Current Topic:**")
        st.info(f"{config.topic_category}: {config.current_topic}")
        
        # Interaction counter
        st.metric("🔄 Interactions", f"{config.interaction_count}/{config.max_interactions}")
        
        # Time tracking
        elapsed_time = datetime.now() - config.session_start_time
        st.metric("⏱️ Session Time", f"{elapsed_time.total_seconds() / 60:.1f} min")
        
        # Phase indicator
        st.markdown("**🎯 Current Phase:**")
        phase_emoji = {
            "assessment": "🔍",
            "discussion": "💬", 
            "implementation": "💻",
            "testing": "🧪"
        }
        st.info(f"{phase_emoji.get(config.current_phase, '❓')} {config.current_phase.title()}")
        
        # Teacher intervention status
        if config.teacher_intervention_triggered:
            st.warning("👨‍🏫 Teacher Intervention Active")
        else:
            st.success("🤖 AI Tutor Active")
        
        # Reset button
        if st.button("🔄 Reset Session"):
            for key in ["cs_learning_config", "cs_conversation", "cs_decision_engine", "cs_topic_system", "cs_explanation_shown", "cs_subtopic_selected"]:
                st.session_state.pop(key, None)
            st.rerun()
    
    # Check if max interactions reached
    if config.interaction_count >= config.max_interactions:
        return _handle_max_interactions_reached(client, concept, logger)
    
    # Check if teacher intervention is triggered
    if config.teacher_intervention_triggered:
        return _handle_teacher_intervention(client, concept, logger)
    
    # Render the main learning interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        _render_learning_interface(client, concept, logger)
    
    with col2:
        # Right panel with tabs for different components
        tab1, tab2, tab3, tab4 = st.tabs(["🎓 Teaching Analysis", "👨‍🏫 Teacher Instructions", "📊 Topic Adherence", "🧠 Mind Map"])
        
        with tab1:
            _render_decision_panel(client, concept, logger)
        
        with tab2:
            _render_teacher_instructions_panel(client, concept, logger)
        
        with tab3:
            _render_topic_adherence_panel(client, concept, logger)
        
        with tab4:
            _render_mind_map_panel(client, concept, logger)
    
    return None

def _handle_max_interactions_reached(client, concept, logger):
    """Handle when max interactions are reached."""
    st.markdown("## 🎯 Session Complete!")
    
    st.info(f"""
    **Session Summary:**
    - Topic: {concept}
    - Interactions: {st.session_state.cs_learning_config.max_interactions}
    - Phase: {st.session_state.cs_learning_config.current_phase}
    - Student Level: {'Assessed' if st.session_state.cs_learning_config.student_level_assessed else 'Not Assessed'}
    """)
    
    # Save conversation
    if st.session_state.cs_conversation:
        username = st.session_state.username if st.session_state.authenticated else ""
        saved_file = save_conversation_to_file(
            f"cs_learning_{concept}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            concept,
            st.session_state.cs_conversation,
            username
        )
        if saved_file:
            st.success(f"💾 Session saved to {saved_file}")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("👨‍🏫 Request Teacher Intervention", type="primary"):
            st.session_state.cs_learning_config.teacher_intervention_triggered = True
            st.rerun()
    
    with col2:
        if st.button("📊 Continue to Assessment", type="secondary"):
            logger.info("CS Learning phase completed - transitioning to assessment")
            return 'GAP_ASSESSMENT'
    
    return None

def _handle_teacher_intervention(client, concept, logger):
    """Handle teacher intervention mode."""
    st.markdown("## 👨‍🏫 Teacher Intervention Mode")
    
    st.warning("""
    **Teacher Intervention Active**
    
    The AI tutor has reached its interaction limit. A human teacher can now:
    - Continue the conversation
    - Provide additional guidance
    - Assess student understanding
    - Create custom interventions
    """)
    
    # Teacher input area
    teacher_input = st.text_area(
        "Teacher Message:",
        placeholder="Enter your message to the student...",
        height=100
    )
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📤 Send Message", type="primary"):
            if teacher_input.strip():
                _add_teacher_message(teacher_input, client, concept, logger)
                st.rerun()
    
    with col2:
        if st.button("🔍 Assess Student", type="secondary"):
            _generate_teacher_assessment(client, concept, logger)
            st.rerun()
    
    with col3:
        if st.button("🤖 Return to AI Tutor", type="secondary"):
            st.session_state.cs_learning_config.teacher_intervention_triggered = False
            st.rerun()
    
    # Display conversation history
    st.markdown("### 💬 Conversation History")
    for message in st.session_state.cs_conversation[-10:]:  # Show last 10 messages
        role = message.get("role", "assistant")
        content = message.get("content", "")
        timestamp = message.get("timestamp", datetime.now())
        
        if role == "teacher":
            st.markdown(f"**👨‍🏫 Teacher ({timestamp.strftime('%H:%M')}):** {content}")
        elif role == "user":
            st.markdown(f"**👤 Student ({timestamp.strftime('%H:%M')}):** {content}")
        else:
            st.markdown(f"**🤖 AI Tutor ({timestamp.strftime('%H:%M')}):** {content}")
    
    return None

def _render_learning_interface(client, concept: str, logger):
    """Render the main learning interface."""
    config = st.session_state.cs_learning_config
    
    # Show conversation history
    if st.session_state.cs_conversation:
        st.markdown("### 💬 Learning Conversation")
        
        # Add custom CSS for better conversation styling
        st.markdown("""
        <style>
        .stChatMessage[data-testid="chat-message-user"] {
            background-color: #e3f2fd;
            border-left: 4px solid #2196f3;
        }
        .stChatMessage[data-testid="chat-message-assistant"] {
            background-color: #f1f8e9;
            border-left: 4px solid #4caf50;
        }
        .stChatMessage[data-testid="chat-message-human"] {
            background-color: #fff3e0;
            border-left: 4px solid #ff9800;
        }
        </style>
        """, unsafe_allow_html=True)
        
        for i, message in enumerate(st.session_state.cs_conversation):
            if message["role"] == "user":
                # Student messages - right aligned with distinct styling
                with st.chat_message("user", avatar="🧑‍🎓"):
                    st.markdown(f"**Student:** {message['content']}")
                    if 'timestamp' in message:
                        st.caption(f"📅 {message['timestamp'].strftime('%H:%M:%S')}")
                    
            elif message["role"] == "assistant":
                # AI Tutor messages - left aligned with AI avatar
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(f"**AI Tutor:** {message['content']}")
                    if 'timestamp' in message:
                        st.caption(f"🤖 {message['timestamp'].strftime('%H:%M:%S')} | Strategy: {message.get('strategy', 'N/A')}")
                    # Add TTS button for AI responses
                    unique_key = f"cs_tts_{hash(message['content'][:50])}"
                    add_simple_tts_button(message['content'], client, unique_key)
                    
            elif message["role"] == "teacher":
                # Teacher messages - left aligned with teacher avatar
                with st.chat_message("human", avatar="👨‍🏫"):
                    st.markdown(f"**Teacher:** {message['content']}")
                    if 'timestamp' in message:
                        st.caption(f"👨‍🏫 {message['timestamp'].strftime('%H:%M:%S')}")
        
        st.markdown("---")
    
    # Show AI conversation header
    st.markdown(f"### 💻 Learning: {st.session_state.cs_learning_config.current_topic}")
    
    # Input area
    if not config.teacher_intervention_triggered:
        # Use a form to handle Enter key submission and input clearing
        with st.form("student_input_form", clear_on_submit=True):
            user_input = st.text_area(
                "💭 Your question or response:",
                placeholder="Ask me anything about the topic or respond to my questions...",
                height=100,
                key="student_input"
            )
            
            col1, col2 = st.columns([3, 1])
            
            with col1:
                submitted = st.form_submit_button("📤 Send Message", type="primary")
                if submitted and user_input.strip():
                    _process_cs_user_input(client, concept, user_input, logger)
                    st.rerun()
                elif submitted and not user_input.strip():
                    st.warning("Please enter a message before sending!")
            
            with col2:
                if st.form_submit_button("🎤 Voice Input", type="secondary"):
                    st.info("Voice input feature coming soon!")
    
    # Phase navigation controls
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        # Show current phase and progress
        phase_emoji = {
            "assessment": "🔍",
            "discussion": "💬", 
            "implementation": "💻",
            "testing": "🧪"
        }
        current_emoji = phase_emoji.get(config.current_phase, '❓')
        
        st.markdown(f"**{current_emoji} Current Phase: {config.current_phase.title()}**")
        st.progress(config.interaction_count / config.max_interactions)
        st.caption(f"Interaction {config.interaction_count}/{config.max_interactions}")
        
        # Next phase button
        next_phase = _get_next_phase(config.current_phase)
        if next_phase and config.interaction_count < config.max_interactions:
            if st.button(f"⏭️ Skip to {next_phase.title()} Phase", 
                        type="secondary",
                        help=f"Skip current phase and move to {next_phase}"):
                config.current_phase = next_phase
                if next_phase == "discussion":
                    config.student_level_assessed = True
                st.success(f"Moved to {next_phase.title()} phase!")
                st.rerun()
    
    # Feedback buttons for the last AI response
    if st.session_state.cs_conversation and any(msg["role"] == "assistant" for msg in st.session_state.cs_conversation):
        st.markdown("**Was this response helpful?**")
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("👍 Helpful", type="secondary"):
                _reward_cs_decision(1.0, client, concept, logger)
                st.success("Thank you for your feedback!")
        
        with col2:
            if st.button("👎 Not Helpful", type="secondary"):
                _reward_cs_decision(-0.5, client, concept, logger)
                st.error("I'll try to do better next time!")
    
    # Proactive suggestions
    if st.session_state.cs_conversation:
        st.markdown("---")
        st.markdown("**💡 Need help? Try asking:**")
        
        suggestions = [
            "Can you explain that again?",
            "I'm still confused about...",
            "Can you give me a simpler example?",
            "What's the next step?",
            "Can you help me write some code?"
        ]
        
        cols = st.columns(len(suggestions))
        for i, suggestion in enumerate(suggestions):
            with cols[i]:
                if st.button(suggestion, key=f"suggest_{i}"):
                    _process_cs_user_input(client, concept, suggestion, logger)
                    st.rerun()

def _render_decision_panel(client, concept, logger):
    """Render the decision panel showing bandit insights."""
    config = st.session_state.cs_learning_config
    decision_engine = st.session_state.cs_decision_engine
    
    with st.container(height=600):
        st.markdown("### 🧠 Decision Engine Insights")
        
        # Show current configuration
        st.markdown("**📊 Current State:**")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Interactions", config.interaction_count)
            st.metric("Phase", config.current_phase.title())
        with col2:
            st.metric("Scaffolding", config.scaffolding_level)
            st.metric("Level Assessed", "✅" if config.student_level_assessed else "❌")
        
        # Show contextual bandit policy for current phase
        st.markdown("**🎯 Current Phase Policy:**")
        current_policy = _get_phase_policy(config.current_phase)
        st.info(f"**Phase:** {config.current_phase.title()}")
        st.markdown(f"**Policy:** {current_policy['description']}")
        
        # Show available arms for current phase
        st.markdown("**🎲 Available Teaching Arms:**")
        for i, arm in enumerate(current_policy['arms']):
            st.caption(f"**Arm {i+1}:** {arm['name']} - {arm['description']}")
        
        # Show decision engine statistics
        if decision_engine:
            st.markdown("**📈 Decision Engine Stats:**")
            stats = decision_engine.get_statistics(DecisionCategory.TEACHER_AI_DECISION)
            if stats:
                st.caption(f"Algorithm: LinUCB (Contextual Bandit)")
                st.caption(f"Total Decisions: {stats.get('total_pulls', 0)}")
                st.caption(f"Context Dimensions: 11 features")
                
                # Show arm performance if available
                if 'arm_pulls' in stats and 'avg_rewards' in stats:
                    st.markdown("**📊 Arm Performance:**")
                    for i, (pulls, reward) in enumerate(zip(stats['arm_pulls'], stats['avg_rewards'])):
                        if pulls > 0:
                            st.caption(f"Arm {i+1}: {pulls} pulls, {reward:.3f} avg reward")
        
        # Show last decision if available
        if "last_cs_decision" in st.session_state:
            last_decision = st.session_state.last_cs_decision
            st.markdown("**🎯 Last Decision:**")
            st.info(f"Strategy: {last_decision.get('strategy', 'Unknown')}")
            st.caption(f"Reasoning: {last_decision.get('reasoning', 'No reasoning available')}")
            st.caption(f"Confidence: {last_decision.get('confidence', 0.0):.2f}")
        
        # Show learning phase progression
        st.markdown("**🔄 Learning Phase Progression:**")
        phases = [
            {"name": "assessment", "range": "1-2", "description": "Student level assessment"},
            {"name": "discussion", "range": "3-5", "description": "Concept exploration"},
            {"name": "implementation", "range": "6-8", "description": "Code development"},
            {"name": "testing", "range": "9-10", "description": "Testing and optimization"}
        ]
        
        for phase_info in phases:
            phase_name = phase_info["name"]
            phase_range = phase_info["range"]
            phase_desc = phase_info["description"]
            
            if phase_name == config.current_phase:
                st.caption(f"🔄 {phase_name.title()} (Interactions {phase_range}) - {phase_desc} (Active)")
            elif phases.index(phase_info) < [p["name"] for p in phases].index(config.current_phase):
                st.caption(f"✅ {phase_name.title()} (Interactions {phase_range}) - {phase_desc} (Completed)")
            else:
                st.caption(f"⏳ {phase_name.title()} (Interactions {phase_range}) - {phase_desc} (Upcoming)")
        
        # Show progress towards solution
        st.markdown("**🎯 Progress Tracking:**")
        progress_indicators = []
        if config.student_level_assessed:
            progress_indicators.append("✅ Level Assessed")
        if config.current_phase != "assessment":
            progress_indicators.append("✅ Discussion Started")
        if config.current_phase in ["implementation", "testing"]:
            progress_indicators.append("✅ Implementation Phase")
        
        for indicator in progress_indicators:
            st.caption(indicator)
        
        if not progress_indicators:
            st.caption("🔄 Session just started")

def _get_phase_policy(phase: str) -> dict:
    """Get the contextual bandit policy for a specific learning phase."""
    policies = {
        "assessment": {
            "description": "Quick student level assessment with gentle probing",
            "arms": [
                {"name": "Quick Assessment", "description": "Fast evaluation of current knowledge"},
                {"name": "Level Probing", "description": "Deeper questions to understand gaps"},
                {"name": "Concept Check", "description": "Verify understanding of fundamentals"}
            ]
        },
        "discussion": {
            "description": "Concept exploration and problem understanding",
            "arms": [
                {"name": "Problem Decomposition", "description": "Break down complex problems"},
                {"name": "Approach Discussion", "description": "Discuss different solution methods"},
                {"name": "Algorithm Explanation", "description": "Explain algorithms step by step"}
            ]
        },
        "implementation": {
            "description": "Code development and practical application",
            "arms": [
                {"name": "Code Scaffolding", "description": "Provide structure and hints"},
                {"name": "Step-by-Step Coding", "description": "Guide through coding process"},
                {"name": "Debugging Guidance", "description": "Help identify and fix errors"}
            ]
        },
        "testing": {
            "description": "Code testing and optimization",
            "arms": [
                {"name": "Test Case Generation", "description": "Create test cases for validation"},
                {"name": "Edge Case Analysis", "description": "Analyze boundary conditions"},
                {"name": "Performance Analysis", "description": "Optimize time and space complexity"}
            ]
        }
    }
    
    return policies.get(phase, {
        "description": "General learning phase",
        "arms": [
            {"name": "General Teaching", "description": "Standard teaching approach"},
            {"name": "Scaffolding", "description": "Provide additional support"},
            {"name": "Challenge", "description": "Increase difficulty level"}
        ]
    })

def _render_teacher_instructions_panel(client, concept, logger):
    """Render the teacher instructions panel."""
    st.markdown("## 👨‍🏫 Teacher Instructions")
    
    st.info("""
    **Teacher Mode:**
    - You can provide instructions to the AI tutor (for advanced use)
    - You can send direct messages to the student
    - The AI tutor will adapt based on your guidance
    - Note: AI tutor instructions feature is available for future use
    """)
    
    # Teacher instruction input area for AI tutor
    teacher_instruction = st.text_area(
        "Instructions for AI Tutor:",
        placeholder="Enter instructions for the AI tutor on how to approach teaching this student...",
        height=150,
        help="Provide guidance to the AI tutor on teaching approach, student needs, or specific focus areas"
    )
    
    # Send instruction to AI tutor
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🤖 Send to AI Tutor", type="primary"):
            if teacher_instruction.strip():
                _send_teacher_instruction_to_agent(teacher_instruction, client, concept, logger)
                st.rerun()
    
    with col2:
        if st.button("💾 Save Instruction", type="secondary"):
            if teacher_instruction.strip():
                st.session_state.teacher_instruction = teacher_instruction
                st.success("Instruction saved!")
    
    # Show current teacher instruction if available
    if hasattr(st.session_state, 'teacher_instruction') and st.session_state.teacher_instruction:
        st.markdown("**📝 Current Teacher Instruction:**")
        st.info(st.session_state.teacher_instruction)
    
    # Teacher input area for direct messages to student
    st.markdown("---")
    st.markdown("**💬 Direct Message to Student:**")
    teacher_input = st.text_area(
        "Message to Student:",
        placeholder="Enter a direct message to the student...",
        height=100
    )
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📤 Send to Student", type="primary"):
            if teacher_input.strip():
                _add_teacher_message(teacher_input, client, concept, logger)
                st.rerun()
    
    with col2:
        if st.button("🔍 Assess Student", type="secondary"):
            _generate_teacher_assessment(client, concept, logger)
            st.rerun()
    
    with col3:
        if st.button("🤖 Return to AI Tutor", type="secondary"):
            st.session_state.cs_learning_config.teacher_intervention_triggered = False
            st.rerun()

def _send_teacher_instruction_to_agent(instruction: str, client, concept: str, logger):
    """Send teacher instruction to the AI agent and get a response."""
    system_prompt = f"""You are an AI tutor receiving instructions from a human teacher.

The teacher has provided the following instruction for teaching {concept}:

"{instruction}"

Please acknowledge this instruction and explain how you will adapt your teaching approach accordingly. Be specific about what changes you'll make in your responses.

Keep your response professional, clear, and actionable."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Teacher instruction: {instruction}"}
            ],
            temperature=0.7,
            max_tokens=200
        )
        add_token_usage(response)
        
        agent_response = response.choices[0].message.content
        
        # Add teacher instruction and agent response to conversation
        teacher_message = {
            "role": "teacher",
            "content": f"**Teacher Instruction:** {instruction}",
            "timestamp": datetime.now(),
            "interaction": st.session_state.cs_learning_config.interaction_count + 1
        }
        st.session_state.cs_conversation.append(teacher_message)
        
        agent_message = {
            "role": "assistant",
            "content": f"**AI Tutor Response:** {agent_response}",
            "timestamp": datetime.now(),
            "interaction": st.session_state.cs_learning_config.interaction_count + 1,
            "strategy": "teacher_instruction_response"
        }
        st.session_state.cs_conversation.append(agent_message)
        
        # Store the instruction for future use
        st.session_state.teacher_instruction = instruction
        
        st.success("Instruction sent to AI tutor successfully!")
        
    except Exception as e:
        logger.error(f"Error sending teacher instruction to agent: {e}")
        st.error("Failed to send instruction to AI tutor. Please try again.")

def _render_topic_adherence_panel(client, concept, logger):
    """Render the topic adherence panel."""
    st.markdown("## 📈 Topic Adherence")
    
    topic_system = st.session_state.cs_topic_system
    if not topic_system:
        st.warning("Topic adherence system not initialized.")
        return
    
    st.info("""
    This panel shows how well the AI tutor is adhering to the current topic.
    The system analyzes the relevance of student messages and adjusts its teaching accordingly.
    """)
    
    # Display topic scores
    st.markdown("**📊 Topic Scores:**")
    if hasattr(topic_system, 'topic_scores'):
        scores = list(topic_system.topic_scores)
        if scores:
            for i, score in enumerate(scores):
                st.metric(f"Message {i+1}", f"{score:.2f}")
        else:
            st.info("No topic scores available yet.")
    else:
        st.info("Topic adherence scores are not tracked.")
    
    # Display drift analysis
    st.markdown("**🌊 Topic Drift Analysis:**")
    if hasattr(topic_system, 'drift_analysis'):
        drift_info = topic_system.drift_analysis
        if drift_info:
            st.info(f"Current drift: {drift_info['drift_status']} (Score: {drift_info['drift_score']:.2f})")
            st.caption(f"Reasoning: {drift_info['reasoning']}")
        else:
            st.info("No recent drift analysis available.")
    else:
        st.info("Topic drift analysis is not tracked.")

def _render_mind_map_panel(client, concept, logger):
    """Render the mind map panel."""
    st.markdown("## 🧠 Mind Map")
    
    st.info("""
    This panel shows a visual representation of the concepts and relationships
    that have been discussed in the learning session.
    """)
    
    # Placeholder for mind map generation/display
    st.markdown("""
    **Mind Map Generation:**
    - This feature is under development.
    - It will generate a visual representation of the concepts covered.
    - It will show hierarchical relationships and connections.
    """)
    st.info("Please check back later for the full mind map feature!")

def _process_cs_user_input(client, concept: str, prompt: str, logger):
    """Process user input and generate AI response."""
    config = st.session_state.cs_learning_config
    
    # Increment interaction count
    config.interaction_count += 1
    
    # Add user message to conversation
    user_message = {
        "role": "user",
        "content": prompt,
        "timestamp": datetime.now(),
        "interaction": config.interaction_count
    }
    st.session_state.cs_conversation.append(user_message)
    
    # Perform topic adherence analysis
    try:
        topic_analysis = st.session_state.cs_topic_system.analyze_message_relevance(prompt, client)
        topic_score = topic_analysis.relevance_score
        drift_analysis = st.session_state.cs_topic_system.detect_topic_drift()
        drift_detected = drift_analysis.get("drift_detected", False)
    except Exception as e:
        logger.error(f"Error in topic adherence analysis: {e}")
        topic_score = 0.8  # Default good score
        drift_detected = False
    
    # Make decision using contextual bandit
    # Create ContextVector object (same approach as assessment phase)
    context_vector = ContextVector(
        gpa=3.0,  # Default values for CS learning
        past_grades_subject=75.0,
        past_grades_category=75.0,
        consecutive_days_study=1,
        total_study_time=1.0,
        preferred_learning_style="mixed",
        attention_span=30,
        previous_success_rate=0.75,
        motivation_level=7,
        time_of_day=datetime.now().hour,
        day_of_week=datetime.now().weekday()
    )
    
    # Make decision using DecisionEngine - simplified without fallbacks
    if DecisionCategory.TEACHER_AI_DECISION not in st.session_state.cs_decision_engine.algorithms:
        # Force complete reinitialization of DecisionEngine if category missing
        st.session_state.cs_decision_engine.reset()
        logger.info("Reset DecisionEngine algorithms")
    
    arm_index, decision_name, cost = st.session_state.cs_decision_engine.make_decision(
        category=DecisionCategory.TEACHER_AI_DECISION,
        context_vector=context_vector
    )
    
    # Map decision to teaching strategy
    strategy = _map_decision_to_strategy(arm_index, config.current_phase)
    
    # Generate AI response
    ai_response = _generate_strategy_response(client, concept, prompt, strategy, config)
    
    # Add AI response to conversation
    ai_message = {
        "role": "assistant",
        "content": ai_response,
        "timestamp": datetime.now(),
        "interaction": config.interaction_count,
        "strategy": strategy.value
    }
    st.session_state.cs_conversation.append(ai_message)
    
    # Update learning phase
    _update_learning_phase(config, prompt, ai_response)
    
    # Store decision for feedback
    st.session_state.last_cs_decision = {
        "arm_index": arm_index,
        "strategy": strategy.value,
        "context_vector": context_vector,
        "topic_score": topic_score,
        "drift_detected": drift_detected,
        "cost": cost
    }
    
    logger.info(f"CS Learning - Interaction {config.interaction_count}: Strategy={strategy.value}, Phase={config.current_phase}")

def _map_decision_to_strategy(arm_index: int, current_phase: str) -> TeachingStrategy:
    """Map bandit decision to teaching strategy based on current phase."""
    if current_phase == "assessment":
        strategies = [
            TeachingStrategy.QUICK_ASSESSMENT,
            TeachingStrategy.LEVEL_PROBING,
            TeachingStrategy.CONCEPT_CHECK
        ]
    elif current_phase == "discussion":
        strategies = [
            TeachingStrategy.PROBLEM_DECOMPOSITION,
            TeachingStrategy.APPROACH_DISCUSSION,
            TeachingStrategy.ALGORITHM_EXPLANATION
        ]
    elif current_phase == "implementation":
        strategies = [
            TeachingStrategy.CODE_SCAFFOLDING,
            TeachingStrategy.STEP_BY_STEP_CODING,
            TeachingStrategy.DEBUGGING_GUIDANCE
        ]
    elif current_phase == "testing":
        strategies = [
            TeachingStrategy.TEST_CASE_GENERATION,
            TeachingStrategy.EDGE_CASE_ANALYSIS,
            TeachingStrategy.PERFORMANCE_ANALYSIS
        ]
    else:
        strategies = [TeachingStrategy.QUICK_ASSESSMENT]
    
    # Map arm index to strategy (with bounds checking)
    strategy_index = arm_index % len(strategies)
    return strategies[strategy_index]

def _generate_strategy_response(client, concept: str, prompt: str, strategy: TeachingStrategy, config: CSLearningConfig) -> str:
    """Generate response based on teaching strategy."""
    # Get teacher instruction if available
    teacher_instruction = ""
    if hasattr(st.session_state, 'teacher_instruction') and st.session_state.teacher_instruction:
        teacher_instruction = f"""
IMPORTANT TEACHER INSTRUCTION: {st.session_state.teacher_instruction}

The teacher has provided specific guidance for teaching this student. Please incorporate these instructions into your response while maintaining your teaching strategy. Adapt your approach based on the teacher's guidance.
"""
    
    # Initial assessment instruction for first interaction
    initial_assessment_instruction = ""
    if config.interaction_count == 1 and config.current_phase == "assessment":
        initial_assessment_instruction = """
CRITICAL FIRST INTERACTION - ASSESSMENT PHASE:
This is your FIRST interaction with the student. You MUST start by clearly stating that you are assessing their current level of knowledge about the topic. Be vocal and explicit about this being an assessment phase.

Start your response with something like:
"Hi! I'm here to help you learn about [topic]. But first, I need to understand what you already know about this subject. This is just an assessment phase to figure out your current level - don't worry about getting everything right!"

Then ask 2-3 specific questions to assess their knowledge level. Make it clear this is just to understand where they're starting from.
"""
    
    system_prompt = f"""You are a friendly, encouraging Computer Science tutor helping a student learn {concept}.

Current Phase: {config.current_phase}
Teaching Strategy: {strategy.value}
Interactions Used: {config.interaction_count}/{config.max_interactions}

Your teaching style:
- Be warm, encouraging, and child-friendly
- Use simple, clear language (avoid complex jargon)
- Be proactive and helpful - anticipate what they might need
- Use analogies and examples they can relate to
- Show enthusiasm for their learning journey
- Be patient and supportive
- Keep responses conversational and engaging (150-200 words)
- Adapt to the student's level and interests
- Use the limited interactions wisely

{initial_assessment_instruction}

{teacher_instruction}

Strategy-specific guidance:
{_get_strategy_guidance(strategy)}

Remember: You're talking to a student who wants to learn! Be encouraging, clear, and helpful. Make each interaction count! If the teacher has provided specific instructions, make sure to follow them while maintaining your teaching strategy."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Student asks: {prompt}"}
            ],
            temperature=0.7,
            max_tokens=300
        )
        add_token_usage(response)
        return response.choices[0].message.content
    except Exception as e:
        return f"Hi there! I'd love to help you with {concept}! Let me think about your question: {prompt}"

def _get_strategy_guidance(strategy: TeachingStrategy) -> str:
    """Get specific guidance for each teaching strategy."""
    guidance = {
        TeachingStrategy.QUICK_ASSESSMENT: "Ask friendly, simple questions to quickly understand what they know. Be encouraging and make them feel comfortable sharing their knowledge.",
        TeachingStrategy.LEVEL_PROBING: "Ask deeper questions in a supportive way. Help them think through concepts step by step. Celebrate their thinking process!",
        TeachingStrategy.CONCEPT_CHECK: "Check their understanding with simple examples. Use fun analogies to make concepts clear. Correct misconceptions gently and positively.",
        TeachingStrategy.PROBLEM_DECOMPOSITION: "Help break down complex problems into fun, manageable pieces. Use analogies they can relate to. Make problem-solving feel like a game!",
        TeachingStrategy.APPROACH_DISCUSSION: "Discuss different ways to solve problems in an exciting way. Compare approaches like choosing different paths in a video game. Help them think creatively!",
        TeachingStrategy.ALGORITHM_EXPLANATION: "Explain algorithms step by step using fun analogies. Use visual language and examples they can picture. Make it feel like telling a story!",
        TeachingStrategy.CODE_SCAFFOLDING: "Provide helpful hints and structure without giving complete solutions. Guide them like a coach, not a lecturer. Celebrate their progress!",
        TeachingStrategy.STEP_BY_STEP_CODING: "Guide them through coding like a friendly mentor. Help with syntax and logic in a supportive way. Make coding feel accessible and fun!",
        TeachingStrategy.DEBUGGING_GUIDANCE: "Help them find and fix errors like a detective solving a mystery. Teach debugging strategies in a fun way. Turn mistakes into learning opportunities!",
        TeachingStrategy.TEST_CASE_GENERATION: "Help create test cases like a scientist running experiments. Focus on edge cases and boundary conditions in an exciting way. Make testing feel like a game!",
        TeachingStrategy.EDGE_CASE_ANALYSIS: "Analyze edge cases like exploring the boundaries of a map. Help them think about unusual situations in a creative way. Make it feel like an adventure!",
        TeachingStrategy.PERFORMANCE_ANALYSIS: "Discuss time and space complexity in simple terms. Help optimize solutions like making a game run faster. Make optimization feel rewarding!"
    }
    return guidance.get(strategy, "Provide friendly, encouraging guidance and support to help them learn effectively.")

def _get_next_phase(current_phase: str) -> str:
    """Get the next phase in the learning sequence."""
    phase_sequence = ["assessment", "discussion", "implementation", "testing"]
    try:
        current_index = phase_sequence.index(current_phase)
        if current_index < len(phase_sequence) - 1:
            return phase_sequence[current_index + 1]
    except ValueError:
        pass
    return None

def _update_learning_phase(config: CSLearningConfig, prompt: str, response: str):
    """Update learning phase based on interaction."""
    # Phase progression logic with proper numbering
    if config.current_phase == "assessment" and config.interaction_count >= 2:
        config.current_phase = "discussion"
        config.student_level_assessed = True
    elif config.current_phase == "discussion" and config.interaction_count >= 5:
        config.current_phase = "implementation"
    elif config.current_phase == "implementation" and config.interaction_count >= 8:
        config.current_phase = "testing"
    
    # Ensure we don't go beyond testing phase
    if config.current_phase == "testing" and config.interaction_count >= config.max_interactions:
        # Session complete, but stay in testing phase
        pass

def _add_teacher_message(message: str, client, concept: str, logger):
    """Add teacher message to conversation."""
    teacher_message = {
        "role": "teacher",
        "content": message,
        "timestamp": datetime.now(),
        "interaction": st.session_state.cs_learning_config.interaction_count + 1
    }
    st.session_state.cs_conversation.append(teacher_message)
    
    # Increment interaction count
    st.session_state.cs_learning_config.interaction_count += 1

def _generate_teacher_assessment(client, concept: str, logger):
    """Generate teacher assessment of student."""
    # Analyze conversation to generate assessment
    conversation_summary = "\n".join([
        f"{msg['role']}: {msg['content'][:100]}..." 
        for msg in st.session_state.cs_conversation[-5:]
    ])
    
    system_prompt = f"""You are a teacher assessing a student's understanding of {concept}.

Based on the conversation, provide a brief assessment including:
1. Current understanding level
2. Key strengths
3. Areas for improvement
4. Recommended next steps

Keep it concise and actionable."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Conversation:\n{conversation_summary}"}
            ],
            temperature=0.7,
            max_tokens=200
        )
        add_token_usage(response)
        
        assessment = response.choices[0].message.content
        
        # Add assessment as teacher message
        assessment_message = {
            "role": "teacher",
            "content": f"**Assessment:** {assessment}",
            "timestamp": datetime.now(),
            "interaction": st.session_state.cs_learning_config.interaction_count + 1
        }
        st.session_state.cs_conversation.append(assessment_message)
        st.session_state.cs_learning_config.interaction_count += 1
        
    except Exception as e:
        logger.error(f"Error generating teacher assessment: {e}")

# =============================================================================
# Feedback and Integration System
# =============================================================================

def _reward_cs_decision(reward_value: float, client, concept: str, logger):
    """Handle feedback for CS learning decisions (same as assessment phase)."""
    if "last_cs_decision" not in st.session_state:
        return
    
    if "cs_decision_engine" not in st.session_state:
        return
    
    last_decision = st.session_state.last_cs_decision
    arm_index = last_decision.get("arm_index")
    strategy = last_decision.get("strategy")
    
    if not arm_index or not strategy:
        return
    
    try:
        # Create context vector for feedback
        config = st.session_state.cs_learning_config
        context_vector = ContextVector(
            gpa=3.0,
            past_grades_subject=75.0,
            past_grades_category=75.0,
            consecutive_days_study=1,
            total_study_time=1.0,
            preferred_learning_style="mixed",
            attention_span=30,
            previous_success_rate=0.75,
            motivation_level=7,
            time_of_day=datetime.now().hour,
            day_of_week=datetime.now().weekday()
        )
        
        # Calculate reward based on feedback
        # The reward_value parameter is now directly used for the reward
        # The original code had "up" and "down" which are not directly used here
        # For simplicity, we'll use the provided reward_value
        
        # Update decision engine with feedback (same as assessment phase)
        st.session_state.cs_decision_engine.update_with_feedback(
            category=DecisionCategory.TEACHER_AI_DECISION,
            arm_index=arm_index,
            context_vector=context_vector,
            learning_score=reward_value * 100.0, # Scale reward to a 0-100 range
            cost=last_decision.get("cost", 0.01),
            time_spent=1.0,  # 1 minute per interaction
            student_satisfaction=reward_value, # Use reward_value directly for satisfaction
            engagement_level=reward_value # Use reward_value directly for engagement
        )
        
        # Store feedback in decision history
        if "cs_decision_history" not in st.session_state:
            st.session_state.cs_decision_history = []
        
        st.session_state.cs_decision_history.append({
            "strategy": strategy,
            "feedback": reward_value, # Store the reward value
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "interaction": config.interaction_count,
            "phase": config.current_phase
        })
        
        st.success(f"Thanks! I'll adapt my teaching approach. Reward: {reward_value:.2f}")
        
    except Exception as e:
        st.info("Couldn't record feedback; continuing with current approach.")

def _execute_code_for_student(code: str, test_cases: List[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute code and run test cases for student learning."""
    code_executor = st.session_state.cs_code_executor
    
    # Execute the code
    exec_result = code_executor.execute_code(code)
    
    result = {
        "execution": exec_result,
        "test_results": None
    }
    
    # Run test cases if provided
    if test_cases and exec_result["success"]:
        test_results = code_executor.run_test_cases(code, test_cases)
        result["test_results"] = test_results
    
    return result

def _generate_test_cases_for_problem(problem_description: str, client) -> List[Dict[str, Any]]:
    """Generate test cases for a given problem."""
    system_prompt = """You are a Computer Science tutor generating test cases for a problem.

Generate 3-5 test cases including:
1. Basic functionality test
2. Edge cases
3. Boundary conditions
4. Error cases (if applicable)

Format each test case as:
{
    "description": "Brief description",
    "args": [arguments],
    "expected": expected_result,
    "type": "basic|edge|boundary|error"
}

Return only valid JSON array."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Generate test cases for: {problem_description}"}
            ],
            temperature=0.3,
            max_tokens=500
        )
        add_token_usage(response)
        
        # Parse JSON response
        import json
        test_cases = json.loads(response.choices[0].message.content)
        return test_cases
        
    except Exception as e:
        # Return basic test cases as fallback
        return [
            {
                "description": "Basic test case",
                "args": [1, 2, 3],
                "expected": 6,
                "type": "basic"
            },
            {
                "description": "Empty input test",
                "args": [],
                "expected": 0,
                "type": "edge"
            }
        ]

def _analyze_student_code(code: str, problem_description: str, client) -> Dict[str, Any]:
    """Analyze student's code and provide feedback."""
    system_prompt = """You are a Computer Science tutor analyzing student code.

Analyze the code for:
1. Correctness
2. Efficiency
3. Readability
4. Best practices
5. Potential improvements

Provide constructive feedback that helps the student learn."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Problem: {problem_description}\n\nCode:\n{code}"}
            ],
            temperature=0.7,
            max_tokens=400
        )
        add_token_usage(response)
        
        return {
            "analysis": response.choices[0].message.content,
            "success": True
        }
        
    except Exception as e:
        return {
            "analysis": "Unable to analyze code at this time.",
            "success": False,
            "error": str(e)
        }

# =============================================================================
# Integration with Main Learning System
# =============================================================================

def switch_to_learning_phase_3_0():
    """Switch the main learning system to use learning phase 3.0."""
    # Update session state to use learning phase 3.0
    st.session_state.current_learning_phase = "learning_3_0"
    st.session_state.learning_phase_function = execute_learning_phase_3_0
    
    # Clear any existing learning phase state
    for key in ["bb", "messages", "enhanced_engine", "tool_executor", "conversation_manager", "rag_manager", "learning_mind_map"]:
        st.session_state.pop(key, None)
    
    st.success("Switched to Computer Science Learning Phase 3.0")
    st.rerun()

def switch_back_to_learning_phase_2_0():
    """Switch back to learning phase 2.0."""
    # Update session state to use learning phase 2.0
    st.session_state.current_learning_phase = "learning_2_0"
    
    # Import and set the learning phase 2.0 function
    from pages.phases.learning_phase_2_0 import execute_learning_phase as execute_learning_phase_2_0
    st.session_state.learning_phase_function = execute_learning_phase_2_0
    
    # Clear CS learning state
    for key in ["cs_learning_config", "cs_conversation", "cs_decision_engine", "cs_topic_system", "cs_code_executor"]:
        st.session_state.pop(key, None)
    
    st.success("Switched back to Learning Phase 2.0")
    st.rerun()

def switch_back_to_learning_phase():
    """Switch back to original learning phase."""
    # Update session state to use original learning phase
    st.session_state.current_learning_phase = "learning"
    
    # Import and set the original learning phase function
    from pages.phases.learning_phase import execute_learning_phase
    st.session_state.learning_phase_function = execute_learning_phase
    
    # Clear all learning state
    for key in ["cs_learning_config", "cs_conversation", "cs_decision_engine", "cs_topic_system", "cs_code_executor", "bb", "messages", "enhanced_engine", "tool_executor", "conversation_manager", "rag_manager", "learning_mind_map"]:
        st.session_state.pop(key, None)
    
    st.success("Switched back to Original Learning Phase")
    st.rerun()

# =============================================================================
# CS Learning Phase Selection Interface
# =============================================================================

def render_cs_learning_phase_selector():
    """Render interface for selecting CS learning phase."""
    st.markdown("## 🎯 Computer Science Learning Phase Selection")
    
    st.info("""
    **Choose your learning approach:**
    
    **💻 CS Learning Phase 3.0 (NEW):**
    - Limited interactions (10 max)
    - Contextual bandits for adaptive teaching
    - Teacher intervention capability
    - Code execution and testing
    - Focused on Data Structures & Algorithms
    
    **🎓 Learning Phase 2.0:**
    - Systems thinking approach
    - Enhanced contextual bandits
    - Multiple teaching tools
    - General subject support
    
    **📚 Original Learning Phase:**
    - Traditional learning approach
    - Basic decision engine
    - General subject support
    """)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("💻 Use CS Learning 3.0", type="primary"):
            switch_to_learning_phase_3_0()
    
    with col2:
        if st.button("🎓 Use Learning 2.0", type="secondary"):
            switch_back_to_learning_phase_2_0()
    
    with col3:
        if st.button("📚 Use Original Learning", type="secondary"):
            switch_back_to_learning_phase()

def _show_cs_learning_explanation():
    """Show explanation of how the CS Learning Phase 3.0 works."""
    st.markdown("## 🎓 Welcome to Computer Science Learning! 🎓")
    
    st.markdown("""
    ### 👋 Hi there! I'm your friendly AI tutor, and I'm here to help you learn Computer Science!
    
    **What we'll be learning today:** Data Structures and Algorithms (the building blocks of computer science!)
    
    ### 🎯 How This Works (It's Super Cool!)
    
    **🤖 AI Tutor Mode:**
    - I'll chat with you for up to **10 interactions** (that's like 10 back-and-forth conversations!)
    - I'll ask you questions and help you understand step by step
    - I'm super smart and can even run your code to see if it works!
    
    **👨‍🏫 Teacher Mode:**
    - After 10 interactions, a real human teacher can join in
    - They can help you with anything I might have missed
    - Think of it like having a backup friend who's really good at computer science!
    
    **🎮 Learning Phases:**
    1. **🔍 Assessment** (Interactions 1-2): I'll start by asking you questions to understand what you already know - don't worry, this is just to figure out your level!
    2. **💬 Discussion** (Interactions 3-5): We'll talk about the concepts together
    3. **💻 Implementation** (Interactions 6-8): You'll write some code!
    4. **🧪 Testing** (Interactions 9-10): We'll test your code and make it better!
    
    ### 🎁 What Makes This Special:
    - **Limited Time**: Only 10 interactions means we focus on what's most important!
    - **Smart AI**: I learn from your feedback and get better at teaching you!
    - **Code Testing**: I can actually run your code and tell you if it works!
    - **Teacher Backup**: Real teachers can help when I reach my limit!
    
    ### 🚀 Ready to Start?
    Click the button below to choose what you want to learn about!
    """)
    
    col1, col2, col3 = st.columns(3)
    with col2:
        if st.button("🎯 Let's Start Learning!", type="primary", help="Click to choose your learning topic"):
            st.session_state.cs_explanation_shown = True
            st.rerun()

def _show_subtopic_selection(client, concept, logger):
    """Show subtopic selection for CS learning."""
    st.markdown("## 🎯 Choose Your Learning Adventure!")
    
    st.markdown(f"""
    ### 🎓 Great! You're learning about **{concept}**
    
    Now, let's pick a specific topic that interests you most. Don't worry - there are no wrong choices!
    """)
    
    # Define subtopics for different CS concepts
    subtopics = {
        "Graph Algorithms": [
            "Depth-First Search (DFS) - Exploring mazes like a detective!",
            "Breadth-First Search (BFS) - Finding the shortest path like GPS!",
            "Dijkstra's Algorithm - Finding the best route like Google Maps!",
            "Minimum Spanning Trees - Connecting cities with roads efficiently!",
            "Graph Coloring - Coloring maps so no neighbors have the same color!"
        ],
        "Sorting Algorithms": [
            "Bubble Sort - Like organizing toys by size, one by one!",
            "Quick Sort - The speedy organizer that's really fast!",
            "Merge Sort - Like organizing cards by splitting and combining!",
            "Heap Sort - Using a special tree to sort things quickly!",
            "Counting Sort - Counting how many of each item we have!"
        ],
        "Data Structures": [
            "Arrays - Like a row of boxes where you can store things!",
            "Linked Lists - Like a chain where each link points to the next!",
            "Stacks - Like a stack of books, last in, first out!",
            "Queues - Like a line at the cafeteria, first in, first out!",
            "Trees - Like a family tree, with parents and children!"
        ],
        "Dynamic Programming": [
            "Fibonacci Numbers - The sequence that appears everywhere in nature!",
            "Longest Common Subsequence - Finding what two texts have in common!",
            "Knapsack Problem - Packing a backpack with the most valuable items!",
            "Edit Distance - How many changes to make one word into another!",
            "Coin Change - Making change with the fewest coins possible!"
        ]
    }
    
    # Get subtopics for the current concept, or use a default
    current_subtopics = subtopics.get(concept, [
        "Basic Concepts - Understanding the fundamentals!",
        "Problem Solving - Learning how to approach problems!",
        "Implementation - Writing code to solve problems!",
        "Optimization - Making your solutions faster and better!",
        "Real-world Applications - Where you'll use this in life!"
    ])
    
    st.markdown("### 📚 Pick a topic that sounds interesting to you:")
    
    # Special LeetCode Problem Solving Option
    st.markdown("#### 🚀 **Special Challenge Mode:**")
    if st.button("💪 Solve a LeetCode-Style Problem with AI!", 
                 key="leetcode_mode", 
                 type="primary",
                 help="Skip assessment and dive into collaborative problem solving!"):
        st.session_state.cs_learning_config.current_topic = f"{concept}: LeetCode Challenge"
        st.session_state.cs_learning_config.current_phase = "discussion"  # Skip assessment
        st.session_state.cs_learning_config.student_level_assessed = True
        st.session_state.cs_learning_config.problem_type = "leetcode"
        st.session_state.cs_subtopic_selected = True
        logger.info("Selected LeetCode Challenge mode - skipping assessment")
        st.rerun()
    
    st.markdown("---")
    st.markdown("#### 📖 **Regular Learning Topics:**")
    
    # Create columns for better layout
    cols = st.columns(2)
    
    for i, subtopic in enumerate(current_subtopics):
        col = cols[i % 2]
        with col:
            if st.button(f"🎯 {subtopic}", key=f"subtopic_{i}", help=f"Learn about {subtopic}"):
                # Extract the main topic name (before the dash)
                topic_name = subtopic.split(" - ")[0]
                st.session_state.cs_learning_config.current_topic = f"{concept}: {topic_name}"
                st.session_state.cs_learning_config.problem_type = "standard"
                st.session_state.cs_subtopic_selected = True
                logger.info(f"Selected subtopic: {topic_name}")
                st.rerun()
    
    st.markdown("---")
    st.markdown("""
    ### 💡 Don't know which to choose?
    - **If you're new to this**: Start with the first option!
    - **If you like puzzles**: Try the problem-solving ones!
    - **If you want to code**: Pick the implementation ones!
    - **If you're curious**: Any choice is perfect!
    
    Remember: You can always come back and try a different topic later! 😊
    """)

def _initiate_ai_assessment(client, concept: str, logger):
    """Initialize the AI conversation with assessment questions or LeetCode problem."""
    config = st.session_state.cs_learning_config
    
    # Check if this is LeetCode mode
    if config.problem_type == "leetcode":
        system_prompt = f"""You are a friendly, encouraging Computer Science tutor helping a student solve a LeetCode-style problem related to {concept}.

IMPORTANT: Generate a coding problem appropriate for the topic "{concept}". This should be:
- A clear, well-defined problem statement
- Medium difficulty level (not too easy, not too hard)
- Related to the topic area
- Include example inputs/outputs
- Specify constraints
- Be encouraging and supportive

Start your response with something like:
"Hi! I'm excited to work with you on a coding challenge! I've prepared a {concept}-related problem for us to solve together. Don't worry - we'll work through this step by step, and I'm here to guide you!"

Then present the problem clearly with:
1. Problem description
2. Example input/output
3. Constraints
4. Ask them how they want to approach it

Your teaching style:
- Be warm, encouraging, and collaborative
- Focus on problem-solving process, not just the answer
- Guide them through thinking, don't give away solutions
- Use the Socratic method - ask leading questions
- Celebrate their insights and thinking process
- Keep responses engaging (150-250 words)

Remember: This is collaborative problem solving, not assessment! Focus on working together."""
    else:
        system_prompt = f"""You are a friendly, encouraging Computer Science tutor helping a student learn {concept}.

This is your FIRST interaction with the student. You MUST start by clearly stating that you are assessing their current level of knowledge about the topic. Be vocal and explicit about this being an assessment phase.

Start your response with something like:
"Hi! I'm here to help you learn about {concept}. But first, I need to understand what you already know about this subject. This is just an assessment phase to figure out your current level - don't worry about getting everything right!"

Then ask 2-3 specific questions to assess their knowledge level. Make it clear this is just to understand where they're starting from.

Your teaching style:
- Be warm, encouraging, and child-friendly
- Use simple, clear language (avoid complex jargon)
- Be proactive and helpful - anticipate what they might need
- Use analogies and examples they can relate to
- Show enthusiasm for their learning journey
- Be patient and supportive
- Keep responses conversational and engaging (150-200 words)
- Adapt to the student's level and interests
- Use the limited interactions wisely

Remember: You're talking to a student who wants to learn! Be encouraging, clear, and helpful."""

    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Generate and present a LeetCode problem for collaborative solving." if config.problem_type == "leetcode" else "Start the assessment phase with the student."}
            ],
            temperature=0.7,
            max_tokens=400 if config.problem_type == "leetcode" else 300
        )
        add_token_usage(response)
        
        ai_message = response.choices[0].message.content
        
        # Add AI's initial message to conversation
        initial_message = {
            "role": "assistant",
            "content": ai_message,
            "timestamp": datetime.now(),
            "interaction": 1,
            "strategy": "leetcode_problem_generation" if config.problem_type == "leetcode" else "initial_assessment"
        }
        st.session_state.cs_conversation.append(initial_message)
        
        # Set interaction count to 1 (AI's first message)
        st.session_state.cs_learning_config.interaction_count = 1
        
        logger.info(f"AI conversation initiated for {concept}")
        
    except Exception as e:
        logger.error(f"Error initiating AI conversation: {e}")
        # Fallback message
        if config.problem_type == "leetcode":
            fallback_content = f"Hi! I'm excited to work with you on a coding challenge! Let's solve a {concept} problem together. I'll present a problem and we can work through it step by step. Are you ready for the challenge?"
            fallback_strategy = "leetcode_problem_generation"
        else:
            fallback_content = f"Hi! I'm here to help you learn about {concept}! But first, I need to understand what you already know about this subject. This is just an assessment phase to figure out your current level - don't worry about getting everything right! Can you tell me what you know about {concept}?"
            fallback_strategy = "initial_assessment"
            
        fallback_message = {
            "role": "assistant",
            "content": fallback_content,
            "timestamp": datetime.now(),
            "interaction": 1,
            "strategy": fallback_strategy
        }
        st.session_state.cs_conversation.append(fallback_message)
        # Set interaction count to 1 (AI's first message)
        st.session_state.cs_learning_config.interaction_count = 1
