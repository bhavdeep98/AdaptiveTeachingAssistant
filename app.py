import streamlit as st

st.set_page_config(
    page_title="AdaptiveEd - AI-Powered Personalized Learning",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for elegant pastel styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #e8f4f8 0%, #f0e8f4 100%);
        color: #2c3e50;
        border-radius: 15px;
        margin-bottom: 2rem;
        border: 1px solid #d6eaf8;
    }
    .feature-card {
        background: rgba(232, 244, 248, 0.3);
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 4px solid #a8dadc;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(168, 218, 220, 0.2);
        backdrop-filter: blur(10px);
    }
    .phase-card {
        background: rgba(240, 232, 244, 0.4);
        padding: 1.5rem;
        border-radius: 12px;
        margin: 1rem 0;
        border: 1px solid #e8daef;
        backdrop-filter: blur(10px);
    }
    .stats-box {
        background: rgba(255, 255, 255, 0.8);
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(168, 218, 220, 0.15);
        border: 1px solid #f8f9fa;
        backdrop-filter: blur(10px);
    }
    .cta-section {
        background: linear-gradient(135deg, #fdeaa7 0%, #f7dc6f 100%);
        color: #2c3e50;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin: 2rem 0;
        border: 1px solid #f4d03f;
    }
    
    /* Dark mode compatibility */
    @media (prefers-color-scheme: dark) {
        .main-header {
            background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%);
            color: #ecf0f1;
            border: 1px solid #4a6741;
        }
        .feature-card {
            background: rgba(44, 62, 80, 0.6);
            border-left: 4px solid #7fb3d3;
            color: #ecf0f1;
        }
        .phase-card {
            background: rgba(52, 73, 94, 0.6);
            border: 1px solid #5d6d7e;
            color: #ecf0f1;
        }
        .stats-box {
            background: rgba(44, 62, 80, 0.7);
            border: 1px solid #5d6d7e;
            color: #ecf0f1;
        }
        .cta-section {
            background: linear-gradient(135deg, #f39c12 0%, #e67e22 100%);
            color: #2c3e50;
        }
    }
</style>
""", unsafe_allow_html=True)

# Header Section
st.markdown("""
<div class="main-header">
    <h1>🎯 AdaptiveEd</h1>
    <h3>AI-Powered Personalized Learning</h3>
    <p><em>Intelligent intermediary transforming classroom education</em></p>
</div>
""", unsafe_allow_html=True)

# Value Proposition
st.markdown("""
## 🚀 Revolutionizing Personalized Education

**AdaptiveEd** is a cutting-edge platform that acts as an intelligent intermediary in the classroom ecosystem, seamlessly connecting students, teachers, and AI agents. Whether learning new concepts, practicing problems, or seeking clarification, our system intelligently manages student support through advanced machine learning algorithms.
""")

# Three Core Phases
st.markdown("## 🎯 How AdaptiveEd Works")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="phase-card">
        <h4>📚 Learning Phase</h4>
        <p><strong>Three Supportive Learning Approaches</strong></p>
        <ul>
            <li><strong>Plan:</strong> Top-down structured learning path</li>
            <li><strong>Dive Deep:</strong> Bottom-up comprehensive exploration</li>
            <li><strong>Ask Questions:</strong> Supportive, curiosity-driven dialogue</li>
            <li>Natural conversation with adaptive AI teacher</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="phase-card">
        <h4>🎯 Assessment Phase</h4>
        <p><strong>Intelligent Teaching Decisions</strong></p>
        <ul>
            <li>Smart intervention selection in real-time</li>
            <li>Three teaching modes: Continue, Scaffold, Challenge</li>
            <li>Adapts to your responses and understanding</li>
            <li>Conversation-based knowledge evaluation</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="phase-card">
        <h4>📊 Session Summary</h4>
        <p><strong>Learning Session Insights</strong></p>
        <ul>
            <li>Summary of long study sessions</li>
            <li>Tracks what topics you explored</li>
            <li>Shows how you interacted and progressed</li>
            <li>Generates flashcards for key concepts</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

# Unique Value Proposition
st.markdown("---")
st.markdown("## ⭐ What Makes AdaptiveEd Unique")

col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div class="feature-card">
        <h4>🧠 Contextual Learning Intelligence</h4>
        <p>We use contextual arm bandits - AI that learns from every interaction to choose the best teaching approach. Unlike static systems, our AI remembers what works and continuously improves decisions to continue, support, or challenge you.</p>
    </div>
    
    <div class="feature-card">
        <h4>💬 Immediate Personal Feedback</h4>
        <p>Get instant, personalized responses tailored to your exact needs. Our AI teacher provides immediate feedback on your thinking, adapts explanations to your learning style, and offers personalized guidance at every step.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <h4>📚 Flexible Learning Paths</h4>
        <p>Choose your approach: structured top-down planning, comprehensive bottom-up exploration, or curiosity-driven questioning. Each path adapts to how you learn best.</p>
    </div>
    
    <div class="feature-card">
        <h4>🎯 Conversation-Based Assessment</h4>
        <p>Move beyond static tests with engaging conversations that naturally assess your understanding while extending sessions based on your engagement and learning progress.</p>
    </div>
    """, unsafe_allow_html=True)



# Call to Action
st.markdown("""
<div class="cta-section">
    <h2>🚀 Start Your Personalized Learning Journey</h2>
    <p>Experience the future of education with AI-powered personalization that adapts to your unique learning style.</p>
</div>
""", unsafe_allow_html=True)

# Action Buttons
col1, col2, col3 = st.columns([1, 1, 1])

with col2:
    if st.button("🔐 Login and Start Learning", type="primary", use_container_width=True):
        st.switch_page("pages/login_dashboard.py")

# Educational Philosophy
st.markdown("---")
st.markdown("""
## 🌟 Our Educational Philosophy

**AdaptiveEd** is built on the principle that high-quality, personalized education should be accessible to all students, regardless of background or ability to pay. We believe that:

- Every student learns differently and deserves individualized attention
- AI can enhance, not replace, human teaching by providing intelligent support
- Real-time adaptation creates more effective learning experiences
- Open access to advanced educational technology drives global progress

**Innovation Foundation**: Our system creates intelligent, adaptive learning experiences that understand your unique needs, providing personalized support and enabling educational success for every learner.
""")

 