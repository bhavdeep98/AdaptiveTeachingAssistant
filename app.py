import streamlit as st

st.set_page_config(
    page_title="Adaptive Learning Assistant",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Adaptive Learning Assistant")
st.markdown("---")

st.markdown("""
### Welcome to the Adaptive Learning Assistant!

This is an intelligent tutoring system that uses advanced AI to provide personalized learning experiences. 
The system features:

- **🔐 User Authentication**: Secure login and registration system
- **📊 Learning Dashboard**: Track your progress and performance
- **🤖 AI-Powered Tutoring**: Adaptive explanations using FeynmanGPT
- **📈 Progress Analytics**: Visual charts and performance metrics
- **🎯 Personalized Learning**: Tailored to your grade level and learning style

""")

col1, col2 = st.columns(2)

with col1:
    st.subheader("🔐 Login & Dashboard")
    st.markdown("""
    - Create an account or login
    - View your learning dashboard
    - Track your progress over time
    - Access detailed analytics
    """)
    if st.button("Go to Login", type="primary", use_container_width=True):
        st.switch_page("pages/login_dashboard.py")

with col2:
    st.subheader("🚀 Direct Learning")
    st.markdown("""
    - Skip login and start learning immediately
    - Access all learning features
    - Note: Progress won't be saved without login
    """)
    if st.button("Start Learning", use_container_width=True):
        st.switch_page("pages/learning_system.py")

st.markdown("---")
st.markdown("""
### About This System

This adaptive learning system uses **Reinforcement Learning (LinUCB)** to optimize your learning experience. 
It intelligently chooses between AI explanations and human teacher assistance to maximize your learning outcomes.

**Key Features:**
- **Smart Decision Engine**: Automatically chooses the best teaching method
- **FeynmanGPT**: AI that explains complex concepts simply
- **Progress Tracking**: Monitor your learning journey
- **Personalized Feedback**: Tailored to your understanding level
- **Cost Optimization**: Balances learning quality with resource efficiency

**Open Education Philosophy**: This system is built on the principle that high-quality education should be accessible to all students, regardless of background or ability to pay.
""")

# Footer
st.markdown("---")
st.caption("Built with Streamlit, OpenAI, and advanced machine learning algorithms.") 