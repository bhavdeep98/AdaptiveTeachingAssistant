import os
import streamlit as st
import numpy as np
import pandas as pd
import re # Import regular expressions
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# --- Core Components ---

os.environ["TOKENIZERS_PARALLELISM"] = "false"

class LinUCB:
    """LinUCB class for making decisions between two arms."""
    def __init__(self, n_arms, dim, alpha=1.0):
        self.n_arms, self.dim, self.alpha = n_arms, dim, alpha
        self.A = [np.identity(dim) for _ in range(n_arms)]
        self.b = [np.zeros(dim) for _ in range(n_arms)]

    def get_ucb_scores(self, x):
        scores = np.zeros(self.n_arms)
        for a in range(self.n_arms):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            p = theta.T @ x + self.alpha * np.sqrt(x.T @ A_inv @ x)
            scores[a] = p
        return scores

    def select_arm(self, x):
        return np.argmax(self.get_ucb_scores(x))

    def update(self, arm, x, reward):
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x

# --- OpenAI Agent Functions ---

def get_feynman_explanation(client, concept, previous_feedback=""):
    """Generates a structured explanation using the improved Feynman prompt."""
    context_prompt = ""
    if previous_feedback:
        context_prompt = f"""
        <prior_feedback>
        The student previously struggled with this topic. Here is the feedback from their last attempt. Pay special attention to clarifying these specific points of confusion in your new explanation.
        Feedback: {previous_feedback}
        </prior_feedback>
        """

    prompt = f"""
    You are FeynmanGPT, an elite educational AI that transforms complex concepts into crystal-clear explanations. Your explanations are so good that students remember them months later and can teach them to others.

    <mission>
    Create an explanation of "{concept}" that a 10th grader with zero background knowledge can understand, remember, and teach back to a friend within 5 minutes.
    </mission>
    {context_prompt}
    <output_format>
    Structure your response exactly like this:

    🧠 **CORE IDEA**
    [One punchy sentence that captures the essence - no jargon allowed]

    🔗 **MENTAL MODEL**
    [A vivid analogy using something from their daily life - think Netflix, Instagram, gaming, sports, cooking]

    ⚙️ **THE PROCESS**
    Step 1: [What happens first - use action words]
    Step 2: [What happens next - be specific]
    Step 3: [The final result - make it concrete]

    🎯 **REAL-WORLD EXAMPLE**
    [A specific example they can picture in their head - use names, numbers, colors, sizes]

    ❌ **WHAT PEOPLE GET WRONG**
    [The #1 misconception - address it head-on]

    💡 **WHY YOU CARE**
    [Connect to their world - money, grades, relationships, future, survival]
    </output_format>

    <quality_standards>
    CRITICAL REQUIREMENTS:
    - Use zero jargon - if a 13-year-old couldn't understand it, rewrite it
    - Every analogy must connect to Gen Z experiences (apps, games, social media, streaming)
    - Keep each section to 2-3 sentences maximum
    - Test: Could they explain this concept back to their friend after one read?
    </quality_standards>

    Now explain "{concept}" following this exact structure and style.
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo", messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error getting explanation from AI: {e}"

def generate_gap_questions(client, explanation):
    """Generates questions to identify knowledge gaps based on an explanation."""
    prompt = f"Based on the following explanation, generate exactly 5 questions to test a student's understanding and identify knowledge gaps. Make 3 questions straightforward and 2 more challenging to probe deeper. Return the questions as a numbered list.\n\nExplanation:\n---\n{explanation}\n---"
    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo", messages=[{"role": "user", "content": prompt}]
        )
        content = response.choices[0].message.content
        return [q.strip() for q in content.split('\n') if q.strip() and q.strip()[0].isdigit()]
    except Exception as e:
        st.error(f"Error generating questions: {e}")
        return []

def get_detailed_feedback_on_answer(client, question, answer, rubric):
    """Provides detailed feedback for a single answer."""
    prompt = f"A student was asked the following question:\nQ: {question}\n\nTheir answer was:\nA: {answer}\n\nBased on the rubric below, provide short, constructive, and specific feedback for *this answer only*. Do not give a score.\n\nRubric:\n{rubric}"
    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo", messages=[{"role": "user", "content": prompt}], temperature=0.4
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error getting feedback: {e}"

def calculate_final_score_from_chat(client, concept, chat_history_str, rubric):
    """Calculates a final score and summary based on the entire feedback conversation."""
    prompt = f"""
    You are an expert evaluator reviewing a student's learning session about '{concept}'.
    The following is a transcript of their conversation with a Feedback Agent, where they discussed their initial answers.
    Your task is to assess their final level of understanding based on this entire conversation.

    **Rubric:**
    {rubric}

    **Conversation Transcript:**
    {chat_history_str}

    **Instructions:**
    1. Provide a final, concise feedback summary based on the student's progress during the chat.
    2. On a new line, output ONLY the integer representing the final Gap Score (0–100). Do NOT include any text or labels like "Score:", just the numeric value.
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo", messages=[{"role": "user", "content": prompt}], temperature=0.2
        )
        content = response.choices[0].message.content.strip()
        parts = content.split('\n')

        feedback = "\n".join(parts[:-1]).strip()
        last_line = parts[-1]

        score_search = re.findall(r'\d+', last_line)
        if score_search:
            # TODO: This evaluation is subjective and based on the LLM's interpretation.
            # Revisit to implement a more robust, rubric-driven scoring mechanism that is less prone to conversational variance.
            score = int(score_search[-1])
        else:
            score = 0

        return feedback, score
    except Exception as e:
        return f"Error calculating final score: {e}", 0

# --- Streamlit UI ---

st.set_page_config(layout="wide", page_title="Advanced Adaptive Learning System")

# --- Sidebar for Settings ---
with st.sidebar:
    st.header("⚙️ System Settings")
    api_key = st.text_input("OpenAI API Key", type="password")
    client = OpenAI(api_key=api_key) if api_key else None

    st.subheader("LinUCB Parameters")
    alpha = st.slider("Alpha (α)", 0.1, 5.0, 1.0, 0.1)
    st.caption("Controls exploration. Higher alpha encourages the system to try the less-chosen option to see if it's better.")

    lambda_val = st.slider("Lambda (λ)", 1, 20, 10)
    st.caption("Represents the 'value of learning'. A higher lambda means the system will heavily prioritize high-quality answers from the Teacher, even if it costs more.")

    st.subheader("Cost Settings")
    cost_model = st.number_input("Cost to Ask AI Model", 0.0, 1.0, 0.05, 0.01)
    st.caption("The cost assigned when the system chooses the AI model to provide an explanation.")
    cost_teacher = st.number_input("Cost to Ask Teacher", 0.0, 5.0, 1.0, 0.1)
    st.caption("The high cost assigned when the system decides it needs a human Teacher's expertise.")

    st.subheader("Learning Goal")
    acceptable_score = st.slider("Acceptable Gap Score", 50, 100, 90)
    rubric = st.text_area("Evaluation Rubric", "100: All concepts are fully understood and can be explained with nuance.\n80: Core concepts are correct, minor details might be shaky.\n60: Some key misunderstandings remain.\n<50: Major concepts are still unclear.", height=150)

# --- Initialize Session State ---
if 'app_state' not in st.session_state:
    st.session_state.app_state = 'WELCOME'
    st.session_state.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    st.session_state.ucb = None
    st.session_state.history = []
    st.session_state.turn = 0
    st.session_state.last_feedback_summary = ""

# --- Main App Logic ---

if st.session_state.app_state == 'WELCOME':
    st.title("🚀 Welcome to the Adaptive Learning System")
    st.markdown("### An AI-powered tutor that learns how to teach you best.")
    st.info("""
    This application is an intelligent tutoring system designed to optimize your learning experience. It features a smart decision engine that chooses the best way to teach you a concept—either by using a powerful AI agent or by requesting help from a human teacher. It then tests your knowledge, identifies gaps in your understanding, and provides a personalized feedback loop to help you master any topic.
    """)
    if st.button("▶️ Try Me!", type="primary"):
        st.session_state.app_state = 'CONCEPT_SELECTION'
        st.rerun()

elif st.session_state.app_state == 'CONCEPT_SELECTION':
    st.header("1. Choose a Concept to Learn")
    
    concept_input = st.text_input("What concept would you like to learn today?", key="concept_input")
    
    with st.container(border=True):
        st.subheader("How This System Works")

        cols = st.columns(2)
        with cols[0]:
            st.markdown("""
            #### The Problem
            Not every student learns the same way, and not every question requires a human expert. Our system addresses a core challenge in education: **When should a student use an AI tutor, and when is it better to ask a human teacher?**

            #### The Actors
            - **The Student (You!):** The learner at the center of the experience.
            - **The AI Agent:** An advanced AI (FeynmanGPT) that provides clear, memorable explanations. It's fast and cheap but might not be perfect.
            - **The Teacher:** A human expert who provides gold-standard explanations at a higher "cost."

            #### How It Learns
            The system uses a **Reinforcement Learning** algorithm (`LinUCB`) to make its decision. With every topic you learn, it gets smarter. It learns a policy to balance the **cost** of asking the teacher against the **learning gain** you achieve. The goal is to maximize your learning efficiently.
            """)
        with cols[1]:
            st.markdown("""
            #### You Are in Control
            The parameters in the sidebar let you control the system's brain:
            - **Alpha (α):** Controls how much the system "explores" new teaching strategies.
            - **Lambda (λ):** Tells the system how much you value a perfect explanation from a teacher. A higher `λ` makes the system prioritize quality over cost.

            #### The Feynman Technique
            Currently, our AI agent uses the **Feynman Technique** for learning. This involves breaking down a concept into simple terms as if you were teaching it to a child. This method is incredibly effective at revealing knowledge gaps. We're adding other scientifically-proven learning techniques soon!

            #### Future Vision: The Parent Actor
            We plan to introduce a **Parent Actor** into the ecosystem. This will provide a dedicated dashboard for parents to view metrics on student and teacher performance. We will track the history of topics learned, create concept maps to visualize progress, and use human-curated feedback to ensure the most effective and supportive learning journey for every student.
            """)
    st.divider()

    if st.button("Start Learning", disabled=not client or not concept_input):
        st.session_state.concept = concept_input
        st.session_state.app_state = 'INITIAL_EXPLANATION'
        st.session_state.chat_history = []
        st.rerun()

    st.markdown("###### Or, pick a suggested topic:")
    suggested_topics = ["Newton's First Law of Motion", "Compound Interest", "Photosynthesis"]
    topic_cols = st.columns(len(suggested_topics))
    for i, topic in enumerate(suggested_topics):
        if topic_cols[i].button(topic):
            st.session_state.concept = topic
            st.session_state.app_state = 'INITIAL_EXPLANATION'
            st.session_state.chat_history = []
            st.rerun()

elif st.session_state.app_state == 'INITIAL_EXPLANATION':
    st.header(f"2. Initial Explanation for: *{st.session_state.concept}*")
    context_vector = st.session_state.embed_model.encode(st.session_state.concept)
    if st.session_state.ucb is None:
        st.session_state.ucb = LinUCB(n_arms=2, dim=len(context_vector), alpha=alpha)
    arm = st.session_state.ucb.select_arm(context_vector)
    st.session_state.chosen_arm = arm
    decision = "Ask AI Model" if arm == 0 else "Ask Teacher"

    with st.expander("Decision Engine Details", expanded=False):
        scores = st.session_state.ucb.get_ucb_scores(context_vector)
        st.info(f"**Decision:** The system chose to **{decision}**.")
        st.write(f"UCB Score (Ask Model): `{scores[0]:.4f}`", f"UCB Score (Ask Teacher): `{scores[1]:.4f}`")

    if decision == "Ask AI Model":
        with st.spinner("FeynmanGPT is crafting the perfect explanation..."):
            st.session_state.explanation = get_feynman_explanation(client, st.session_state.concept, st.session_state.get("last_feedback_summary", ""))
        st.info("The AI Model has generated the following explanation:")
        st.markdown(st.session_state.explanation)
    else: # Ask Teacher
        st.info("The system decided a Teacher's input is best.")
        st.session_state.explanation = st.text_area("Teacher, please provide your explanation here:", height=200, key="teacher_exp")

    if st.session_state.explanation:
        if st.button("I've read it, test my knowledge!"):
            with st.spinner("Generating questions..."):
                st.session_state.questions = generate_gap_questions(client, st.session_state.explanation)
            if st.session_state.questions:
                st.session_state.app_state = 'GAP_TEST'
                st.rerun()

elif st.session_state.app_state == 'GAP_TEST':
    st.header("3. ✍️ Test Your Knowledge")
    st.write("Answer the following questions to the best of your ability.")
    with st.form(key="qa_form"):
        answers = [st.text_area(f"**{i+1}. {q}**", key=f"ans_{i}") for i, q in enumerate(st.session_state.questions)]
        submitted = st.form_submit_button("Submit for Feedback")

    if submitted:
        st.session_state.answers = answers
        st.session_state.detailed_feedback = []
        with st.spinner("Analyzing each of your answers..."):
            for q, a in zip(st.session_state.questions, st.session_state.answers):
                feedback = get_detailed_feedback_on_answer(client, q, a, rubric)
                st.session_state.detailed_feedback.append(feedback)
        st.session_state.app_state = 'FEEDBACK_CHAT'
        st.rerun()

elif st.session_state.app_state == 'FEEDBACK_CHAT':
    st.header("4. 💬 Chat with the Feedback Agent")
    st.info("Review your feedback below. If you have questions or want to clarify something, chat with the agent at the bottom!")

    for i, (q, a, f) in enumerate(zip(st.session_state.questions, st.session_state.answers, st.session_state.detailed_feedback)):
        with st.container(border=True):
            st.markdown(f"**Question {i+1}:** {q}")
            st.text_input("Your Answer:", value=a, disabled=True, key=f"ans_disp_{i}")
            st.success(f"**Feedback:** {f}")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask about your feedback..."):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                full_context = f"A student is learning about '{st.session_state.concept}'. They answered some questions and received feedback. Now they are asking for clarification.\n\n"
                full_context += "\n\n".join([f"Q: {q}\nA: {a}\nInitial Feedback: {f}" for q, a, f in zip(st.session_state.questions, st.session_state.answers, st.session_state.detailed_feedback)])
                full_context += "\n\n---\nPrevious Chat:\n"
                full_context += "\n".join([f"{m['role']}: {m['content']}" for m in st.session_state.chat_history])

                response = client.chat.completions.create(
                    model="gpt-4-turbo",
                    messages=[
                        {"role": "system", "content": f"You are a friendly and encouraging feedback agent. Your goal is to help the student understand their mistakes based on this context:\n{full_context}"},
                        {"role": "user", "content": prompt}
                    ]
                )
                ai_response = response.choices[0].message.content
                st.markdown(ai_response)
        st.session_state.chat_history.append({"role": "assistant", "content": ai_response})

    if st.button("I'm done chatting, calculate my final score"):
        chat_transcript = "\n".join([f"{m['role']}: {m['content']}" for m in st.session_state.chat_history])
        with st.spinner("Calculating final score based on your discussion..."):
            final_feedback, final_score = calculate_final_score_from_chat(client, st.session_state.concept, chat_transcript, rubric)

        learning_gain = final_score / 100.0
        cost = cost_model if st.session_state.chosen_arm == 0 else cost_teacher
        reward = (lambda_val * learning_gain) - cost
        st.session_state.ucb.update(st.session_state.chosen_arm, st.session_state.embed_model.encode(st.session_state.concept), reward)
        st.session_state.turn += 1
        st.session_state.last_feedback_summary = final_feedback

        st.session_state.history.append({
            'Turn': st.session_state.turn, 'Concept': st.session_state.concept,
            'Decision': "Ask Model" if st.session_state.chosen_arm == 0 else "Ask Teacher",
            'Cost': cost, 'Final Score': final_score, 'Learning Gain (L)': learning_gain, 'Reward': f"{reward:.2f}"
        })

        st.session_state.final_score = final_score
        st.session_state.final_feedback = final_feedback
        st.session_state.app_state = 'FINAL_REPORT'
        st.rerun()

elif st.session_state.app_state == 'FINAL_REPORT':
    st.header("5. 📊 Final Report")
    score = st.session_state.final_score
    if score >= acceptable_score:
        st.success(f"**Excellent! Your final score is {score}%, which meets the goal of {acceptable_score}%.**")
    else:
        st.warning(f"**Your final score is {score}%. Good progress, but still room to improve!**")

    st.subheader("Final Evaluation Summary")
    st.info(st.session_state.final_feedback)

    if score < acceptable_score:
        if st.button("Continue Learning This Concept"):
             st.session_state.app_state = 'INITIAL_EXPLANATION' # Loop back to refine
             st.rerun()

    if st.button("Learn a New Concept"):
        st.session_state.app_state = 'WELCOME'
        st.session_state.last_feedback_summary = ""
        st.rerun()

    st.divider()
    st.subheader("Decision History")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history).set_index('Turn')
        st.dataframe(df)
