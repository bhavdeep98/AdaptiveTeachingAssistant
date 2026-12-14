import os
import streamlit as st
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# --- Core Components ---

# Set a non-forking environment variable for tokenizers
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class LinUCB:
    """LinUCB class for making decisions between two arms."""
    def __init__(self, n_arms, dim, alpha=1.0):
        self.n_arms = n_arms
        self.dim = dim
        self.alpha = alpha
        self.A = [np.identity(dim) for _ in range(n_arms)]
        self.b = [np.zeros(dim) for _ in range(n_arms)]

    def get_ucb_scores(self, x):
        """Calculates the UCB score for each arm."""
        scores = np.zeros(self.n_arms)
        for a in range(self.n_arms):
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            p = theta.T @ x + self.alpha * np.sqrt(x.T @ A_inv @ x)
            scores[a] = p
        return scores

    def select_arm(self, x):
        """Selects the arm with the highest UCB score."""
        scores = self.get_ucb_scores(x)
        return np.argmax(scores)

    def update(self, arm, x, reward):
        """Updates the model's matrices based on the received reward."""
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x

# --- OpenAI Agent Functions ---

def get_feynman_explanation(client, concept):
    """Generates a simple explanation of a concept using the Feynman Technique."""
    prompt = f"""
    Explain the concept of '{concept}' using the Feynman Technique.
    Pretend you are teaching it to a 10th-grade student. Use simple language and analogies.
    Do not use complex jargon. Keep the explanation concise and clear.
    """
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.5,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error getting explanation from AI: {e}"

def generate_gap_questions(client, explanation):
    """Generates questions to identify knowledge gaps based on an explanation."""
    prompt = f"""
    Based on the following explanation, generate exactly 5 questions to test a student's understanding and identify knowledge gaps.
    Make 3 questions straightforward and 2 questions more challenging to probe deeper understanding.
    Return the questions as a numbered list.

    Explanation:
    ---
    {explanation}
    ---
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )
        # Parse the questions from the response
        content = response.choices[0].message.content
        questions = [q.strip() for q in content.split('\n') if q.strip() and q.strip()[0].isdigit()]
        return questions
    except Exception as e:
        st.error(f"Error generating questions: {e}")
        return []


def evaluate_answers(client, concept, questions, answers, rubric):
    """Evaluates student answers against a rubric and generates feedback."""
    qa_pairs = "\n".join([f"Q: {q}\nA: {a}" for q, a in zip(questions, answers)])
    prompt = f"""
    You are an expert evaluator. A student is learning about '{concept}'.
    Evaluate the student's answers based on the provided rubric.

    Rubric:
    ---
    {rubric}
    ---

    Questions and Student's Answers:
    ---
    {qa_pairs}
    ---

    Instructions:
    1.  Provide a short, constructive feedback summary for the student, highlighting strengths and areas for improvement.
    2.  On a new line, provide a final "Gap Score" from 0 (no understanding) to 100 (perfect understanding). The score should be an integer. Output only the integer on this line.
    """
    try:
        response = client.chat.completions.create(
            model="gpt-4-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        content = response.choices[0].message.content.strip()
        parts = content.split('\n')
        feedback = "\n".join(parts[:-1]).strip()
        score = int(parts[-1])
        return feedback, score
    except Exception as e:
        return f"Error evaluating answers: {e}", 0

# --- Streamlit UI ---

st.set_page_config(layout="wide", page_title="Adaptive Learning System")

# --- Sidebar for Settings ---
with st.sidebar:
    st.header("⚙️ System Settings")
    api_key = st.text_input("OpenAI API Key", type="password")
    client = OpenAI(api_key=api_key) if api_key else None

    st.subheader("LinUCB Parameters")
    alpha = st.slider("Alpha (Exploration)", 0.1, 5.0, 1.0, 0.1)
    lambda_val = st.slider("λ (Value of Learning)", 1, 20, 10)

    st.subheader("Cost Settings")
    cost_model = st.number_input("Cost to Ask AI Model", 0.0, 1.0, 0.05, 0.01)
    cost_teacher = st.number_input("Cost to Ask Teacher", 0.0, 5.0, 1.0, 0.1)

    st.subheader("Learning Goal")
    acceptable_score = st.slider("Acceptable Gap Score", 50, 100, 90)
    rubric = st.text_area("Evaluation Rubric", "100: All answers are correct and detailed.\n80: Answers are mostly correct but lack detail.\n60: Some key misunderstandings.\n<50: Major concepts are wrong.", height=150)


# --- Initialize Session State ---
if 'app_state' not in st.session_state:
    st.session_state.app_state = 'CONCEPT_SELECTION'
    st.session_state.embed_model = SentenceTransformer('all-MiniLM-L6-v2')
    st.session_state.ucb = None
    st.session_state.history = []
    st.session_state.turn = 0
    st.session_state.concept = ""
    st.session_state.explanation = ""
    st.session_state.questions = []
    st.session_state.context_vector = None
    st.session_state.chosen_arm = None


st.title("🧠 Adaptive Feynman Learning System")
st.markdown("This system helps you learn a concept by testing your knowledge and identifying gaps. It uses a **LinUCB** algorithm to recommend whether to ask an AI or a Human Teacher for help, but you make the final choice!")
st.divider()

# --- Main App Logic based on State ---

if st.session_state.app_state == 'CONCEPT_SELECTION':
    st.header("1. Choose a Concept to Learn")

    # --- ADDED: Documentation Expander ---
    with st.expander("ℹ️ How does the recommendation engine work?"):
        st.subheader("The LinUCB Problem Framework")
        st.markdown("""
        The system needs to make a strategic choice: ask a cheap, fast AI for an explanation, or ask an expensive, high-quality human teacher? This is framed as a "Bandit Problem".

        - **Actors**:
            - **The Student**: You! Your goal is to learn.
            - **The AI Model**: A low-cost resource with variable quality (e.g., GPT-3.5).
            - **The Human Teacher**: A high-cost, "gold-standard" resource.

        - **The Decision (Arms)**: The algorithm chooses between two "arms":
            - **Arm 0**: Ask the AI Model.
            - **Arm 1**: Ask the Human Teacher.

        - **The Optimization Goal**: The system's goal is to maximize a **Reward**. The reward formula balances the quality of learning with the cost of getting the explanation. The reward for choosing an action `a` in a context `x` is:
        $$ r_t = (\\lambda \\cdot L(a,x)) - C(a) $$
        - $C(a)$ is the **Cost** of the chosen arm (the AI is cheaper than the Teacher).
        - $L(a,x)$ is the **Learning Gain** from the arm's answer (your final score).
        - $\\lambda$ (lambda) is a crucial hyperparameter representing the **value of learning**. It answers: *"How much cost are we willing to accept to achieve a perfect learning outcome?"*

        By trying to maximize this reward, the system learns over time when the AI is "good enough" and when it's better to recommend the expensive Teacher for a guaranteed high-quality explanation.
        """)
    st.divider()

    concept_input = st.text_input("What concept would you like to learn today?")
    if st.button("Start Learning", disabled=not client or not concept_input):
        st.session_state.concept = concept_input
        st.session_state.app_state = 'INITIAL_EXPLANATION'
        st.rerun()

elif st.session_state.app_state == 'INITIAL_EXPLANATION':
    st.header(f"2. Get an Explanation for: *{st.session_state.concept}*")

    # --- LinUCB Decision Making ---
    if st.session_state.context_vector is None:
        context_vector = st.session_state.embed_model.encode(st.session_state.concept)
        st.session_state.context_vector = context_vector
    if st.session_state.ucb is None:
        st.session_state.ucb = LinUCB(n_arms=2, dim=len(st.session_state.context_vector), alpha=alpha)

    # Get recommendation from LinUCB
    scores = st.session_state.ucb.get_ucb_scores(st.session_state.context_vector)
    recommended_arm = np.argmax(scores)
    recommendation = "Ask AI Model" if recommended_arm == 0 else "Ask Teacher"

    with st.expander("🤖 System Recommendation Engine", expanded=True):
        st.info(f"**Recommendation:** Based on past performance, the system recommends you **{recommendation}**.")
        st.write("This decision is based on the following UCB (Upper Confidence Bound) scores. The agent recommends the arm with the highest score.")
        st.code(f"Score (Ask AI Model):  {scores[0]:.4f}\nScore (Ask Teacher): {scores[1]:.4f}", language="text")
        st.markdown("The score balances known performance (**exploitation**) with the potential to learn from a less-chosen option (**exploration**).")

    st.divider()
    st.subheader("Who do you want to ask for help?")

    # --- MODIFIED: Interactive Chat Interface for user choice ---
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🤖 Ask AI Model", use_container_width=True):
            st.session_state.chosen_arm = 0 # User chose AI
            with st.spinner("AI Model is generating an explanation..."):
                st.session_state.explanation = get_feynman_explanation(client, st.session_state.concept)
            st.session_state.app_state = 'SHOW_EXPLANATION'
            st.rerun()

    with col2:
        if st.button("🧑‍🏫 Ask Human Teacher", use_container_width=True):
            st.session_state.chosen_arm = 1 # User chose Teacher
            st.session_state.app_state = 'TEACHER_INPUT'
            st.rerun()

# --- NEW STATE: To handle teacher's text area input separately ---
elif st.session_state.app_state == 'TEACHER_INPUT':
    st.header("🧑‍🏫 Teacher's Input")
    st.info("The system decided a Teacher's input is best, or you chose this option.")
    st.session_state.explanation = st.text_area("Teacher, please provide your explanation here:", height=200, key="teacher_exp")
    if st.button("Submit Explanation"):
        st.session_state.app_state = 'SHOW_EXPLANATION'
        st.rerun()

# --- NEW STATE: To show the explanation before generating questions ---
elif st.session_state.app_state == 'SHOW_EXPLANATION':
    st.header("📖 The Explanation")
    chosen_source = "AI Model" if st.session_state.chosen_arm == 0 else "Human Teacher"
    st.info(f"Showing explanation from: **{chosen_source}**")
    st.markdown(st.session_state.explanation)

    if st.session_state.explanation:
        if st.button("I've read it, test my knowledge!", use_container_width=True):
            with st.spinner("Generating questions to test your knowledge..."):
                st.session_state.questions = generate_gap_questions(client, st.session_state.explanation)
            if st.session_state.questions:
                st.session_state.app_state = 'GAP_TEST'
                st.rerun()
            else:
                st.error("Could not generate questions. Please try again.")

elif st.session_state.app_state == 'GAP_TEST':
    st.header("3. ✍️ Test Your Knowledge")
    st.write("Answer the following questions to the best of your ability.")

    with st.form(key="qa_form"):
        answers = [st.text_area(f"**{i+1}. {q}**", key=f"ans_{i}") for i, q in enumerate(st.session_state.questions)]
        submitted = st.form_submit_button("Submit Answers")

    if submitted:
        # --- Evaluate and Update ---
        with st.spinner("Evaluating your answers..."):
            feedback, score = evaluate_answers(client, st.session_state.concept, st.session_state.questions, answers, rubric)
            st.session_state.feedback = feedback
            st.session_state.gap_score = score

        # --- Calculate Reward and Update LinUCB ---
        learning_gain = score / 100.0
        # The cost is based on the arm that was ACTUALLY chosen
        cost = cost_model if st.session_state.chosen_arm == 0 else cost_teacher
        reward = (lambda_val * learning_gain) - cost

        st.session_state.ucb.update(st.session_state.chosen_arm, st.session_state.context_vector, reward)
        st.session_state.turn += 1

        # --- Log History ---
        st.session_state.history.append({
            'Turn': st.session_state.turn,
            'Concept': st.session_state.concept,
            'Decision': "Ask Model" if st.session_state.chosen_arm == 0 else "Ask Teacher",
            'Cost': cost,
            'Gap Score': score,
            'Learning Gain (L)': learning_gain,
            'Reward': reward
        })

        st.session_state.app_state = 'FEEDBACK'
        st.rerun()

elif st.session_state.app_state == 'FEEDBACK':
    st.header("4. 📊 Feedback and Report")

    if st.session_state.gap_score >= acceptable_score:
        st.success(f"**Congratulations! Your score is {st.session_state.gap_score}%, which meets the goal of {acceptable_score}%.**")
    else:
        st.warning(f"**Your score is {st.session_state.gap_score}%. Let's keep working to reach the goal of {acceptable_score}%.**")

    st.subheader("Evaluation Summary")
    st.info(st.session_state.feedback)

    if st.session_state.gap_score < acceptable_score:
        if st.button("Continue Learning This Concept"):
             # Reset context vector to re-evaluate for this concept
             st.session_state.context_vector = None
             st.session_state.app_state = 'INITIAL_EXPLANATION'
             st.rerun()

    if st.button("Learn a New Concept"):
        # Reset for a new session
        st.session_state.app_state = 'CONCEPT_SELECTION'
        st.session_state.concept = ""
        st.session_state.context_vector = None # Reset context
        st.rerun()

    st.divider()
    st.subheader("Decision History")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history).set_index('Turn')
        st.dataframe(df)