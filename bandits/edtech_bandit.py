import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Setup for EdTech Scenario
# Load the NLP model
model = SentenceTransformer('all-MiniLM-L6-v2')
print("✅ NLP model loaded.")

# Define our actions (question formats)
actions = ["Multiple Choice", "Fill-in-the-Blank"]
n_arms = len(actions)
n_features = model.get_sentence_embedding_dimension()
n_trials = 200

# LinUCB algorithm parameters
alpha = 1.0  # Exploration parameter
A = [np.identity(n_features) for _ in range(n_arms)]
b = [np.zeros(n_features) for _ in range(n_arms)]

# 2. Define the Educational Content & Policy
# Sample questions and the optimal policy (which we want to learn)
question_bank = {
    "definition": [
        "What is the process by which plants use sunlight to create food?",
        "Define the term 'economic inflation'.",
        "Explain the concept of gravitational pull."
    ],
    "procedure": [
        "Calculate the area of a circle with a radius of 5 cm.",
        "Solve for x in the equation 2x + 5 = 15.",
        "Outline the steps to properly balance a chemical equation."
    ]
}
# Ground Truth Policy: MCQ for definitions, Fill-in-the-Blank for procedures
optimal_policy = {"definition": 0, "procedure": 1} # 0:MCQ, 1:Fill-in-the-Blank

# 3. Simulation Loop to Learn the Policy
total_reward = 0
for t in range(n_trials):
    # Get a random question context
    topic = np.random.choice(list(question_bank.keys()))
    question_text = np.random.choice(question_bank[topic])

    # Convert the text context into a numerical vector (embedding)
    context_vector = model.encode(question_text)

    # Use LinUCB to decide which question format to present
    p = np.zeros(n_arms)
    for arm in range(n_arms):
        A_inv = np.linalg.inv(A[arm])
        theta = A_inv @ b[arm]
        ucb = theta.T @ context_vector + alpha * np.sqrt(context_vector.T @ A_inv @ context_vector)
        p[arm] = ucb
    chosen_arm = np.argmax(p)
    
    # Simulate reward based on our ground truth policy
    optimal_arm = optimal_policy[topic]
    reward = 1.0 if chosen_arm == optimal_arm else 0.0

    # Update the model with the feedback
    if reward > 0:
      A[chosen_arm] += np.outer(context_vector, context_vector)
      b[chosen_arm] += reward * context_vector
      total_reward += 1

# 4. Test the Learned Policy
print("\n--- 🎓 Policy Learning Complete ---")
print(f"Total Successful Interventions (Rewards): {total_reward} out of {n_trials}")

print("\n--- 🧪 Testing the Learned Policy on New Questions ---")

# Define test questions the model has NOT seen
test_definition = "What is the capital of France?"
test_procedure = "Convert 50 degrees Celsius to Fahrenheit."

# Get their embeddings
definition_vec = model.encode(test_definition)
procedure_vec = model.encode(test_procedure)

# Predict the best format using the learned weights
theta_0 = np.linalg.inv(A[0]) @ b[0] # MCQ weights
theta_1 = np.linalg.inv(A[1]) @ b[1] # Fill-in-the-Blank weights

# The predicted format is the one with the higher score (context * weights)
pred_def = np.argmax([theta_0.T @ definition_vec, theta_1.T @ definition_vec])
pred_proc = np.argmax([theta_0.T @ procedure_vec, theta_1.T @ procedure_vec])

print(f"New Definition Question: '{test_definition}'")
print(f"  -> Recommended Format: '{actions[pred_def]}'")
print(f"  -> Correct? {'✅' if actions[pred_def] == 'Multiple Choice' else '❌'}")

print(f"\nNew Procedural Question: '{test_procedure}'")
print(f"  -> Recommended Format: '{actions[pred_proc]}'")
print(f"  -> Correct? {'✅' if actions[pred_proc] == 'Fill-in-the-Blank' else '❌'}")
