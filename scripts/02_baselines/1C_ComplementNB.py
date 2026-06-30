import pandas as pd
import scipy.sparse as sparse
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

print("=== Complement Naive Bayes ===")

# --- PATH RESOLUTION ---
# Dynamically locate the project root (TNL6323_BANKING_SA)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))

# The directory where TF-IDF saved the matrices and where we will save this model
baseline_dir = os.path.join(project_root, 'models', 'baselines')

print(f"Loading TF-IDF sparse matrices from {baseline_dir}...")

try:
    X_train_tfidf = sparse.load_npz(os.path.join(baseline_dir, "X_train_tfidf.npz"))
    X_test_tfidf = sparse.load_npz(os.path.join(baseline_dir, "X_test_tfidf.npz"))
    y_train = pd.read_csv(os.path.join(baseline_dir, "y_train.csv"))['Final_Label']
    y_test = pd.read_csv(os.path.join(baseline_dir, "y_test.csv"))['Final_Label']
    X_test_raw = pd.read_csv(os.path.join(baseline_dir, "X_test_raw.csv"))['Cleaned_Text']
except FileNotFoundError:
    print(f"Error: Could not find training data in {baseline_dir}.")
    print("Ensure you have run 1A_TFIDF.py first.")
    exit()

print("Training Complement Naive Bayes model (optimized for imbalance)...")
# Initialize the imbalance-friendly model
nb_classifier = ComplementNB()
nb_classifier.fit(X_train_tfidf, y_train)

# Save the trained model so the web app can use it for inference later
model_output_path = os.path.join(baseline_dir, "complement_nb_model.pkl")
joblib.dump(nb_classifier, model_output_path)
print(f"Model successfully saved to {model_output_path}")

# Evaluation
print("\n" + "="*50)
print("BASELINE MODEL EVALUATION")
print("="*50)
y_pred = nb_classifier.predict(X_test_tfidf)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print(classification_report(y_test, y_pred, target_names=['Negative', 'Neutral', 'Positive']))

# Failure Cases
results_df = pd.DataFrame({'Text': X_test_raw, 'Actual': y_test, 'Predicted': y_pred})
misclassified = results_df[results_df['Actual'] != results_df['Predicted']]

print("\n--- Sample Failure Cases for Report Discussion ---")
for index, row in misclassified.sample(n=min(3, len(misclassified)), random_state=42).iterrows():
    print(f"Text: {row['Text']}\nActual: {row['Actual']} | Predicted: {row['Predicted']}\n")