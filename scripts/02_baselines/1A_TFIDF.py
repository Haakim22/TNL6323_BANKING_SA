import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import scipy.sparse as sparse
import joblib
import os

print("=== TF-IDF KNOWLEDGE REPRESENTATION ===")

# --- PATH RESOLUTION ---
# Dynamically locate the project root (TNL6323_BANKING_SA)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))

# Construct the target input and output directories
input_dir = os.path.join(project_root, 'data', 'processed')
output_dir = os.path.join(project_root, 'models', 'baselines')

# Define the input file path
input_file = os.path.join(input_dir, 'pre_processed_dataset.csv')

# Create directory to store the matrices (creates models/baselines if missing)
os.makedirs(output_dir, exist_ok=True)

print(f"Loading data from {input_file}...")
try:
    df = pd.read_csv(input_file).dropna(subset=['Cleaned_Text', 'Final_Label'])
except FileNotFoundError:
    print(f"Error: Could not find {input_file}.")
    print("Ensure you have run pre-process.py first.")
    exit()

X = df['Cleaned_Text']
y = df['Final_Label']

# Stratified 80/20 Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("Vectorizing text to sparse TF-IDF matrices...")
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2)) 
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Save the mathematical representations and labels to disk
print(f"Saving representations to {output_dir}...")

sparse.save_npz(os.path.join(output_dir, "X_train_tfidf.npz"), X_train_tfidf)
sparse.save_npz(os.path.join(output_dir, "X_test_tfidf.npz"), X_test_tfidf)

y_train.to_csv(os.path.join(output_dir, "y_train.csv"), index=False)
y_test.to_csv(os.path.join(output_dir, "y_test.csv"), index=False)
X_test.to_csv(os.path.join(output_dir, "X_test_raw.csv"), index=False) # Keep raw text for error analysis later

joblib.dump(vectorizer, os.path.join(output_dir, "tfidf_vectorizer.pkl"))

print("Success! Sparse matrices saved. Ready for model training.")