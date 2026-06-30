import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizer
from datasets import Dataset, DatasetDict
import os

print("=== SUBWORD TOKENIZATION (DENSE TENSORS) ===")

# --- PATH RESOLUTION ---
# Dynamically locate the project root (TNL6323_BANKING_SA)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))

# Construct input and output paths
input_file = os.path.join(project_root, 'data', 'processed', 'pre_processed_dataset.csv')
output_dir = os.path.join(project_root, 'models', 'transformer_data')

print(f"Loading data from {input_file}...")
try:
    df = pd.read_csv(input_file).dropna(subset=['Review_Text', 'Final_Label'])
except FileNotFoundError:
    print(f"Error: Could not find {input_file}.")
    print("Ensure you have run pre-process.py first.")
    exit()

# Integer encode for transformer targets
label_mapping = {'Negative': 0, 'Neutral': 1, 'Positive': 2}
df['Encoded_Label'] = df['Final_Label'].map(label_mapping)

X = df['Review_Text'].tolist()
y = df['Encoded_Label'].tolist()

# Stratified 80/20 Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

print("Converting sequences to dense tensors via DistilBERT Tokenizer...")
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-multilingual-cased')

# Tokenize into dictionaries
train_encodings = tokenizer(X_train, truncation=True, padding='max_length', max_length=64)
test_encodings = tokenizer(X_test, truncation=True, padding='max_length', max_length=64)

# Build Hugging Face Dataset objects
train_dataset = Dataset.from_dict({'input_ids': train_encodings['input_ids'], 
                                   'attention_mask': train_encodings['attention_mask'], 
                                   'labels': y_train})
test_dataset = Dataset.from_dict({'input_ids': test_encodings['input_ids'], 
                                  'attention_mask': test_encodings['attention_mask'], 
                                  'labels': y_test})

# Combine and save to disk
hf_datasets = DatasetDict({'train': train_dataset, 'test': test_dataset})

# Ensure the target directory exists before saving
os.makedirs(output_dir, exist_ok=True)

hf_datasets.save_to_disk(output_dir)

print(f"Success! Dense tensors saved to {output_dir}. Ready for deep learning.")