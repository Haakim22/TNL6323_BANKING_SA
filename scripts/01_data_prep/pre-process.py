import pandas as pd
import re
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from deep_translator import GoogleTranslator
import os

# Download required NLTK data (runs once)
print("Downloading NLTK resources...")
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger') 

# Initialize NLP tools
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
translator = GoogleTranslator(source='auto', target='en')

# Dictionary to map common Malaysian shorthand/Manglish to English
slang_dict = {
    r"\bx\b": "not",
    r"\btak\b": "not",
    r"\btidak\b": "not",
    r"\btakleh\b": "cannot",
    r"\bsangkut\b": "stuck",
    r"\bpass\b": "password",
    r"\bpw\b": "password",
    r"\bacc\b": "account",
    r"\blog\b": "login",
    r"\bmsg\b": "message",
    r"\bproblem\b": "issue",
    r"\bprob\b": "issue"
}

def get_wordnet_pos(treebank_tag):
    """
    Map POS tag to first character used by WordNetLemmatizer.
    This ensures accurate lemmatization (e.g., verbs as verbs, nouns as nouns).
    """
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN # Default to noun

def clean_text(text):
    if not isinstance(text, str):
        return ""

    # 1. Case Normalization
    text = text.lower()

    # 2. URL Removal (Done BEFORE translation to prevent API misinterpretation)
    text = re.sub(r'http\S+|www.\S+', '', text)

    # 3. Slang & Abbreviation Standardization
    for slang, standard in slang_dict.items():
        text = re.sub(slang, standard, text)

    # 4. Selective Translation to English
    # Checks for non-ASCII (Chinese/Tamil/Emojis) OR common Malay stop words
    if re.search(r'[^\x00-\x7F]', text) or re.search(r'\b(yang|dan|ini|itu|untuk|boleh|kerana)\b', text):
        try:
            if len(text.strip()) > 0:
                text = translator.translate(text)
                text = text.lower() # Ensure text remains lowercase post-translation
        except Exception:
            # If translation fails (e.g., connection issue), keep the text as is
            pass

    # 5. Noise Removal (Remove special characters, keep letters and digits)
    text = re.sub(r'[^a-z0-9\s]', '', text)

    # 6. Tokenization
    tokens = word_tokenize(text)

    # 7. POS Tagging
    pos_tokens = nltk.pos_tag(tokens)

    # 8. Lemmatization (First) & Stop-word Removal (Second)
    cleaned_tokens = []
    for word, tag in pos_tokens:
        wordnet_pos = get_wordnet_pos(tag)
        # Lemmatize with the correct Part of Speech context
        lemmatized_word = lemmatizer.lemmatize(word, pos=wordnet_pos)
        
        # Remove stop words AFTER lemmatization
        if lemmatized_word not in stop_words:
            cleaned_tokens.append(lemmatized_word)

    # Rejoin tokens into a single cleaned string for model ingestion
    return " ".join(cleaned_tokens)

# --- Execution ---
# Dynamically locate the project root (TNL6323_BANKING_SA)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))

# Construct input (interim) and output (processed) directories
input_dir = os.path.join(project_root, 'data', 'interim')
output_dir = os.path.join(project_root, 'data', 'processed')

input_file = os.path.join(input_dir, 'cleaned_annotated_dataset.csv')
output_file = os.path.join(output_dir, 'pre_processed_dataset.csv')

# --- Execution ---
print(f"Loading data from {input_file}...")
try:
    df = pd.read_csv(input_file)
except FileNotFoundError:
    print(f"Error: Could not find {input_file}.")
    print("Ensure human verification is complete and the file is saved in data/interim/.")
    exit()

print(f"Dataset loaded. Total rows to process: {len(df)}")
print("Applying preprocessing pipeline (Translation, Slang mapping, Lemmatization)...")

# Apply the cleaning function
df['Cleaned_Text'] = df['Review_Text'].apply(clean_text)

# Save the final pre-processed dataset
os.makedirs(output_dir, exist_ok=True)
df.to_csv(output_file, index=False)

print(f"Pre-processing complete! Cleaned data saved to {output_file}")