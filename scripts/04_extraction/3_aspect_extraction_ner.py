import spacy
from spacy.pipeline import EntityRuler
import pandas as pd
import os

print("=== Aspect-Based Extraction (NER) ===")

# --- PATH RESOLUTION ---
# Dynamically locate the project root (TNL6323_BANKING_SA)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))

# Construct the output path for the NER model
model_save_dir = os.path.join(project_root, 'models', 'ner_model')

# 1. Load the base English NLP model
print("Loading spaCy NLP pipeline...")
nlp = spacy.load("en_core_web_sm")

# 2. Build the Custom Entity Ruler for Malaysian Banking
print("Injecting custom authentication EntityRuler...")
# Ensure we add it before the standard NER so our rules take priority
ruler = nlp.add_pipe("entity_ruler", before="ner")

# Define the specific aspects we want to extract (accounting for Manglish/slang)
auth_patterns = [
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "otp"}]},
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "tac"}]},
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "pin"}]},
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "password"}]},
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "passcode"}]},
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "face"}, {"LOWER": "id"}]},
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "fingerprint"}]},
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "biometric"}]},
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "login"}]},
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "log"}, {"LOWER": "in"}]},
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "secure2u"}]}, # Maybank specific
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "update"}]},
    {"label": "AUTH_ASPECT", "pattern": [{"LOWER": "sms"}]}
]

# Add the patterns to the ruler
ruler.add_patterns(auth_patterns)

# 3. Define the Extraction Function
def extract_pain_points(text):
    """
    Parses the text and returns a list of extracted authentication aspects.
    """
    doc = nlp(text)
    aspects = []
    
    # Check for our custom entities
    for ent in doc.ents:
        if ent.label_ == "AUTH_ASPECT":
            # Title-case it for clean display (e.g., "otp" -> "OTP")
            aspects.append(ent.text.upper() if len(ent.text) <= 3 else ent.text.title())
            
    # Remove duplicates if the user said "OTP" twice
    return list(set(aspects))

# --- Testing the Pipeline on Sample Data ---

# These are realistic examples of the negative reviews from your dataset
sample_reviews = [
    "Tired of this app. The TAC took forever to arrive today.",
    "Great update but now my face id is completely broken and I cannot log in.",
    "Why does it keep asking for password when I already set up fingerprint?",
    "Stuck at the login screen. No SMS received."
]

print("\n" + "="*50)
print("TESTING NER EXTRACTION ON NEGATIVE REVIEWS")
print("="*50)

for review in sample_reviews:
    extracted = extract_pain_points(review)
    print(f"\nReview: '{review}'")
    if extracted:
        print(f"--> Extracted Pain Point(s): {extracted}")
    else:
        print("--> Extracted Pain Point(s): None detected.")

# --- EXPORTING THE PIPELINE ---
print("\n" + "="*50)
print("EXPORTING SPACY PIPELINE")
print("="*50)

os.makedirs(model_save_dir, exist_ok=True)
nlp.to_disk(model_save_dir)

print(f"Success! Custom NER model exported to {model_save_dir}")
print("Your web app can now load this directly using spacy.load()")