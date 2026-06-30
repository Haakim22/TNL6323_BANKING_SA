from fastapi import FastAPI
from pydantic import BaseModel
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch
import spacy
import re
import os
import emoji
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

app = FastAPI(title="Malaysian Banking Sentiment & Aspect API")

print("Initializing AI Inference Engine...")

# --- PATH RESOLUTION ---
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..'))

# 1. Load DistilBERT (Targeting the highly optimized 2C model)
model_path = os.path.join(project_root, 'models', '2C_transformer_model')
print(f"Loading DistilBERT from {model_path}...")
tokenizer = DistilBertTokenizer.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path, num_labels=3)
model.eval()

# 2. Load custom spaCy NER Pipeline
ner_model_path = os.path.join(project_root, 'models', 'ner_model')
print(f"Loading custom NER model from {ner_model_path}...")
nlp = spacy.load(ner_model_path)

# 3. Initialize VADER Sentiment Analyzer
vader = SentimentIntensityAnalyzer()

class ReviewRequest(BaseModel):
    text: str

labels = {0: "Negative", 1: "Neutral", 2: "Positive"}

def clean_text(raw_text):
    """
    Transformers need context! Only remove heavy noise like URLs or HTML tags.
    Do NOT lowercase or remove punctuation for a 'cased' model.
    """
    text = re.sub(r'http\S+', '', raw_text) # Remove URLs
    return text.strip()

@app.post("/analyze")
async def analyze_review(request: ReviewRequest):
    # Clean the text before feeding it to the model
    cleaned_text = clean_text(request.text)
    
    # Step 1: Sentiment Classification via DistilBERT
    inputs = tokenizer(cleaned_text, return_tensors="pt", truncation=True, padding=True, max_length=64)
    with torch.no_grad():
        outputs = model(**inputs)
    
    prediction = torch.argmax(outputs.logits, dim=-1).item()
    confidence = torch.softmax(outputs.logits, dim=-1).max().item()
    sentiment = labels[prediction]

    # Handle low-confidence predictions due to lack of formal English review in dataset
    if confidence < 0.60:
        sentiment = "Neutral"
    
    # Step 2: Pain Point Extraction via spaCy (Runs on original text to preserve context)
    aspects = []
    doc = nlp(request.text)
    for ent in doc.ents:
        if ent.label_ == "AUTH_ASPECT":
            aspects.append(ent.text.upper() if len(ent.text) <= 3 else ent.text.title())

    # Step 3: Emoji/Emoticon Sentiment Integration
    emoji_list = [char for char in request.text if char in emoji.EMOJI_DATA]
    emoji_sentiment = "None"

    if emoji_list:
        # Solution: Analyze raw character strings directly. VADER handles standard emojis natively.
        raw_emoji_str = "".join(emoji_list)
        scores = vader.polarity_scores(raw_emoji_str)
        compound = scores['compound']
        
        # Fallback Check: For descriptive multi-word tokens like "serious face with symbols on mouth"
        if compound == 0.0:
            demojized_text = " ".join([
                emoji.demojize(e).replace(":", "").replace("_", " ") 
                for e in emoji_list
            ])
            # Intercept common angry emoji keywords VADER ignores natively
            if any(word in demojized_text for word in ["symbols", "angry", "rage", "curse", "swear", "furious"]):
                compound = -0.6
            else:
                compound = vader.polarity_scores(demojized_text)['compound']

        # Classify final emoji baseline orientation
        if compound >= 0.05:
            emoji_sentiment = "Positive"
        elif compound <= -0.05:
            emoji_sentiment = "Negative"
        else:
            emoji_sentiment = "Neutral"

        # Override low-confidence predictions using emoji signal
        if confidence < 0.75 and emoji_sentiment != "None":
            sentiment = emoji_sentiment

    return {
        "text": request.text,
        "cleaned_text_used": cleaned_text,
        "sentiment": sentiment,
        "confidence": round(confidence * 100, 2),
        "extracted_aspects": list(set(aspects)),
        "emojis_detected": emoji_list,
        "emoji_sentiment": emoji_sentiment
    }