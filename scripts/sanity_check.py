from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch

print("Loading model directly from disk...")
model_path = "./saved_transformer_model"
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-multilingual-cased')
model = DistilBertForSequenceClassification.from_pretrained(model_path)
model.eval()

# Let's test "cleaned" sentences similar to what your model actually trained on
texts = [
    "love new ui smooth",                # A cleaned positive review
    "easy use parking",                  # A cleaned positive review
    "how change secure2u new phone",     # A cleaned neutral review
    "tac sms take 10 minute bad"         # A cleaned negative review
]

labels = {0: "Negative", 1: "Neutral", 2: "Positive"}

print("\n--- RAW LOGIT OUTPUT ---")
for text in texts:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=64)
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Get the raw percentage probabilities for [Negative, Neutral, Positive]
    probs = torch.softmax(outputs.logits, dim=-1)[0]
    pred = torch.argmax(outputs.logits, dim=-1).item()
    
    print(f"\nText: '{text}'")
    print(f"Prediction: {labels[pred]}")
    print(f"Confidence Breakdown -> Neg: {probs[0]*100:.1f}% | Neu: {probs[1]*100:.1f}% | Pos: {probs[2]*100:.1f}%")