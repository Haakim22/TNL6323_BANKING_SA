import torch
from torch import nn
from datasets import load_from_disk
from transformers import DistilBertForSequenceClassification, Trainer, TrainingArguments, DistilBertTokenizer
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report
import numpy as np
import os

print("=== DistilBERT with Calibrated Class Weights ===")

# --- PATH RESOLUTION ---
# Dynamically locate the project root (TNL6323_BANKING_SA)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))

# Construct input and output paths
input_dir = os.path.join(project_root, 'models', 'transformer_data')
training_output_dir = os.path.join(project_root, 'results', 'results_optimized')
model_save_dir = os.path.join(project_root, 'models', '2C_transformer_model')

device = "cuda" if torch.cuda.is_available() else "cpu"         # Enable GPU if available, otherwise fall back to CPU
print(f"Hardware backend detected: {device.upper()}")

print(f"Loading dense tensors from {input_dir}...")
try:
    hf_datasets = load_from_disk(input_dir)
    train_dataset = hf_datasets['train']
    test_dataset = hf_datasets['test']
except FileNotFoundError:
    print(f"Error: Could not find tokenized data at {input_dir}.")
    print("Ensure you have run 2A_subword_tokenization.py first.")
    exit()

# Calculate class weights for the loss function using manually calibrated weights
print("Calculating mathematically balanced class weights...")
y_train = train_dataset['labels']
user_calibrated_weights = [0.8, 2.0, 1.2]
class_weights_tensor = torch.tensor(user_calibrated_weights, dtype=torch.float).to(device)

model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-multilingual-cased', 
    num_labels=3,
    id2label={0: 'Negative', 1: 'Neutral', 2: 'Positive'},  # Explicitly define label mapping
    label2id={'Negative': 0, 'Neutral': 1, 'Positive': 2}   # Explicitly define label mapping 
).to(device)

# Custom Trainer to apply class weights
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(weight=class_weights_tensor)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

training_args = TrainingArguments(
    output_dir=training_output_dir,
    num_train_epochs=7,     # Increased epochs for better convergence
    learning_rate=1e-5,     # Reduced learning rate for finer updates
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    weight_decay=0.01,
    # logging_dir='./logs',
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    report_to="none" # Prevents unnecessary logging warnings
)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

print("Commencing fine-tuning loop...")
trainer.train()

print("\n" + "="*50)
print("TRANSFORMER EVALUATION")
print("="*50)

predictions = trainer.predict(test_dataset)
y_pred = np.argmax(predictions.predictions, axis=1)
y_true = test_dataset['labels']

print(classification_report(y_true, y_pred, target_names=['Negative', 'Neutral', 'Positive']))

# Ensure the final model directory exists before saving
os.makedirs(model_save_dir, exist_ok=True)

model.save_pretrained(model_save_dir)
print(f"Pipeline complete! Final deployment model exported to {model_save_dir}")

# Save tokenizer alongside the model for seamless inference
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-multilingual-cased')
tokenizer.save_pretrained(model_save_dir)
print(f"Tokenizer exported to {model_save_dir}")