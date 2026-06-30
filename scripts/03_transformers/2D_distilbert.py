import torch
import torch.nn.functional as F
from torch import nn
from datasets import load_from_disk
from transformers import DistilBertForSequenceClassification, Trainer, TrainingArguments, DistilBertTokenizer
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report
import numpy as np
import os

print("=== DistilBERT with Focal Loss and Layer Freezing ===")

# --- PATH RESOLUTION ---
# Dynamically locate the project root (TNL6323_BANKING_SA)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))

# Construct input and output paths
input_dir = os.path.join(project_root, 'models', 'transformer_data')
training_output_dir = os.path.join(project_root, 'results', 'results_optimized')
model_save_dir = os.path.join(project_root, 'models', '2D_transformer_model')

device = "cuda" if torch.cuda.is_available() else "cpu"     # Enable GPU if available, otherwise fall back to CPU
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

# 1. Calculate base class weights
print("Calculating mathematically balanced class weights...")
y_train = train_dataset['labels']
weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
class_weights_tensor = torch.tensor(weights, dtype=torch.float).to(device)

print("Initializing DistilBERT architecture...")
model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-multilingual-cased', 
    num_labels=3,
    id2label={0: 'Negative', 1: 'Neutral', 2: 'Positive'},
    label2id={'Negative': 0, 'Neutral': 1, 'Positive': 2}
).to(device)

# 2. Layer Freezing
# Freeze the embedding layer and the first 4 (out of 6) transformer blocks -> retain general language knowledge and only fine-tunes final layers
print("Applying layer freezing to prevent catastrophic forgetting...")
for param in model.distilbert.embeddings.parameters():
    param.requires_grad = False
for layer in model.distilbert.transformer.layer[:4]: 
    for param in layer.parameters():
        param.requires_grad = False
print("Layers 0-3 frozen. Layers 4-5 and classifier remain active for training.")

# 3. Custom Focal Loss Trainer
# Address class imbalance by down-weighting easy examples and focusing training on hard negatives.
class FocalLossTrainer(Trainer):
    def __init__(self, *args, alpha=None, gamma=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = alpha  # The class weights calculated earlier
        self.gamma = gamma  # The focusing parameter

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        
        # Calculate standard Cross Entropy Loss without reduction
        ce_loss = F.cross_entropy(logits.view(-1, self.model.config.num_labels), 
                                  labels.view(-1), 
                                  weight=self.alpha, 
                                  reduction='none')
        
        # Calculate the focal term: (1 - p_t)^gamma
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss).mean()
        
        return (focal_loss, outputs) if return_outputs else focal_loss

# 4. Hyperparameter Tuning
# Added warmup_steps to stabilize early training and increased weight decay.
training_args = TrainingArguments(
    output_dir=training_output_dir,
    num_train_epochs=6,              # Increased 
    learning_rate=3e-5,              # Slightly higher LR for the unfrozen layers
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    weight_decay=0.05,               # Increased regularization to prevent overfitting
    warmup_ratio=0.1,                # Warmup steps to slowly scale the learning rate
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    report_to="none" 
)

trainer = FocalLossTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    alpha=class_weights_tensor, # Pass weights into our custom Focal Loss
    gamma=2.0                   # Standard gamma value for hard-example mining
)

print("Commencing optimized fine-tuning loop...")
trainer.train()

print("\n" + "="*50)
print("OPTIMIZED TRANSFORMER EVALUATION (Focal Loss + Layer Freezing)")
print("="*50)

predictions = trainer.predict(test_dataset)
y_pred = np.argmax(predictions.predictions, axis=1)
y_true = test_dataset['labels']

print(classification_report(y_true, y_pred, target_names=['Negative', 'Neutral', 'Positive']))

# Ensure the final model directory exists before saving
os.makedirs(model_save_dir, exist_ok=True)

model.save_pretrained(model_save_dir)
print(f"Pipeline complete! Highly optimized deployment model exported to {model_save_dir}")

# Save the tokenizer seamlessly to the new output path
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-multilingual-cased')
tokenizer.save_pretrained(model_save_dir)
print(f"Tokenizer exported to {model_save_dir}")