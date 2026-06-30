import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import os

# Dynamically locate the project root (TNL6323_BANKING_SA)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))

# Construct the target input and output directories
input_dir = os.path.join(project_root, 'data', 'raw')
output_dir = os.path.join(project_root, 'data', 'interim')

# Define the final file paths
input_file = os.path.join(input_dir, 'raw_authentication_reviews_2026.csv')
output_file = os.path.join(output_dir, 'pre_labeled_reviews.csv')

print(f"Loading data from {input_file}...")

# 1. Load the raw data from Step 1
try:
    df = pd.read_csv(input_file)
except FileNotFoundError:
    print(f"Error: Could not find the file at {input_file}.")
    print("Ensure you have run scraper.py first and that the raw data exists in data/raw/.")
    exit()

# 2. Initialize the VADER analyzer
analyzer = SentimentIntensityAnalyzer()

# 3. Define the scoring logic based on your execution plan
def get_sentiment(text):
    # Handle any empty rows to prevent errors
    if not isinstance(text, str):
        return pd.Series(["Neutral", 0.0])
    
    # Calculate the VADER compound score
    score = analyzer.polarity_scores(text)['compound']
    
    # Apply your predefined thresholds
    if score > 0.05:
        label = "Positive"
    elif score < -0.05:
        label = "Negative"
    else:
        label = "Neutral"
        
    return pd.Series([label, score])

print("Analyzing reviews with VADER... this will only take a moment.")

# 4. Apply the function to the Review_Text column
# This creates two new columns: VADER_Estimate and VADER_Score
df[['VADER_Estimate', 'VADER_Score']] = df['Review_Text'].apply(get_sentiment)

# 5. Export the pre-labeled data to a new CSV
# Ensure the interim directory exists before saving
os.makedirs(output_dir, exist_ok=True)

df.to_csv(output_file, index=False)

print(f"Success! Pre-labeling complete.")
print(f"File saved as: {output_file}")
print("You are now ready for Step 3: Human Verification in Excel.")