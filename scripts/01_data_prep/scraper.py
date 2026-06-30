from google_play_scraper import Sort, reviews
import pandas as pd
import re
from datetime import datetime
import os

# App IDs on Google Play Store
apps = {
    'MAE': 'com.maybank2u.life',
    'CIMB_OCTO': 'com.cimb.cimbocto',
    'TnG_eWallet': 'my.com.tngdigital.ewallet'
}

# Targeted authentication keywords
patterns = [
    r"login",
    r"log in",
    r"password",
    r"\botp\b",
    r"\btac\b",
    r"verification",
    r"verify",
    r"authentication",
    r"authenticat",
    r"biometric",
    r"face[- ]?id",
    r"fingerprint",
    r"finger print",
    r"pin",
    r"passcode",
    r"security",
    r"locked",
    r"lock",
    r"account",
    r"identity",
    r"scam",
    r"fraud",
    r"phishing"
]

# 2026 Timeframe limit
start_date = datetime(2026, 1, 1)

all_filtered_reviews = []

print("Starting data collection...")

for app_name, app_id in apps.items():
    print(f"Scraping {app_name}...")
    
    # Fetch latest reviews. 
    result, continuation_token = reviews(
        app_id,
        lang='en', # Attempt to pull English
        country='my',
        sort=Sort.NEWEST,
        count=3000  # Fetch up to 3000 reviews per app
    )
    
    for review in result:
        review_date = review['at']
        content = (
            str(review["content"])
            .lower()
            .replace("_", " ")
            .strip()
        )
        
        # Filter 1: Must be from 2026 onwards
        if review_date >= start_date:
            # Filter 2: Must contain at least one authentication keyword
            if any(re.search(pattern, content) for pattern in patterns):
                all_filtered_reviews.append({
                    'App': app_name,
                    'Date': review_date,
                    'Rating': review['score'],
                    'Review_Text': review['content']
                })

# Convert to DataFrame and export to CSV
df = pd.DataFrame(all_filtered_reviews)

# Dynamically locate the project root (TNL6323_BANKING_SA)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))

# Construct the target output directory based on your structure
output_dir = os.path.join(project_root, 'data', 'raw')

# Ensure the directory exists before saving (creates data/raw if missing)
os.makedirs(output_dir, exist_ok=True)

# Define the final file path
output_file = os.path.join(output_dir, 'raw_authentication_reviews_2026.csv')

# Export to CSV
df.to_csv(output_file, index=False)

print(f"Data collection complete. {len(df)} keyword-matched reviews saved to {output_file}")
print("Ready for manual sentiment annotation (120 Pos, 120 Neu, 120 Neg).")