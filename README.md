# Project Title: Malaysian Digital Banking Sentiment & Aspect Analysis (TNL6323_BANKING_SA)

## Overview
This project implements an end-to-end Machine Learning pipeline for sentiment classification and aspect-based pain point extraction in Malaysian digital banking apps (MAE, CIMB OCTO, and TnG eWallet). The system utilizes a combination of traditional statistical models and fine-tuned Transformer architectures, deployed via a full-stack web application.

## Repository Structure
```text
TNL6323_BANKING_SA/
├── app/                    # Web Application (FastAPI + Streamlit)
├── data/                   # Dataset storage (raw, interim, processed)
├── models/                 # Serialized model weights and NLP pipelines
├── results/                # Evaluation metrics and performance logs
├── scripts/                # Data preparation, baselines, and transformers
│   ├── 01_data_prep/
│   ├── 02_baselines/
│   ├── 03_transformers/
│   ├── 04_extraction/
│   └── utils/
├── .gitignore              # Version control exclusion rules
├── requirements.txt        # Project dependencies
└── README.md               # This documentation
``` 

# Pipeline Architecture

## 1. Data Collection & Preprocessing

### 📥 Scraping
- **Script:** `scripts/01_data_prep/scraper.py`
- Collects real-time user reviews from the Google Play Store.
- Filters reviews from **2026** containing authentication-related keywords.

### 🏷️ Labeling
- **Script:** `scripts/01_data_prep/vader_labeler.py`
- Generates initial sentiment labels using the VADER sentiment analyzer.
- Produces heuristic-based labels for subsequent manual verification.

### 🧹 Cleaning
- **Script:** `scripts/01_data_prep/pre-process.py`
- Translates multilingual (including Manglish) reviews into English.
- Removes noise such as URLs, emojis, and special characters.
- Performs lemmatization to normalize words for optimized model training.

## 2. Model Development

### 📊 Baseline Models
- **Directory:** `scripts/02_baselines/`
- Implement **TF-IDF** sparse statistical feature matrix 
- Train **Multinomial Naive Bayes** and **Complement Naive Bayes** classifiers.
- Establishes baseline performance for comparison with transformer-based models.

### 🤖 Transformer Fine-Tuning
- **Directory:** `scripts/03_transformers/`
- Implement **transformer-based Tokenization** dense contextual embedding 
- Fine-tunes **DistilBERT** using multiple optimization strategies:
  - **2B:** Standard fine-tuning.
  - **2C:** Fine-tuning with manually calibrated class weights to address class imbalance.
  - **2D:** Advanced fine-tuning using partial layer freezing and custom Focal Loss.

### 🔍 Aspect Extraction
- **Directory:** `scripts/04_extraction/`
- Uses a custom **spaCy EntityRuler** pipeline to identify authentication-related aspects.
- Extracts specific pain points such as **OTP**, **Login**, and **Biometrics** from user reviews.

## 3. Deployment

### ⚙️ Backend
- **Script:** `app/app_backend.py`
- Built with **FastAPI** to provide high-performance API endpoints.
- Handles real-time sentiment prediction and authentication aspect extraction.

### 📊 Frontend
- **Script:** `app/app_frontend.py`
- Built with **Streamlit** to deliver an interactive analytics dashboard.
- Enables cross-bank sentiment analysis, authentication issue visualization, and real-time model testing on new user reviews.

# Getting Started

## Prerequisites

- **Python 3.10** or later
- **NVIDIA CUDA-enabled GPU** (recommended for faster model training)

## Downloading Model Weights

Due to GitHub's file size limits, the fine-tuned DistilBERT model weights are hosted on Hugging Face instead of this repository.

### 1. Download the model weights

Visit the following Hugging Face repository:

> https://huggingface.co/Haakim22/TNL6323_BANKING_SA_Models

### 2. Extract the downloaded files

After downloading, extract the archive if necessary.

### 3. Place the model folders

Copy the following folders into the project's `models/` directory:

```text
models/
├── 2B_transformer_model/
├── 2C_transformer_model/
└── 2D_transformer_model/
```

The project structure should look similar to:

```text
TNL6323_Banking_SA/
├── app.py
├── models/
│   ├── 2B_transformer_model/
│   ├── 2C_transformer_model/
│   └── 2D_transformer_model/
├── requirements.txt
└── README.md
```

Once the model folders are in place, you can run the application normally.
## Installation

- Clone the repository:
  ```bash
  git clone [https://github.com/Haakim22/TNL6323_BANKING_SA.git](https://github.com/Haakim22/TNL6323_BANKING_SA.git)
  ```

- Create a virtual environment:
  ```bash
  python -m venv venv
  ```

- Activate the virtual environment:
  - Linux/Mac:
    ```bash
    source venv/bin/activate
    ```
  - Windows:
    ```bash
    venv\Scripts\activate
    ```

- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

## Running the System

### Backend
```bash
cd app
uvicorn app_backend:app --reload
```

### Frontend
```bash
cd app
streamlit run app_frontend.py
```

## Authors & Acknowledgments

- **Group Leader:** Campanale Haakim bin Yusuf
- **Team Members:** Dennis Chew Yu Heng, Teo Shiang Yih, Lee Guan Xi
- **Course:** B.Sc. (Hons) Artificial Intelligence  
- **Institution:** Multimedia University (MMU)