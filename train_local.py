"""
Train Classifiers for Local Version (No Qdrant Required)

This script trains only the classification models without requiring Qdrant.
Use this for the in-memory version (app_local.py) or if you don't have Docker.

Usage:
    python train_local.py
"""

import os
os.environ["USE_TF"] = "0" 
os.environ["USE_TORCH"] = "1"

import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
import joblib
from tqdm import tqdm


# --- CONFIGURATION ---
MODEL_CONFIG = {
    'all-MiniLM-L6-v2': {
        'classifier_path': 'models/classifier_minilm.joblib',
        'dims': 384
    },
    'BAAI/bge-base-en-v1.5': {
        'classifier_path': 'models/classifier_bge.joblib',
        'dims': 768
    }
}

DATA_FILE_PATH = 'data/news.csv'
BATCH_SIZE = 128


def load_data():
    """Load and prepare training data."""
    if not os.path.exists(DATA_FILE_PATH):
        print(f"❌ ERROR: Data file not found at '{DATA_FILE_PATH}'")
        print("\nPlease prepare data first:")
        print("  Option 1: cp data/news_sample.csv data/news.csv")
        print("  Option 2: python prepare_data.py (for full dataset)")
        return None
    
    df = pd.read_csv(DATA_FILE_PATH)
    df.columns = ['ClassIndex', 'Title', 'Description']
    df['text_for_embedding'] = df['Title'] + ". " + df['Description']
    print(f"✓ Loaded {len(df)} articles")
    return df


def generate_embeddings(model, texts):
    """Generate embeddings in batches."""
    all_embeddings = []
    print(f"Generating embeddings in batches of {BATCH_SIZE}...")
    
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Processing"):
        batch_texts = texts[i:i + BATCH_SIZE]
        batch_embeddings = model.encode(batch_texts, show_progress_bar=False, convert_to_numpy=True)
        all_embeddings.extend(batch_embeddings)
    
    return all_embeddings


def train_classifier(model_name, config, df):
    """Train and save a classifier."""
    print(f"\n{'='*60}")
    print(f"Training: {model_name}")
    print(f"{'='*60}")
    
    # Load embedding model
    print("Loading embedding model...")
    model = SentenceTransformer(model_name)
    
    # Generate embeddings
    embeddings = generate_embeddings(model, df['text_for_embedding'].tolist())
    
    # Train classifier
    print("Training classifier...")
    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(embeddings, df['ClassIndex'])
    
    # Save
    os.makedirs('models', exist_ok=True)
    joblib.dump(classifier, config['classifier_path'])
    print(f"✓ Saved to {config['classifier_path']}")


def main():
    print("="*60)
    print("Local Training (No Qdrant Required)")
    print("="*60)
    print("\nThis script trains classifiers for use with app_local.py")
    print("No Docker or Qdrant needed!")
    print()
    
    # Load data
    df = load_data()
    if df is None:
        exit(1)
    
    # Train each model
    for model_name, config in MODEL_CONFIG.items():
        train_classifier(model_name, config, df)
    
    print("\n" + "="*60)
    print("✓ Training Complete!")
    print("="*60)
    print("\nYou can now run the app:")
    print("  streamlit run app_local.py")
    print("\nNote: This creates classifiers only.")
    print("For the full Qdrant version, use: python train_and_load.py")


if __name__ == "__main__":
    main()

