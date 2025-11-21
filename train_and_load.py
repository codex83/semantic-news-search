"""
Training and Database Population Script for Semantic News Search

This script:
1. Loads news article data
2. Generates embeddings using sentence transformers
3. Populates Qdrant vector database collections
4. Trains and saves classification models

Run this ONCE before using the Streamlit app.
Requires: Qdrant running on localhost:6333
"""

import os
os.environ["USE_TF"] = "0" 
os.environ["USE_TORCH"] = "1"

import pandas as pd
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from sklearn.linear_model import LogisticRegression
import joblib
from tqdm import tqdm


# --- CONFIGURATION ---
MODEL_CONFIG = {
    'all-MiniLM-L6-v2': {
        'collection_name': 'news_minilm',
        'dims': 384,
        'classifier_path': 'models/classifier_minilm.joblib'
    },
    'BAAI/bge-base-en-v1.5': {
        'collection_name': 'news_bge_base',
        'dims': 768,
        'classifier_path': 'models/classifier_bge.joblib'
    }
}

DATA_FILE_PATH = 'data/news.csv'
BATCH_SIZE = 128


def load_and_prep_data():
    """Loads and prepares the news.csv data."""
    if not os.path.exists(DATA_FILE_PATH):
        print(f"ERROR: Data file not found at '{DATA_FILE_PATH}'")
        print("Please run 'python prepare_data.py' first to create news.csv")
        exit(1)
    
    df = pd.read_csv(DATA_FILE_PATH)
    df.columns = ['ClassIndex', 'Title', 'Description']
    
    # Create the text field we'll use for embeddings (combines title + description)
    df['text_for_embedding'] = df['Title'] + ". " + df['Description']
    
    # Map ClassIndex to human-readable names
    class_map = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
    df['Category'] = df['ClassIndex'].map(class_map)
    
    print(f"✓ Data loaded and prepared. Total articles: {len(df)}")
    return df


def embed_and_load_db(client, model_name, config, df):
    """
    Embeds all articles and loads them into a persistent Qdrant collection in batches.
    Returns all embeddings for subsequent classifier training.
    """
    collection_name = config['collection_name']
    model_dims = config['dims']
    
    # Load the embedding model
    print(f"\n--- Processing Model: {model_name} ---")
    print(f"Loading embedding model...")
    model = SentenceTransformer(model_name)

    # Create/recreate the collection
    print(f"Setting up Qdrant collection: {collection_name}")
    try:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
        
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=model_dims, distance=models.Distance.COSINE),
        )
    except Exception as e:
        print(f"Error creating collection: {e}")
        # Fallback for older qdrant-client versions
        client.recreate_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=model_dims, distance=models.Distance.COSINE),
        )

    # Generate embeddings and upsert in batches
    all_embeddings_for_training = []

    print(f"Generating embeddings and uploading to Qdrant (batch size: {BATCH_SIZE})...")
    
    for i in tqdm(range(0, len(df), BATCH_SIZE), desc="Processing batches"):
        # Get batch of text
        batch_texts = df['text_for_embedding'].iloc[i:i + BATCH_SIZE].tolist()
        batch_data = df.iloc[i:i + BATCH_SIZE]
        
        # Generate embeddings
        batch_embeddings = model.encode(batch_texts, show_progress_bar=False, convert_to_numpy=True)
        
        # Store for training
        all_embeddings_for_training.extend(batch_embeddings)

        # Prepare points for this batch
        points_batch = []
        for idx, row in batch_data.iterrows():
            embedding_index_in_batch = idx - i
            
            points_batch.append(
                models.PointStruct(
                    id=idx,
                    payload={
                        "title": row['Title'],
                        "description": row['Description'],
                        "category": row['Category']
                    },
                    vector=batch_embeddings[embedding_index_in_batch].tolist(),
                )
            )

        # Upsert this batch
        client.upsert(
            collection_name=collection_name,
            points=points_batch,
            wait=True
        )
    
    print(f"✓ Database loading complete for {model_name}")
    return all_embeddings_for_training


def train_and_save_classifier(model_name, config, embeddings, labels):
    """Trains a logistic regression classifier and saves it to disk."""
    classifier_path = config['classifier_path']
    print(f"Training classifier...")
    
    classifier = LogisticRegression(max_iter=1000, random_state=42)
    classifier.fit(embeddings, labels)
    
    # Save the trained classifier
    joblib.dump(classifier, classifier_path)
    print(f"✓ Classifier saved to {classifier_path}\n")


def main():
    print("=" * 60)
    print("Semantic News Search - Training & Database Setup")
    print("=" * 60)
    
    # 1. Load Data
    df = load_and_prep_data()
    
    # 2. Initialize Qdrant Client
    print("\nConnecting to Qdrant...")
    try:
        client = QdrantClient(url="http://localhost:6333", timeout=60.0)
        print("✓ Connected to Qdrant")
    except Exception as e:
        print(f"\n❌ ERROR: Could not connect to Qdrant at http://localhost:6333")
        print("Please ensure Qdrant is running:")
        print("  docker run -p 6333:6333 qdrant/qdrant")
        exit(1)
    
    # 3. Process each model
    for model_name, config in MODEL_CONFIG.items():
        # Embed all data and load into Qdrant
        all_embeddings = embed_and_load_db(client, model_name, config, df)
        
        # Train and save the classifier
        train_and_save_classifier(model_name, config, all_embeddings, df['ClassIndex'])
    
    print("=" * 60)
    print("✓ Setup Complete for all models!")
    print("=" * 60)
    print("\nYou can now run the Streamlit app:")
    print("  streamlit run app.py")


if __name__ == "__main__":
    main()

