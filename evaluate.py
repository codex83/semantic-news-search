"""
Model Evaluation Script

Evaluates trained classifiers on the AG News test set to verify performance.
Generates metrics for both embedding models:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- Per-class performance

Usage:
    python evaluate.py [--test-file PATH] [--sample-size N]

Requires: 
- Trained classifier models in models/
- AG News test.csv file
"""

import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import pandas as pd
import numpy as np
import argparse
from sentence_transformers import SentenceTransformer
import joblib
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)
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

CLASS_MAP = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
BATCH_SIZE = 128


def load_test_data(test_file, sample_size=None):
    """Load and prepare test data."""
    if not os.path.exists(test_file):
        print(f"❌ ERROR: Test file not found at '{test_file}'")
        print("\nTo get the AG News test set:")
        print("1. Download from: https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset")
        print("2. Place test.csv in the data/ directory")
        return None
    
    df = pd.read_csv(test_file)
    df.columns = ['ClassIndex', 'Title', 'Description']
    
    # Sample if requested (for faster evaluation during development)
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
        print(f"Using random sample of {sample_size} test articles")
    else:
        print(f"Using full test set: {len(df)} articles")
    
    # Create combined text
    df['text_for_embedding'] = df['Title'] + ". " + df['Description']
    
    return df


def generate_embeddings_batched(model, texts, batch_size=BATCH_SIZE):
    """Generate embeddings in batches to manage memory."""
    all_embeddings = []
    
    print(f"Generating embeddings in batches of {batch_size}...")
    for i in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[i:i + batch_size]
        batch_embeddings = model.encode(batch_texts, show_progress_bar=False, convert_to_numpy=True)
        all_embeddings.extend(batch_embeddings)
    
    return np.array(all_embeddings)


def evaluate_model(model_name, config, test_df):
    """Evaluate a single model and return metrics."""
    
    print(f"\n{'='*70}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*70}")
    
    # Load model and classifier
    print("Loading embedding model...")
    model = SentenceTransformer(model_name)
    
    print(f"Loading classifier from {config['classifier_path']}...")
    if not os.path.exists(config['classifier_path']):
        print(f"❌ ERROR: Classifier not found. Please run 'python train_and_load.py' first.")
        return None
    
    classifier = joblib.load(config['classifier_path'])
    
    # Generate embeddings for test set
    test_embeddings = generate_embeddings_batched(model, test_df['text_for_embedding'].tolist())
    
    # Make predictions
    print("Making predictions...")
    y_true = test_df['ClassIndex'].values
    y_pred = classifier.predict(test_embeddings)
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, support_per_class = \
        precision_recall_fscore_support(y_true, y_pred, average=None, labels=[1, 2, 3, 4])
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=[1, 2, 3, 4])
    
    # Print results
    print(f"\n{'─'*70}")
    print(f"OVERALL METRICS")
    print(f"{'─'*70}")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    print(f"\n{'─'*70}")
    print(f"PER-CLASS METRICS")
    print(f"{'─'*70}")
    print(f"{'Class':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<12}")
    print(f"{'─'*70}")
    for i, (class_idx, class_name) in enumerate(CLASS_MAP.items()):
        print(f"{class_name:<12} {precision_per_class[i]:<12.4f} {recall_per_class[i]:<12.4f} "
              f"{f1_per_class[i]:<12.4f} {support_per_class[i]:<12.0f}")
    
    print(f"\n{'─'*70}")
    print(f"CONFUSION MATRIX")
    print(f"{'─'*70}")
    print("Rows: True Labels | Columns: Predicted Labels")
    print(f"{'':>12}", end='')
    for class_name in CLASS_MAP.values():
        print(f"{class_name:<12}", end='')
    print()
    print(f"{'─'*70}")
    for i, class_name in enumerate(CLASS_MAP.values()):
        print(f"{class_name:<12}", end='')
        for j in range(4):
            print(f"{cm[i][j]:<12}", end='')
        print()
    
    return {
        'model': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': cm,
        'per_class': {
            CLASS_MAP[i+1]: {
                'precision': precision_per_class[i],
                'recall': recall_per_class[i],
                'f1': f1_per_class[i],
                'support': support_per_class[i]
            }
            for i in range(4)
        }
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained classifiers')
    parser.add_argument('--test-file', type=str, default='data/test.csv',
                        help='Path to AG News test.csv (default: data/test.csv)')
    parser.add_argument('--sample-size', type=int, default=None,
                        help='Use only N test samples (default: all)')
    parser.add_argument('--save-results', action='store_true',
                        help='Save results to evaluation_results.txt')
    args = parser.parse_args()
    
    print("=" * 70)
    print("SEMANTIC NEWS SEARCH - MODEL EVALUATION")
    print("=" * 70)
    
    # Load test data
    test_df = load_test_data(args.test_file, args.sample_size)
    if test_df is None:
        exit(1)
    
    # Evaluate each model
    results = {}
    for model_name, config in MODEL_CONFIG.items():
        result = evaluate_model(model_name, config, test_df)
        if result:
            results[model_name] = result
    
    # Summary comparison
    if len(results) > 1:
        print(f"\n{'='*70}")
        print("MODEL COMPARISON SUMMARY")
        print(f"{'='*70}")
        print(f"{'Model':<30} {'Accuracy':<12} {'F1-Score':<12}")
        print(f"{'─'*70}")
        for model_name, result in results.items():
            print(f"{model_name:<30} {result['accuracy']:.4f}      {result['f1']:.4f}")
        
        # Determine best model
        best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
        print(f"\n✓ Best Model: {best_model[0]} (Accuracy: {best_model[1]['accuracy']:.4f})")
    
    # Save results if requested
    if args.save_results:
        output_file = 'evaluation_results.txt'
        with open(output_file, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("SEMANTIC NEWS SEARCH - EVALUATION RESULTS\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Test Set Size: {len(test_df)} articles\n\n")
            
            for model_name, result in results.items():
                f.write(f"\n{model_name}\n")
                f.write("-" * 70 + "\n")
                f.write(f"Accuracy:  {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)\n")
                f.write(f"Precision: {result['precision']:.4f}\n")
                f.write(f"Recall:    {result['recall']:.4f}\n")
                f.write(f"F1-Score:  {result['f1']:.4f}\n")
        
        print(f"\n✓ Results saved to {output_file}")
    
    print("\n" + "=" * 70)
    print("Evaluation Complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()

