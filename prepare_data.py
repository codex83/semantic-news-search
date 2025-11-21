"""
Data Preparation Script

This script prepares the news.csv file from the AG News dataset.
It combines a subset of training data for use with the semantic search application.

Usage:
    python prepare_data.py [--sample-size N]

Default: Uses 7600 articles (subset of training data)
"""

import pandas as pd
import argparse
import os


def prepare_news_data(input_file='data/train.csv', output_file='data/news.csv', sample_size=7600):
    """
    Prepares news.csv from the AG News training data.
    
    Args:
        input_file: Path to AG News train.csv
        output_file: Path to output news.csv
        sample_size: Number of articles to use (default: 7600)
    """
    
    if not os.path.exists(input_file):
        print(f"❌ ERROR: Input file not found at '{input_file}'")
        print("\nTo get the AG News dataset:")
        print("1. Download from: https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset")
        print("2. Place train.csv in the data/ directory")
        print("3. Run this script again")
        return False
    
    print(f"Loading data from {input_file}...")
    df = pd.read_csv(input_file)
    
    # Take a random sample
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
        print(f"Using random sample of {sample_size} articles")
    else:
        print(f"Using all {len(df)} articles")
    
    # Save to output file
    df.to_csv(output_file, index=False)
    print(f"✓ Saved to {output_file}")
    print(f"  Total articles: {len(df)}")
    
    # Show distribution
    print("\nCategory distribution:")
    class_map = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
    df.columns = ['ClassIndex', 'Title', 'Description']
    for class_idx, class_name in class_map.items():
        count = (df['ClassIndex'] == class_idx).sum()
        print(f"  {class_name}: {count}")
    
    return True


def main():
    parser = argparse.ArgumentParser(description='Prepare news data for semantic search')
    parser.add_argument('--sample-size', type=int, default=7600,
                        help='Number of articles to use (default: 7600)')
    args = parser.parse_args()
    
    print("=" * 60)
    print("News Data Preparation")
    print("=" * 60)
    
    success = prepare_news_data(sample_size=args.sample_size)
    
    if success:
        print("\n✓ Data preparation complete!")
        print("\nNext step: Run 'python train_and_load.py' to set up the database")
    else:
        print("\n❌ Data preparation failed")
        exit(1)


if __name__ == "__main__":
    main()

