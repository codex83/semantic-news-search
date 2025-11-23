# 📰 Semantic News Search & Classification

A production-ready web application that demonstrates advanced NLP techniques using sentence transformers, vector databases, and machine learning for semantic search and real-time text classification.

## 🎯 Key Features

- **Semantic Search**: Find relevant news articles based on meaning, not just keywords
- **Real-time Classification**: Classify news text into categories (World, Sports, Business, Sci/Tech)
- **Multiple Models**: Compare performance between different sentence transformer models
- **Vector Database**: Efficient similarity search using Qdrant
- **Interactive UI**: Clean, professional Streamlit interface

## 🚀 Tech Stack

- **Sentence Transformers**: Pre-trained models from Hugging Face for text embeddings
  - `all-MiniLM-L6-v2` (lightweight, 384 dimensions, 80MB)
  - `BAAI/bge-base-en-v1.5` (higher quality, 768 dimensions, 420MB)
- **Qdrant**: High-performance vector similarity search engine (optional: see local version)
- **Scikit-learn**: Logistic regression classifiers
- **Streamlit**: Interactive web application framework
- **PyTorch**: Deep learning backend

## 📋 Prerequisites

- Python 3.8+
- Docker (for Qdrant vector database) **OR** use the local in-memory version
- 4GB+ RAM (for embedding models)

## 🛠️ Installation & Setup

### 1. Clone and Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### 2. Start Qdrant Vector Database (Optional)

**Option A: With Qdrant (Recommended for production)**

```bash
docker run -p 6333:6333 qdrant/qdrant
```

Keep this terminal running. Qdrant provides a persistent vector database for efficient similarity search.

**Option B: Local In-Memory Version (No Docker Required)**

Skip this step and use `app_local.py` instead of `app.py` in the steps below. The local version uses numpy arrays for similarity search instead of a vector database.

### 3. Prepare Data

**Option A: Use Sample Data (Quick Start)**

A sample dataset with 100 articles is included in `data/news_sample.csv` for testing.

```bash
cp data/news_sample.csv data/news.csv
```

**Option B: Use Full Dataset (Recommended for Production)**

1. Download the AG News dataset from [Kaggle](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset)
2. Place `train.csv` in the `data/` directory
3. Run the preparation script:

```bash
python prepare_data.py
```

This will create `data/news.csv` with 7,600 articles.

### 4. Train Models

**Option A: For Local Version (No Docker Required)**

```bash
python train_local.py
```

**Expected time:** 2-3 minutes for sample data, 3-5 minutes for full dataset

**What happens:**
- Loads and preprocesses news data
- Generates embeddings for all articles using both models
- Trains and saves two logistic regression classifiers to `models/` directory
- **No Qdrant or Docker needed**

**Option B: For Production Version (With Qdrant)**

```bash
python train_and_load.py
```

**Expected time:** 5-10 minutes depending on your hardware

**What happens:**
- Everything from Option A, plus:
- Creates two Qdrant collections (`news_minilm` and `news_bge_base`)
- Populates vector database with all article embeddings
- **Requires Qdrant running**: `docker run -p 6333:6333 qdrant/qdrant`

### 5. (Optional) Evaluate Model Performance

To verify actual performance metrics on the test set:

```bash
# Evaluate on full test set (7,600 articles)
python evaluate.py

# Quick evaluation on sample
python evaluate.py --sample-size 1000

# Save results to file
python evaluate.py --save-results
```

This generates:
- Accuracy, Precision, Recall, F1-Score
- Per-class metrics
- Confusion matrix
- Model comparison

### 6. Launch the Web Application

**With Qdrant:**
```bash
streamlit run app.py
```

**Without Qdrant (Local version):**
```bash
streamlit run app_local.py
```

The application will open in your browser at `http://localhost:8501`

## 📖 Usage

### Semantic Search

1. Select an embedding model from the sidebar
2. Choose "News Search" mode
3. Enter a search query (e.g., "federal reserve interest rates")
4. View semantically similar articles ranked by relevance

**Example queries:**
- "Olympics 2024 results"
- "artificial intelligence breakthroughs"
- "stock market volatility"

### Text Classification

1. Select an embedding model from the sidebar
2. Choose "News Classifier" mode
3. Enter or paste news text
4. Get instant category prediction with confidence scores

**Categories:**
- **World**: International news and events
- **Sports**: Athletic events and sports news
- **Business**: Financial and economic news
- **Sci/Tech**: Science and technology developments

## 🏗️ Project Structure

```
semantic-news-search/
├── app.py                      # Streamlit web application (Qdrant version)
├── app_local.py                # Streamlit web application (in-memory version)
├── train_and_load.py           # Training + database setup (requires Qdrant)
├── train_local.py              # Training only (no Qdrant/Docker needed)
├── prepare_data.py             # Data preparation utility
├── evaluate.py                 # Model evaluation script
├── requirements.txt            # Python dependencies
├── README.md                   # This file (with full documentation)
├── QUICKSTART.md               # 5-minute setup guide
├── .gitignore                  # Git ignore rules
├── data/
│   ├── news_sample.csv         # Sample dataset (100 random articles)
│   ├── news.csv               # Full dataset (created by prepare_data.py)
│   └── test.csv               # Test set for evaluation (from Kaggle)
└── models/
    ├── classifier_minilm.joblib    # Trained classifier (generated)
    └── classifier_bge.joblib       # Trained classifier (generated)
```

## 🔧 Configuration

### Model Configuration

Edit the `MODEL_CONFIG` dictionary in `train_and_load.py` or `app.py` to add/modify models:

```python
MODEL_CONFIG = {
    'model-name': {
        'collection_name': 'qdrant_collection_name',
        'dims': 384,  # embedding dimensions
        'classifier_path': 'models/classifier.joblib'
    }
}
```

### Data Size

Modify the sample size in `prepare_data.py`:

```bash
python prepare_data.py --sample-size 10000
```

## 🎓 How It Works

### Semantic Search Pipeline

1. **Text → Embeddings**: Input text is converted to dense vectors using sentence transformers
2. **Vector Search**: Qdrant finds the most similar article vectors using cosine similarity
3. **Ranking**: Results are ranked by similarity score and returned

### Classification Pipeline

1. **Text → Embeddings**: Input text is embedded using the selected model
2. **Classification**: Logistic regression model predicts category from embeddings
3. **Confidence**: Probability distribution across all categories is computed

### Why Sentence Transformers?

Sentence transformers are pre-trained neural models (from Hugging Face) that generate dense vector embeddings capturing semantic meaning. This enables:
- Understanding synonyms and related concepts
- Matching meaning rather than exact keywords
- Transfer learning: leveraging large-scale pre-training without training from scratch
- Efficient: no need to fine-tune for basic similarity tasks

## 🧪 Model Comparison

Both models are pre-trained sentence transformers from Hugging Face:

| Model | Dimensions | Size | Speed | Use Case |
|-------|-----------|------|-------|----------|
| all-MiniLM-L6-v2 | 384 | ~80MB | Fast | General purpose, resource-constrained |
| BAAI/bge-base-en-v1.5 | 768 | ~420MB | Medium | Higher quality embeddings |

**Recommendation**: Start with MiniLM for development, compare both for your use case.

## 📊 Performance Metrics

### Test Configuration

- **Training Set Size**: 7,600 articles (full AG News training set)
- **Test Set Size**: 7,600 articles (complete test set)
- **Evaluation Date**: November 21, 2025
- **Models Evaluated**: 2 (all-MiniLM-L6-v2, BAAI/bge-base-en-v1.5)

### Overall Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **all-MiniLM-L6-v2** | 88.71% | 88.70% | 88.71% | 88.69% |
| **BAAI/bge-base-en-v1.5** | **90.25%** ✓ | 90.25% | 90.25% | 90.23% |

### Per-Class Performance

**all-MiniLM-L6-v2:**
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| World | 0.9061 | 0.8732 | 0.8893 | 1900 |
| Sports | 0.9517 | 0.9758 | 0.9636 | 1900 |
| Business | 0.8385 | 0.8442 | 0.8413 | 1900 |
| Sci/Tech | 0.8517 | 0.8553 | 0.8535 | 1900 |

**BAAI/bge-base-en-v1.5:**
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| World | 0.9284 | 0.8874 | 0.9074 | 1900 |
| Sports | 0.9556 | 0.9853 | 0.9702 | 1900 |
| Business | 0.8598 | 0.8584 | 0.8591 | 1900 |
| Sci/Tech | 0.8662 | 0.8789 | 0.8725 | 1900 |

### Key Insights

- **Best Performance**: Sports category (~96-97% F1) for both models
- **Most Challenging**: Business category (84-86% F1) - often confused with Sci/Tech
- **BGE Advantage**: Consistent +1.54% improvement across all metrics
- **Speed Trade-off**: MiniLM is 6x faster, BGE provides better accuracy

### Model Comparison

| Aspect | all-MiniLM-L6-v2 | BAAI/bge-base-en-v1.5 |
|--------|------------------|----------------------|
| **Accuracy** | 88.71% | **90.25%** ✓ |
| **Inference Time** | ~15s (7.6K articles) | ~92s (7.6K articles) |
| **Model Size** | 80MB | 420MB |
| **Best For** | Speed, resource-constrained | Maximum accuracy |

### System Performance
- **Search Latency**: <100ms per query (Qdrant), ~200-500ms (local in-memory)
- **Embedding Generation**: ~2-3 minutes for full dataset (batch processing)
- **Memory Usage**: ~2GB with both models loaded

### Reproducing Results

To verify these metrics:
```bash
python evaluate.py                    # Full test set
python evaluate.py --sample-size 1000 # Quick sample evaluation
python evaluate.py --save-results     # Save to file
```

## 🚨 Troubleshooting

### "Could not connect to Qdrant"

**Solution 1**: Ensure Docker is running and Qdrant is started:
```bash
docker run -p 6333:6333 qdrant/qdrant
```

**Solution 2**: Use the local in-memory version instead:
```bash
streamlit run app_local.py
```

### "Model files not found"

Run the training script first:
```bash
python train_and_load.py
```

This will generate the classifier models in the `models/` directory.

### "Data file not found"

Prepare the data first:
```bash
# For quick testing with sample data
cp data/news_sample.csv data/news.csv

# OR for full dataset
python prepare_data.py
```

### Memory Issues

- Use smaller sample size: `python prepare_data.py --sample-size 1000`
- Use only MiniLM model (comment out BGE in `train_and_load.py`)
- Reduce batch size in `train_and_load.py` (default: 128)
- Use `app_local.py` which loads embeddings on demand

### ImportError: No module named 'torch'

Install PyTorch:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 🔮 Future Enhancements

- [ ] Add more embedding models (e.g., OpenAI, Cohere)
- [ ] Implement query expansion and relevance feedback
- [ ] Add filtering by category in search
- [ ] Deploy to cloud (Heroku, AWS, or GCP)
- [ ] Add API endpoints for programmatic access
- [ ] Implement user feedback loop for model improvement

## 📚 References

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [Qdrant Vector Database](https://qdrant.tech/)
- [AG News Dataset](https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset)
- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard) - Embedding model benchmarks

## 📄 License

This project is available for educational and portfolio purposes.

## 👤 Author

Developed as part of an advanced NLP course, demonstrating practical applications of:
- Sentence transformers and embedding models
- Vector databases and similarity search
- Production ML deployment
- Modern NLP application development

---

**Built with ❤️ using state-of-the-art NLP technologies**

