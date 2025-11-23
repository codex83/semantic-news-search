# 🚀 Quick Start Guide

Get the app running in **under 5 minutes** with the sample dataset.

## Fastest Setup (No Docker)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Use sample data (100 articles included)
cp data/news_sample.csv data/news.csv

# 3. Train models (~2-3 minutes, no Docker needed)
python train_local.py

# 4. (Optional) Evaluate performance
python evaluate.py --sample-size 100

# 5. Launch app
streamlit run app_local.py
```

Open your browser to `http://localhost:8501` and explore!

---

## What You Can Do

### Semantic Search
- Try: "federal reserve interest rates"
- Try: "olympics gold medal"
- Try: "artificial intelligence breakthrough"

The search understands **meaning**, not just keywords.

### Text Classification
Paste any news text and see it classified into:
- 🌍 World
- ⚽ Sports
- 💼 Business
- 🔬 Sci/Tech

---

## Full Production Setup

For the complete experience with Qdrant vector database:

```bash
# 1. Start Qdrant (separate terminal)
docker run -p 6333:6333 qdrant/qdrant

# 2. Get full dataset
# Download AG News from: https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset
# Place train.csv in data/ directory

# 3. Prepare data
python prepare_data.py

# 4. Train models (~5-10 minutes)
python train_and_load.py

# 5. Launch production app
streamlit run app.py
```

---

## Architecture Overview

```
User Query → Sentence Transformer → Embedding Vector
                                           ↓
                                    Qdrant/NumPy Search
                                           ↓
                                    Top K Similar Articles
```

**Key Technologies:**
- **Hugging Face Transformers**: Pre-trained models for embeddings
- **Qdrant**: Vector database for fast similarity search
- **Scikit-learn**: Classification models
- **Streamlit**: Interactive web UI

---

## Questions?

See the main [README.md](README.md) for detailed documentation.

