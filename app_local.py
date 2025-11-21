"""
Semantic News Search and Classification Web Application (Local In-Memory Version)

A Streamlit app that provides semantic search and classification WITHOUT requiring Docker/Qdrant.
Uses in-memory numpy arrays for vector search instead of a vector database.

This version is useful for:
- Quick demos without Docker
- Development and testing
- Environments where Docker isn't available

Note: Slower than the Qdrant version for large datasets, but fine for demos.
"""

import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import streamlit as st
from sentence_transformers import SentenceTransformer
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


# --- CONFIGURATION ---
MODEL_CONFIG = {
    "all-MiniLM-L6-v2": {
        "classifier_path": "models/classifier_minilm.joblib",
        "dims": 384
    },
    "BAAI/bge-base-en-v1.5": {
        "classifier_path": "models/classifier_bge.joblib",
        "dims": 768
    },
}

CLASS_MAP = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
DATA_FILE_PATH = 'data/news.csv'


# --- LOAD MODELS AND DATA ---
@st.cache_resource
def load_models_and_data(selected_model):
    """Loads embedding model, classifier, and generates embeddings for all articles."""
    
    # Load data
    if not os.path.exists(DATA_FILE_PATH):
        return None, None, None, None
    
    df = pd.read_csv(DATA_FILE_PATH)
    df.columns = ['ClassIndex', 'Title', 'Description']
    df['text_for_embedding'] = df['Title'] + ". " + df['Description']
    
    class_map = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}
    df['Category'] = df['ClassIndex'].map(class_map)
    
    # Load embedding model
    st.write(f"Loading {selected_model}...")
    model = SentenceTransformer(selected_model)
    
    # Load classifier
    config = MODEL_CONFIG[selected_model]
    classifier = joblib.load(config["classifier_path"])
    
    # Generate embeddings for all articles (cached)
    st.write(f"Generating embeddings for {len(df)} articles...")
    embeddings = model.encode(df['text_for_embedding'].tolist(), show_progress_bar=True)
    
    return model, classifier, df, embeddings


# --- STREAMLIT UI SETUP ---
st.set_page_config(
    page_title="Semantic News Search (Local)",
    page_icon="📰",
    layout="wide"
)

st.title("📰 Semantic News Search & Classification")
st.info("💡 **Local In-Memory Version** - No Docker/Qdrant required!")

# --- SIDEBAR CONFIGURATION ---
st.sidebar.title("⚙️ Configuration")
selected_model_name = st.sidebar.selectbox(
    "Choose Embedding Model:", 
    list(MODEL_CONFIG.keys()),
    help="Pre-trained models from Hugging Face"
)

st.sidebar.markdown("---")
app_mode = st.sidebar.selectbox(
    "Choose Application:", 
    ["News Search", "News Classifier"]
)

# Load resources
try:
    with st.spinner("Loading models and generating embeddings..."):
        model, classifier, df, article_embeddings = load_models_and_data(selected_model_name)
    
    if model is None:
        st.error(f"❌ Data file not found at '{DATA_FILE_PATH}'. Please run `python train_and_load.py` first.")
        st.stop()
    
    st.success(f"✓ Loaded {len(df)} articles with embeddings!")
except FileNotFoundError as e:
    st.error(f"❌ Model files not found. Please run `python train_and_load.py` first.")
    st.stop()
except Exception as e:
    st.error(f"❌ Error loading: {e}")
    st.stop()


st.markdown(f"**Current Model:** `{selected_model_name}` | **Mode:** `{app_mode}`")
st.markdown("---")

# --- NEWS SEARCH MODE ---
if app_mode == "News Search":
    st.header("🔍 Semantic News Search")
    st.markdown("Find semantically similar articles using in-memory cosine similarity search.")

    col1, col2 = st.columns([3, 1])
    with col1:
        query = st.text_input(
            "Search Query:", 
            placeholder="e.g., 'Olympics 2024 results' or 'federal reserve interest rates'",
            label_visibility="collapsed"
        )
    with col2:
        num_results = st.number_input("Results", min_value=1, max_value=20, value=5)

    if st.button("🔍 Search", use_container_width=True, type="primary"):
        if not query:
            st.warning("⚠️ Please enter a search query.")
        else:
            with st.spinner(f"Searching using {selected_model_name}..."):
                # Embed the query
                query_embedding = model.encode([query])[0].reshape(1, -1)
                
                # Compute cosine similarity with all articles
                similarities = cosine_similarity(query_embedding, article_embeddings)[0]
                
                # Get top K results
                top_indices = np.argsort(similarities)[::-1][:num_results]
                
            # Display results
            st.success(f"Found {len(top_indices)} matching articles:")
            
            for rank, idx in enumerate(top_indices):
                article = df.iloc[idx]
                similarity_score = similarities[idx]
                
                with st.container():
                    st.markdown(f"### {rank+1}. {article['Title']}")
                    
                    col_a, col_b = st.columns([2, 1])
                    with col_a:
                        st.markdown(f"**Category:** {article['Category']}")
                    with col_b:
                        st.markdown(f"**Similarity Score:** `{similarity_score:.4f}`")
                    
                    st.write(article['Description'])
                    st.markdown("---")


# --- NEWS CLASSIFIER MODE ---
elif app_mode == "News Classifier":
    st.header("🏷️ News Category Classifier")
    st.markdown("Enter any news headline or description to predict its category.")

    text_to_classify = st.text_area(
        "Text to Classify:",
        placeholder="e.g., 'The Federal Reserve announced a hike in interest rates today, sending the stock market tumbling.'",
        height=120,
        label_visibility="collapsed"
    )

    if st.button("🏷️ Classify", use_container_width=True, type="primary"):
        if not text_to_classify.strip():
            st.warning("⚠️ Please enter some text to classify.")
        else:
            with st.spinner(f"Classifying with {selected_model_name}..."):
                # Embed the text
                embedding = model.encode(text_to_classify).reshape(1, -1)

                # Predict
                prediction_index = classifier.predict(embedding)[0]
                predicted_category = CLASS_MAP[prediction_index]

                # Get probabilities
                probabilities = classifier.predict_proba(embedding)[0]
                confidence = probabilities.max() * 100

            # Display result
            st.markdown("### Prediction Results")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric(label="Predicted Category", value=predicted_category)
            with col2:
                st.metric(label="Confidence", value=f"{confidence:.2f}%")
            
            # Show probability distribution
            st.markdown("#### Category Probabilities")
            prob_df = {CLASS_MAP[i+1]: f"{prob*100:.2f}%" for i, prob in enumerate(probabilities)}
            st.json(prob_df)


# --- FOOTER ---
st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    ### About This Version
    This is the **in-memory** version that doesn't require Docker or Qdrant.
    
    **Trade-offs:**
    - ✅ No Docker required
    - ✅ Simpler setup
    - ❌ Slower for large datasets
    - ❌ Re-generates embeddings on restart
    
    For production use, see the Qdrant version in `app.py`.
    """
)

