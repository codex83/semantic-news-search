"""
Semantic News Search and Classification Web Application

A Streamlit app that provides:
1. Semantic search over news articles using vector similarity
2. Real-time news classification using pre-trained models

Models supported:
- all-MiniLM-L6-v2 (lightweight, fast)
- BAAI/bge-base-en-v1.5 (higher quality)
"""

import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import streamlit as st
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
import joblib


# --- CONFIGURATION ---
MODEL_CONFIG = {
    "all-MiniLM-L6-v2": {
        "collection_name": "news_minilm",
        "classifier_path": "models/classifier_minilm.joblib",
    },
    "BAAI/bge-base-en-v1.5": {
        "collection_name": "news_bge_base",
        "classifier_path": "models/classifier_bge.joblib",
    },
}

CLASS_MAP = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}


# --- LOAD MODELS ---
@st.cache_resource
def load_models_and_client():
    """Loads all embedding models, classifiers, and Qdrant client (cached)."""
    loaded_models = {}
    loaded_classifiers = {}

    for model_name, config in MODEL_CONFIG.items():
        st.write(f"Loading {model_name}...")
        loaded_models[model_name] = SentenceTransformer(model_name)
        loaded_classifiers[model_name] = joblib.load(config["classifier_path"])

    st.write("Connecting to Qdrant...")
    client = QdrantClient(url="http://localhost:6333")

    return loaded_models, loaded_classifiers, client


# --- STREAMLIT UI SETUP ---
st.set_page_config(
    page_title="Semantic News Search",
    page_icon="📰",
    layout="wide"
)

# Load resources
try:
    with st.spinner("Loading models and connecting to database..."):
        loaded_models, loaded_classifiers, client = load_models_and_client()
    st.success("✓ All models loaded successfully!")
except FileNotFoundError as e:
    st.error(f"❌ Model files not found. Please run `python train_and_load.py` first.")
    st.stop()
except Exception as e:
    st.error(f"❌ Error loading models: {e}")
    st.stop()


# --- SIDEBAR CONFIGURATION ---
st.sidebar.title("⚙️ Configuration")
selected_model_name = st.sidebar.selectbox(
    "Choose Embedding Model:", 
    list(MODEL_CONFIG.keys()),
    help="Select which sentence transformer model to use"
)

st.sidebar.markdown("---")
app_mode = st.sidebar.selectbox(
    "Choose Application:", 
    ["News Search", "News Classifier"],
    help="Switch between semantic search and text classification"
)

# Get resources for selected model
model = loaded_models[selected_model_name]
classifier = loaded_classifiers[selected_model_name]
collection_name = MODEL_CONFIG[selected_model_name]["collection_name"]

# --- MAIN INTERFACE ---
st.title("📰 Semantic News Search & Classification")
st.markdown(f"**Current Model:** `{selected_model_name}` | **Mode:** `{app_mode}`")
st.markdown("---")

# --- NEWS SEARCH MODE ---
if app_mode == "News Search":
    st.header("🔍 Semantic News Search")
    st.markdown(
        "Enter a query to find semantically similar news articles. "
        "The search uses vector embeddings to understand meaning, not just keywords."
    )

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
                query_vector = model.encode(query).tolist()

                # Search Qdrant
                search_results = client.search(
                    collection_name=collection_name, 
                    query_vector=query_vector, 
                    limit=num_results
                )

            # Display results
            if not search_results:
                st.info("No results found.")
            else:
                st.success(f"Found {len(search_results)} matching articles:")
                
                for i, result in enumerate(search_results):
                    with st.container():
                        st.markdown(f"### {i+1}. {result.payload['title']}")
                        
                        col_a, col_b = st.columns([2, 1])
                        with col_a:
                            st.markdown(f"**Category:** {result.payload['category']}")
                        with col_b:
                            st.markdown(f"**Similarity Score:** `{result.score:.4f}`")
                        
                        st.write(result.payload["description"])
                        st.markdown("---")


# --- NEWS CLASSIFIER MODE ---
elif app_mode == "News Classifier":
    st.header("🏷️ News Category Classifier")
    st.markdown(
        "Enter any news headline or description to predict its category. "
        "The model classifies text into: World, Sports, Business, or Sci/Tech."
    )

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

                # Predict using the classifier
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
    ### About
    This application demonstrates semantic search and text classification 
    using sentence transformers and vector databases.
    
    **Tech Stack:**
    - Sentence Transformers
    - Qdrant Vector DB
    - Streamlit
    - Scikit-learn
    """
)

