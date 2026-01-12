"""
Quote Attribution System - Interactive Demo
"""

import streamlit as st
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import PROCESSED_DATA_DIR, FAISS_INDEX_FILE
from src.models.xgboost_model import QuoteXGBoost
from src.models.bilstm_model import QuoteBiLSTM
from src.models.bert_model import QuoteBERT
from src.embeddings import QuoteEmbedder
from src.search_engine import QuoteSearchEngine
from src.feature_engineering import QuoteFeatureExtractor

st.set_page_config(
    page_title="Quote Attribution System",
    page_icon="💬",
    layout="wide"
)


@st.cache_resource
def load_models():
    models_dir = Path("models")
    
    xgb = QuoteXGBoost.load(models_dir / "xgboost_model.pkl")
    bilstm = QuoteBiLSTM.load(models_dir / "bilstm_model.pth")
    bert = QuoteBERT.load(models_dir / "bert_model.pth")
    
    # Load search infrastructure for XGBoost features
    dev_sample = pd.read_parquet(PROCESSED_DATA_DIR / "quotes_dev_sample.parquet")
    embedder = QuoteEmbedder()
    search_engine = QuoteSearchEngine.load_index(FAISS_INDEX_FILE)
    search_engine.metadata_df = dev_sample
    
    feature_extractor = QuoteFeatureExtractor(
        search_engine=search_engine,
        embedder=embedder,
        metadata_df=dev_sample
    )
    
    return xgb, bilstm, bert, feature_extractor


def main():
    st.title("💬 Quote Attribution System")
    st.markdown("**Verify if a quote is correctly attributed to its claimed author**")
    
    # Load models
    with st.spinner("Loading models..."):
        xgb, bilstm, bert, feature_extractor = load_models()
    
    st.success("✅ Models loaded!")
    
    # Input section
    st.subheader("Enter Quote Information")
    
    # Initialize session state
    if 'example_quote' not in st.session_state:
        st.session_state.example_quote = ""
    if 'example_author' not in st.session_state:
        st.session_state.example_author = ""
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        quote = st.text_area(
            "Quote",
            value=st.session_state.example_quote,
            placeholder="Enter the quote text...",
            height=100
        )
    
    with col2:
        author = st.text_input(
            "Claimed Author",
            value=st.session_state.example_author,
            placeholder="e.g., Albert Einstein"
        )
    
    # Examples
    with st.expander("📝 Try Example Quotes"):
        examples = {
            "Test 1": ("Change we can believe in", "Barack Obama"),
            "Test 2": ("It was a long heartfelt service", "Osama bin Laden"),
            "Test 3": ("Men at some time are master of their fate", "William Shakespeare")
        }
        
        st.caption("Note: System works best with quotes from 2008-2012 news articles. Quotes not in database may show as unverifiable.")
        
        for label, (ex_quote, ex_author) in examples.items():
            if st.button(f"{label}: \"{ex_quote}\" - {ex_author}", key=f"btn_{label}"):
                st.session_state.example_quote = ex_quote
                st.session_state.example_author = ex_author
                st.rerun()
    
    # Predict button
    if st.button("🔍 Analyze Quote", type="primary", use_container_width=True):
        if not quote or not author:
            st.error("Please enter both quote and author!")
            return
        
        with st.spinner("Analyzing..."):
            # Preprocess input (match training data preprocessing)
            import re
            quote_clean = quote.lower()
            quote_clean = re.sub(r'[^\w\s]', '', quote_clean)  # Remove punctuation
            quote_clean = ' '.join(quote_clean.split())  # Normalize whitespace
            
            author_clean = author.lower().strip()
            
            # Extract features for XGBoost
            features = feature_extractor.extract_features(quote_clean, author_clean)
            features_df = pd.DataFrame([features])
            
            # Get predictions
            xgb_pred = xgb.predict(features_df)[0]
            xgb_proba = xgb.predict_proba(features_df)[0]
            
            bilstm_input = pd.Series([quote_clean + " [AUTHOR] " + author_clean])
            bilstm_pred = bilstm.predict(bilstm_input)[0]
            
            bert_input = pd.Series([quote_clean + " [SEP] " + author_clean])
            bert_pred = bert.predict(bert_input)[0]
        
        # Display results
        st.subheader("📊 Predictions")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("XGBoost", xgb_pred.upper())
            st.caption(f"Confidence: {max(xgb_proba):.2%}")
        
        with col2:
            st.metric("BiLSTM", bilstm_pred.upper())
        
        with col3:
            st.metric("BERT", bert_pred.upper())
        
        # Consensus
        predictions = [xgb_pred, bilstm_pred, bert_pred]
        consensus = max(set(predictions), key=predictions.count)
        
        if predictions.count(consensus) >= 2:
            st.success(f"✅ **Consensus:** {consensus.upper()}")
        else:
            st.warning("⚠️ **No consensus** - models disagree")
        
        # Explanation
        st.subheader("💡 Explanation")
        
        if xgb_pred == 'authentic':
            st.info("**XGBoost:** Quote found in database with matching author")
        elif xgb_pred == 'misattributed':
            st.warning("**XGBoost:** Quote found but attributed to different author")
        else:
            st.info("**XGBoost:** Similar quote found by same author (paraphrase)")
        
        # Feature importance
        with st.expander("🔍 Top Features (XGBoost)"):
            st.write(f"**Max Similarity:** {features['max_similarity']:.3f}")
            st.write(f"**Author Match:** {'Yes' if features['author_exact_match_top1'] else 'No'}")
            st.write(f"**Author in Database:** {'Yes' if features['author_in_database'] else 'No'}")


if __name__ == "__main__":
    main()