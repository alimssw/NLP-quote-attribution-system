# Quote Attribution System


**Automated verification of viral quotes using NLP and machine learning**

---

# !!! THIS FOLDER WAS UPDATED WITHOUT THE /DATA AND THE /MODELS FOLDERS TO GET THEM PLEASE FIRST DOWNLOAD THE DATA AND THEN RUN EVERYTHING ACCORDING TO THIS README !!! 

# DATASET LINK : https://zenodo.org/records/4277311 (quotes-2008/09/10/11/12.json.bz2)

## Overview

This system automatically verifies whether a viral quote is correctly attributed to its claimed author. It combats misinformation by detecting misattributed quotes that spread across social media platforms.

**Key Features:**
- ✅ Processes 73 million quotes from Quotebank dataset
- ✅ Semantic search across 5 million quote database using FAISS
- ✅ 95.95% accuracy in detecting misattributions
- ✅ Three ML models: XGBoost, BiLSTM, BERT
- ✅ Interactive web demo

---

## Problem Statement

**The Challenge:**
Millions of quotes circulate online, often misattributed to famous figures (Einstein, Shakespeare, etc.). This creates:
- Misinformation and false credibility
- Historical inaccuracies
- Public opinion manipulation

**Our Solution:**
An NLP system that verifies quote authenticity by:
1. Searching a database of 5M verified quotes
2. Comparing semantic similarity
3. Checking author attribution
4. Classifying as: Authentic, Misattributed, or Paraphrase

---

## System Architecture

```
Input Quote + Author
       ↓
Text Preprocessing (lowercase, remove punctuation)
       ↓
Sentence-BERT Embeddings (384-dim vectors)
       ↓
FAISS Semantic Search (5M quotes database)
       ↓
Feature Extraction (23 numerical features)
       ↓
Classification Models (XGBoost/BiLSTM/BERT)
       ↓
Output: Authentic / Misattributed / Paraphrase
```

---

## Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Running the Pipeline

```bash
# 1. Clean raw data
python scripts/clean_raw_files.py

# 2. Build unified database
python scripts/build_database_chunked.py

# 3. Create development sample
python scripts/create_dev_sample.py

# 4. Build search index
python scripts/build_search_index.py

# 5. Generate training data
python scripts/prepare_training_data.py

# 6. Train models
python scripts/train_xgboost.py
python scripts/train_bilstm.py
python scripts/train_bert.py

# 7. Evaluate
python scripts/evaluate_models.py
```

### Launch Web Demo

```bash
streamlit run app.py
```

---

## Project Structure

```
quote_attribution/
├── data/                      # Datasets (not in repo - 14.6GB)
│   ├───── raw/                # Raw Data (PLEASE PLACE RAW DATA HERE IN JSONL FORMAT)    
    ├──── processed/           # Cleaned data
│   └── indexes/               # FAISS search index
├── models/                    # Trained models (not in repo - 467MB)
├── scripts/                   # Pipeline execution scripts
├── src/                       # Core modules
│   ├── embeddings.py          # Sentence-BERT wrapper
│   ├── search_engine.py       # FAISS search
│   ├── feature_engineering.py # Extract features
│   └── models/                # Model implementations
├── app.py                     # Web demo
└── requirements.txt           # Dependencies
```

---

## Technical Details

### Data Processing
- **Source:** Quotebank dataset (178M quotes, 2008-2020)
- **Used:** 5 years (2008-2012) = 80M quotes
- **Final:** 73M quotes after deduplication
- **Search Index:** 5M quote sample (top 2000 speakers + random)

### NLP Techniques
- **Embeddings:** Sentence-BERT (all-MiniLM-L6-v2, 384-dim)
- **Search:** FAISS IndexFlatIP (exact cosine similarity)
- **Features:** 23 hand-crafted features (similarity, author matching)
- **Models:** XGBoost, BiLSTM (PyTorch), BERT (HuggingFace)

### Novel Techniques
- **FAISS:** 30,000x faster than brute-force search
- **Sentence-BERT:** Better than Word2Vec for semantic meaning
- **Synthetic Labeling:** Generated 25K labeled examples

---

## Use Cases

- **Social Media Verification:** Fact-check viral quotes
- **Journalism:** Verify quote sources before publication
- **Education:** Combat historical misattributions
- **Research:** Analyze quote propagation patterns

---

## Technologies

- **Python 3.12**
- **NLP:** sentence-transformers, transformers (HuggingFace), PyTorch
- **ML:** xgboost, scikit-learn
- **Search:** faiss-cpu
- **Data:** pandas, numpy, pyarrow (Parquet)
- **Web:** Streamlit

---

## Dataset

**Quotebank:** https://zenodo.org/records/4277311
- 80 million quotations (2008-2012)
- Contains speaker, quote text, publication date

---
