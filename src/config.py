"""
Configuration file for Quote Attribution System.
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "indexes"
LOGS_DIR = PROJECT_ROOT / "logs"

# Ensure directories exist
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, INDEX_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Data files
QUOTEBANK_FILES = [
    RAW_DATA_DIR / "quotes-2008-extracted.jsonl",
    RAW_DATA_DIR / "quotes-2009-extracted.jsonl",
    RAW_DATA_DIR / "quotes-2010-extracted.jsonl",
    RAW_DATA_DIR / "quotes-2011-extracted.jsonl",
    RAW_DATA_DIR / "quotes-2012-extracted.jsonl",
]

# Processed files
UNIFIED_QUOTES_FILE = PROCESSED_DATA_DIR / "quotes_unified.parquet"
DEV_SAMPLE_FILE = PROCESSED_DATA_DIR / "quotes_dev_sample.parquet"
EMBEDDINGS_FILE = INDEX_DIR / "quote_embeddings.npy"
FAISS_INDEX_FILE = INDEX_DIR / "faiss_index.bin"

# Processing settings
MIN_QUOTE_LENGTH = 20
MAX_QUOTE_LENGTH = 1000
PROCESSING_BATCH_SIZE = 10000

# Embedding settings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # 384 dimensions
EMBEDDING_BATCH_SIZE = 512

# Search settings
TOP_K_RESULTS = 10
SIMILARITY_THRESHOLD = 0.7

# Logging
LOG_LEVEL = "INFO"
LOG_FILE = LOGS_DIR / "quote_attribution.log"