"""
Build FAISS Search Index from dev sample.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import logging
from tqdm import tqdm

from src.config import (
    PROCESSED_DATA_DIR,
    INDEX_DIR,
    EMBEDDINGS_FILE,
    FAISS_INDEX_FILE
)
from src.embeddings import QuoteEmbedder
from src.search_engine import QuoteSearchEngine

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    logger.info("="*80)
    logger.info("BUILDING SEARCH INDEX")
    logger.info("="*80)
    
    dev_sample_file = PROCESSED_DATA_DIR / "quotes_dev_sample.parquet"
    
    if not dev_sample_file.exists():
        logger.error(f"❌ Dev sample not found: {dev_sample_file}")
        return
    
    df = pd.read_parquet(dev_sample_file)
    logger.info(f"Loaded: {len(df):,} quotes")
    
    logger.info(f"\n{'='*80}")
    logger.info("GENERATING EMBEDDINGS")
    logger.info("="*80)
    
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    
    if EMBEDDINGS_FILE.exists():
        logger.info(f"✓ Loading existing embeddings: {EMBEDDINGS_FILE.name}")
        embeddings = np.load(EMBEDDINGS_FILE)
        logger.info(f"✓ Loaded embeddings shape: {embeddings.shape}")
    else:
        logger.info("Generating new embeddings...")
        embedder = QuoteEmbedder()
        embeddings = embedder.encode_quotes(df['quotation'], show_progress=True)
        
        logger.info(f"✓ Embeddings shape: {embeddings.shape}")
        logger.info(f"✓ Memory: {embeddings.nbytes / (1024**2):.1f} MB")
        
        np.save(EMBEDDINGS_FILE, embeddings)
        logger.info(f"✓ Saved: {EMBEDDINGS_FILE.name}")
    
    logger.info(f"\n{'='*80}")
    logger.info("BUILDING FAISS INDEX")
    logger.info("="*80)
    
    search_engine = QuoteSearchEngine()
    search_engine.build_index(embeddings)
    search_engine.metadata_df = df
    
    search_engine.save_index(FAISS_INDEX_FILE)
    logger.info(f"✓ Saved: {FAISS_INDEX_FILE.name}")
    
    logger.info(f"\n{'='*80}")
    logger.info("✅ COMPLETE")
    logger.info("="*80)
    logger.info(f"Indexed {len(df):,} quotes")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)