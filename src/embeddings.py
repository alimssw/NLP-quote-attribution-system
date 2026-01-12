"""
Quote embedding generation using Sentence-BERT.
"""

import numpy as np
from pathlib import Path
from typing import List, Union
import logging

from sentence_transformers import SentenceTransformer
import pandas as pd

from src.config import (
    EMBEDDING_MODEL,
    EMBEDDING_BATCH_SIZE
)

logger = logging.getLogger(__name__)


class QuoteEmbedder:
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or EMBEDDING_MODEL
        logger.info(f"Loading model: {self.model_name}")
        
        self.model = SentenceTransformer(self.model_name, device='cuda')
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        logger.info(f"✓ Model loaded on GPU. Embedding dim: {self.embedding_dim}")
    
    def encode_quotes(
        self,
        quotes: Union[List[str], pd.Series],
        batch_size: int = None,
        show_progress: bool = True
    ) -> np.ndarray:
        
        if isinstance(quotes, pd.Series):
            quotes = quotes.tolist()
        
        batch_size = batch_size or EMBEDDING_BATCH_SIZE
        
        logger.info(f"Encoding {len(quotes):,} quotes (batch size: {batch_size})")
        
        embeddings = self.model.encode(
            quotes,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        logger.info(f"✓ Encoded {len(embeddings):,} quotes")
        
        return embeddings
    
    def encode_single(self, quote: str) -> np.ndarray:
        
        embedding = self.model.encode(
            [quote],
            convert_to_numpy=True,
            normalize_embeddings=True
        )[0]
        
        return embedding
    
    def save_embeddings(self, embeddings: np.ndarray, output_path: Path):
        
        np.save(output_path, embeddings)
        file_size = output_path.stat().st_size / (1024 * 1024)
        logger.info(f"✓ Saved {embeddings.shape[0]:,} embeddings ({file_size:.2f} MB)")
    
    @staticmethod
    def load_embeddings(embeddings_path: Path) -> np.ndarray:
        
        embeddings = np.load(embeddings_path)
        logger.info(f"✓ Loaded {embeddings.shape[0]:,} embeddings")
        
        return embeddings


def generate_and_save_embeddings(
    df: pd.DataFrame,
    output_path: Path = None,
    model_name: str = None
) -> np.ndarray:
    
    from src.config import EMBEDDINGS_FILE
    
    output_path = output_path or EMBEDDINGS_FILE
    
    embedder = QuoteEmbedder(model_name=model_name)
    
    embeddings = embedder.encode_quotes(df['quotation'], show_progress=True)
    
    embedder.save_embeddings(embeddings, output_path)
    
    return embeddings