"""
Semantic search engine using FAISS.
"""

import numpy as np
from pathlib import Path
from typing import Tuple
import logging

import faiss
import pandas as pd

from src.config import (
    TOP_K_RESULTS,
    SIMILARITY_THRESHOLD
)

logger = logging.getLogger(__name__)


class QuoteSearchEngine:
    
    def __init__(
        self,
        embeddings: np.ndarray = None,
        metadata_df: pd.DataFrame = None,
        use_gpu: bool = False
    ):
        self.embeddings = embeddings
        self.metadata_df = metadata_df
        self.use_gpu = use_gpu
        self.index = None
        self.embedding_dim = embeddings.shape[1] if embeddings is not None else None
        
        if embeddings is not None:
            self.build_index(embeddings)
    
    def build_index(self, embeddings: np.ndarray):
        
        logger.info(f"Building FAISS index for {len(embeddings):,} embeddings")
        
        self.embeddings = embeddings
        self.embedding_dim = embeddings.shape[1]
        
        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings.astype(np.float32))
        
        logger.info(f"✓ Index built with {self.index.ntotal:,} vectors")
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        
        if self.index is None:
            raise ValueError("Index not built")
        
        top_k = top_k or TOP_K_RESULTS
        
        query = query_embedding.reshape(1, -1).astype(np.float32)
        
        similarities, indices = self.index.search(query, top_k)
        
        similarities = similarities[0]
        indices = indices[0]
        
        return similarities, indices
    
    def search_with_metadata(
        self,
        query_embedding: np.ndarray,
        top_k: int = None,
        min_similarity: float = None
    ) -> pd.DataFrame:
        
        if self.metadata_df is None:
            raise ValueError("No metadata available")
        
        min_similarity = min_similarity or SIMILARITY_THRESHOLD
        
        similarities, indices = self.search(query_embedding, top_k)
        
        mask = similarities >= min_similarity
        similarities = similarities[mask]
        indices = indices[mask]
        
        if len(indices) == 0:
            return pd.DataFrame()
        
        results_df = self.metadata_df.iloc[indices].copy()
        results_df['similarity'] = similarities
        
        cols = ['similarity'] + [c for c in results_df.columns if c != 'similarity']
        results_df = results_df[cols]
        
        return results_df
    
    def save_index(self, output_path: Path):
        
        if self.index is None:
            raise ValueError("No index to save")
        
        faiss.write_index(self.index, str(output_path))
        
        file_size = output_path.stat().st_size / (1024 * 1024)
        logger.info(f"✓ Saved index ({file_size:.2f} MB)")
    
    @staticmethod
    def load_index(index_path: Path) -> 'QuoteSearchEngine':
        
        logger.info(f"Loading index from: {index_path}")
        index = faiss.read_index(str(index_path))
        
        search_engine = QuoteSearchEngine()
        search_engine.index = index
        search_engine.embedding_dim = index.d
        
        logger.info(f"✓ Loaded {index.ntotal:,} vectors (dim={index.d})")
        
        return search_engine