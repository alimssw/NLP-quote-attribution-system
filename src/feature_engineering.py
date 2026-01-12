"""
Feature engineering for quote attribution classification.
Extracts features from quote-author pairs for ML models.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import logging

from src.embeddings import QuoteEmbedder
from src.search_engine import QuoteSearchEngine

logger = logging.getLogger(__name__)


class QuoteFeatureExtractor:
    
    def __init__(
        self,
        search_engine: QuoteSearchEngine,
        embedder: QuoteEmbedder,
        metadata_df: pd.DataFrame
    ):
        self.search_engine = search_engine
        self.embedder = embedder
        self.metadata_df = metadata_df
        
        self.speaker_set = set(metadata_df['speaker'].str.lower().unique())
        
        logger.info(f"Feature extractor initialized")
        logger.info(f"Database: {len(metadata_df):,} quotes")
        logger.info(f"Speakers: {len(self.speaker_set):,}")
    
    def extract_features(
        self,
        quote: str,
        claimed_author: str,
        top_k: int = 10
    ) -> Dict[str, float]:
        
        features = {}
        
        # Encode query
        query_embedding = self.embedder.encode_single(quote)
        
        # Search for similar quotes
        results_df = self.search_engine.search_with_metadata(
            query_embedding,
            top_k=top_k,
            min_similarity=0.0
        )
        
        if len(results_df) == 0:
            return self._default_features()
        
        # Similarity scores
        similarities = results_df['similarity'].values
        features['max_similarity'] = float(similarities[0])
        features['mean_similarity'] = float(np.mean(similarities))
        features['std_similarity'] = float(np.std(similarities)) if len(similarities) > 1 else 0.0
        features['median_similarity'] = float(np.median(similarities))
        
        # Top-3 similarities
        for i in range(min(3, len(similarities))):
            features[f'sim_top_{i+1}'] = float(similarities[i])
        
        for i in range(len(similarities), 3):
            features[f'sim_top_{i+1}'] = 0.0
        
        # Author matching
        claimed_author_lower = claimed_author.lower().strip()
        authors_in_results = results_df['speaker'].str.lower().values
        
        # Partial author match function (defined first so we can use it)
        def partial_match(claimed, actual):
            claimed_parts = set(claimed.lower().split())
            actual_parts = set(actual.lower().split())
            return len(claimed_parts & actual_parts) > 0
        
        features['author_exact_match_top1'] = float(
            partial_match(claimed_author, authors_in_results[0]) if len(authors_in_results) > 0 else 0
        )
        
        features['author_exact_match_top3'] = float(
            any(partial_match(claimed_author, a) for a in authors_in_results[:3])
        )
        
        features['author_exact_match_top10'] = float(
            any(partial_match(claimed_author, a) for a in authors_in_results)
        )
        
        features['author_partial_match_top1'] = float(
            partial_match(claimed_author, authors_in_results[0]) if len(authors_in_results) > 0 else 0
        )
        
        features['author_partial_match_top3'] = float(
            any(partial_match(claimed_author, a) for a in authors_in_results[:3])
        )
        
        features['author_in_database'] = float(claimed_author_lower in self.speaker_set)
        
        features['different_author_top1'] = float(
            (authors_in_results[0] != claimed_author_lower) and 
            (similarities[0] > 0.85)
            if len(authors_in_results) > 0 else 0
        )
        
        # Combined features
        features['high_sim_same_author'] = float(
            (similarities[0] > 0.9) and (authors_in_results[0] == claimed_author_lower)
            if len(authors_in_results) > 0 else 0
        )
        
        features['high_sim_diff_author'] = float(
            (similarities[0] > 0.9) and (authors_in_results[0] != claimed_author_lower)
            if len(authors_in_results) > 0 else 0
        )
        
        features['medium_sim_same_author'] = float(
            (0.7 < similarities[0] <= 0.9) and (authors_in_results[0] == claimed_author_lower)
            if len(authors_in_results) > 0 else 0
        )
        
        # Quote characteristics
        features['quote_length'] = float(len(quote))
        features['quote_word_count'] = float(len(quote.split()))
        features['avg_word_length'] = float(np.mean([len(w) for w in quote.split()]))
        
        if len(results_df) > 0:
            top_match = results_df.iloc[0]
            features['length_diff_top1'] = float(abs(len(quote) - len(top_match['quotation'])))
            features['word_count_diff_top1'] = float(
                abs(len(quote.split()) - len(top_match['quotation'].split()))
            )
        else:
            features['length_diff_top1'] = 0.0
            features['word_count_diff_top1'] = 0.0
        
        # Confidence indicators
        features['similarity_gap'] = float(
            similarities[0] - similarities[1] if len(similarities) > 1 else similarities[0]
        )
        
        if len(results_df) >= 3:
            top3_authors = results_df['speaker'].str.lower().values[:3]
            author_consensus = sum(a == top3_authors[0] for a in top3_authors) / 3
            features['author_consensus_top3'] = float(author_consensus)
        else:
            features['author_consensus_top3'] = 0.0
        
        return features
    
    def _default_features(self) -> Dict[str, float]:
        return {
            'max_similarity': 0.0,
            'mean_similarity': 0.0,
            'std_similarity': 0.0,
            'median_similarity': 0.0,
            'sim_top_1': 0.0,
            'sim_top_2': 0.0,
            'sim_top_3': 0.0,
            'author_exact_match_top1': 0.0,
            'author_exact_match_top3': 0.0,
            'author_exact_match_top10': 0.0,
            'author_partial_match_top1': 0.0,
            'author_partial_match_top3': 0.0,
            'author_in_database': 0.0,
            'different_author_top1': 0.0,
            'high_sim_same_author': 0.0,
            'high_sim_diff_author': 0.0,
            'medium_sim_same_author': 0.0,
            'quote_length': 0.0,
            'quote_word_count': 0.0,
            'avg_word_length': 0.0,
            'length_diff_top1': 0.0,
            'word_count_diff_top1': 0.0,
            'similarity_gap': 0.0,
            'author_consensus_top3': 0.0,
        }
    
    def extract_features_batch(
        self,
        df: pd.DataFrame,
        quote_col: str = 'quotation',
        author_col: str = 'speaker'
    ) -> pd.DataFrame:
        
        logger.info(f"Extracting features for {len(df):,} quotes")
        
        features_list = []
        
        from tqdm import tqdm
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting features"):
            quote = row[quote_col]
            author = row[author_col]
            
            features = self.extract_features(quote, author)
            features_list.append(features)
        
        features_df = pd.DataFrame(features_list)
        logger.info(f"✓ Extracted {len(features_df.columns)} features")
        
        return features_df