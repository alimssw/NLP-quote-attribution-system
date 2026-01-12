"""
Create development sample from full database.
Strategy: Top speakers + random sample
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from src.config import UNIFIED_QUOTES_FILE, PROCESSED_DATA_DIR

import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


def create_sample(df: pd.DataFrame, target_size: int = 5_000_000) -> pd.DataFrame:
    logger.info(f"Creating sample (target: {target_size:,} quotes)")
    logger.info(f"Full dataset: {len(df):,} quotes")
    
    samples = []
    
    speaker_counts = df['speaker'].value_counts()
    
    top_n_speakers = 2000
    top_speakers = speaker_counts.head(top_n_speakers).index.tolist()
    
    top_speaker_df = df[df['speaker'].isin(top_speakers)].copy()
    logger.info(f"Top {top_n_speakers} speakers: {len(top_speaker_df):,} quotes")
    
    if len(top_speaker_df) > target_size:
        top_speaker_sample = top_speaker_df.sample(n=target_size, random_state=42)
        return top_speaker_sample.sample(frac=1, random_state=42).reset_index(drop=True)
    
    samples.append(top_speaker_df)
    remaining = target_size - len(top_speaker_df)
    logger.info(f"Remaining to sample: {remaining:,}")
    
    other_df = df[~df['speaker'].isin(top_speakers)].copy()
    
    if remaining > 0 and len(other_df) > 0:
        n_sample = min(remaining, len(other_df))
        random_sample = other_df.sample(n=n_sample, random_state=42)
        logger.info(f"Random sample: {len(random_sample):,} quotes")
        samples.append(random_sample)
    
    sample_df = pd.concat(samples, ignore_index=True)
    sample_df = sample_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    logger.info(f"✓ Sample created: {len(sample_df):,} quotes")
    logger.info(f"✓ Unique speakers: {sample_df['speaker'].nunique():,}")
    
    return sample_df


def main():
    logger.info("="*80)
    logger.info("CREATING DEVELOPMENT SAMPLE")
    logger.info("="*80)
    
    if not UNIFIED_QUOTES_FILE.exists():
        logger.error(f"❌ File not found: {UNIFIED_QUOTES_FILE}")
        return None
    
    df = pd.read_parquet(UNIFIED_QUOTES_FILE)
    logger.info(f"Loaded: {len(df):,} quotes")
    
    sample_df = create_sample(df, target_size=5_000_000)
    
    output_file = PROCESSED_DATA_DIR / "quotes_dev_sample.parquet"
    sample_df.to_parquet(output_file, index=False, compression='snappy')
    
    file_size = output_file.stat().st_size / (1024 * 1024)
    logger.info(f"✓ Saved: {output_file.name} ({file_size:.1f} MB)")
    
    logger.info(f"\n{'='*80}")
    logger.info("✅ COMPLETE")
    logger.info("="*80)
    
    return sample_df


if __name__ == "__main__":
    main()