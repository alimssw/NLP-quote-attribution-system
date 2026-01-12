"""
Build database from pre-cleaned JSONL files.
Processes files one by one (memory-safe).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import logging
import hashlib
from tqdm import tqdm
from src.config import QUOTEBANK_FILES, PROCESSED_DATA_DIR, UNIFIED_QUOTES_FILE

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

INTERMEDIATE_DIR = PROCESSED_DATA_DIR / "intermediate"
INTERMEDIATE_DIR.mkdir(parents=True, exist_ok=True)


def process_file(file_path: Path) -> pd.DataFrame:
    logger.info(f"Processing: {file_path.name}")
    
    quotes_data = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Reading"):
            try:
                import json
                record = json.loads(line.strip())
                
                quotation = record.get('quotation', '').strip()
                speaker = record.get('speaker', '').strip()
                
                if not quotation or not speaker:
                    continue
                
                quote_id = hashlib.md5(
                    f"{quotation}{speaker}".encode()
                ).hexdigest()
                
                quotes_data.append({
                    'id': quote_id,
                    'quotation': quotation,
                    'speaker': speaker
                })
                
            except:
                continue
    
    df = pd.DataFrame(quotes_data)
    logger.info(f"✓ Loaded {len(df):,} quotes")
    
    return df


def get_intermediate_filename(source_file: Path) -> Path:
    try:
        year = source_file.stem.split('-')[1]
        return INTERMEDIATE_DIR / f"quotebank_{year}.parquet"
    except:
        return INTERMEDIATE_DIR / f"{source_file.stem}.parquet"


def process_and_save(file_path: Path) -> int:
    intermediate_file = get_intermediate_filename(file_path)
    
    if intermediate_file.exists():
        logger.info(f"✓ SKIPPING {file_path.name} - Already processed")
        df = pd.read_parquet(intermediate_file)
        return len(df)
    
    df = process_file(file_path)
    
    if len(df) == 0:
        logger.warning(f"⚠️  No quotes from {file_path.name}")
        return 0
    
    df.to_parquet(intermediate_file, index=False, compression='snappy')
    logger.info(f"✓ Saved: {intermediate_file.name}\n")
    
    return len(df)


def load_and_combine() -> pd.DataFrame:
    logger.info(f"\n{'='*80}")
    logger.info("LOADING INTERMEDIATE FILES")
    logger.info('='*80)
    
    intermediate_files = sorted(INTERMEDIATE_DIR.glob("*.parquet"))
    
    if not intermediate_files:
        raise FileNotFoundError(f"No files in {INTERMEDIATE_DIR}")
    
    all_dfs = []
    
    for file_path in intermediate_files:
        df = pd.read_parquet(file_path)
        logger.info(f"{file_path.name}: {len(df):,} quotes")
        all_dfs.append(df)
    
    combined_df = pd.concat(all_dfs, ignore_index=True)
    logger.info(f"Total: {len(combined_df):,} quotes")
    
    return combined_df


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    logger.info(f"\n{'='*80}")
    logger.info("DEDUPLICATING")
    logger.info('='*80)
    logger.info(f"Before: {len(df):,}")
    
    df_deduped = df.drop_duplicates(subset=['id'], keep='first')
    
    removed = len(df) - len(df_deduped)
    logger.info(f"Removed: {removed:,}")
    logger.info(f"After: {len(df_deduped):,}")
    
    return df_deduped


def main():
    logger.info("="*80)
    logger.info("BUILDING DATABASE")
    logger.info("="*80)
    
    total_processed = 0
    
    for file_path in QUOTEBANK_FILES:
        if not file_path.exists():
            logger.warning(f"⚠️  Not found: {file_path.name}")
            continue
        
        count = process_and_save(file_path)
        total_processed += count
    
    logger.info(f"✓ Processed {total_processed:,} total quotes\n")
    
    df = load_and_combine()
    df = deduplicate(df)
    
    logger.info(f"\n{'='*80}")
    logger.info("SAVING FINAL DATABASE")
    logger.info('='*80)
    
    df.to_parquet(UNIFIED_QUOTES_FILE, index=False, compression='snappy')
    
    file_size = UNIFIED_QUOTES_FILE.stat().st_size / (1024 * 1024)
    logger.info(f"✓ Saved: {UNIFIED_QUOTES_FILE.name} ({file_size:.2f} MB)")
    
    logger.info(f"\n{'='*80}")
    logger.info("✅ BUILD COMPLETE")
    logger.info('='*80)
    logger.info(f"Total quotes: {len(df):,}")
    logger.info(f"Unique speakers: {df['speaker'].nunique():,}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("\n⚠️  Interrupted")
        sys.exit(0)
    except Exception as e:
        logger.error(f"\n❌ Error: {e}")
        sys.exit(1)