"""
Clean raw JSONL files BEFORE building database.
Processes files one by one (memory-safe).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import re
import logging
from tqdm import tqdm
from src.config import QUOTEBANK_FILES

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


BLACKLISTED_AUTHORS = [
    'lailah gifty akita', 'matshona dhliwayo', 'amit kalantri', 
    'debasish mridha', 'roy t. bennett', 'shannon l. alder',
    'germany kent', 'suzy kassem', 'nitin namdeo', 'avijeet das',
    'ken poirot', 'ziad k. abdelnour', 'hiral nagda', 'tapan ghosh',
    'munia khan', 'idowu koyenikan', 'jonathan lockwood huie',
    'byron pulsifer', 'catherine pulsifer', 'renae a. sauter',
    'tai sheridan', 'anthony t. hincks', 'r.h. sin', 'atticus',
    'beau taplin', 'nayyirah waheed', 'nikki rowe', 'donna goddard',
    'renae gilley', 'mokokoma mokhonoana', 'aisha s. kingu',
    'dr. roopleen', 'shubham shukla', 'christine e. szymanski',
    'avina celeste', 'vikrmn', 'abhijit naskar', 'aayush jain',
]


def normalize_text(text: str, remove_punctuation: bool = False) -> str:
    if not text:
        return ""
    text = text.lower()
    if remove_punctuation:
        text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def clean_file(input_file: Path) -> None:
    logger.info(f"\n{'='*80}")
    logger.info(f"Processing: {input_file.name}")
    logger.info('='*80)
    
    records = []
    seen = set()
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Reading"):
            try:
                record = json.loads(line.strip())
                
                quotation = record.get('quotation', '').strip()
                speaker = record.get('speaker', '').strip()
                
                if not quotation or not speaker or len(quotation) < 20:
                    continue
                
                quotation_clean = normalize_text(quotation, remove_punctuation=True)
                speaker_clean = normalize_text(speaker, remove_punctuation=False)
                
                if not quotation_clean or not speaker_clean:
                    continue
                
                if speaker_clean in BLACKLISTED_AUTHORS:
                    continue
                
                dedup_key = f"{quotation_clean}|||{speaker_clean}"
                if dedup_key in seen:
                    continue
                seen.add(dedup_key)
                
                records.append({
                    'quotation': quotation_clean,
                    'speaker': speaker_clean
                })
                
            except:
                continue
    
    logger.info(f"✓ Loaded {len(records):,} unique, valid records")
    
    temp_file = input_file.with_suffix('.tmp.jsonl')
    
    with open(temp_file, 'w', encoding='utf-8') as f:
        for record in tqdm(records, desc="Writing"):
            f.write(json.dumps(record) + '\n')
    
    original_size = input_file.stat().st_size / (1024 * 1024)
    new_size = temp_file.stat().st_size / (1024 * 1024)
    
    logger.info(f"✓ Original: {original_size:.2f} MB → New: {new_size:.2f} MB")
    logger.info(f"✓ Reduction: {((original_size - new_size) / original_size * 100):.1f}%")
    
    input_file.unlink()
    temp_file.rename(input_file)
    
    logger.info(f"✓ Replaced: {input_file.name}")


def main():
    logger.info("="*80)
    logger.info("CLEANING RAW JSONL FILES")
    logger.info("="*80)
    
    total_processed = 0
    
    for file_path in QUOTEBANK_FILES:
        if not file_path.exists():
            logger.warning(f"⚠️  Not found: {file_path.name}")
            continue
        
        clean_file(file_path)
        total_processed += 1
    
    logger.info(f"\n{'='*80}")
    logger.info(f"✅ COMPLETE - Processed {total_processed} files")
    logger.info("="*80)


if __name__ == "__main__":
    main()