"""
Train BERT model on quote + author text.
Final version with 3 epochs (standard for BERT fine-tuning).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import logging

from src.config import PROCESSED_DATA_DIR
from src.models.bert_model import QuoteBERT

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    
    logger.info("="*80)
    logger.info("TRAINING BERT (FINAL)")
    logger.info("="*80)
    
    # Load data
    ml_data_dir = PROCESSED_DATA_DIR / "ml_data"
    
    logger.info("Loading training data")
    train_df = pd.read_parquet(ml_data_dir / "train.parquet")
    val_df = pd.read_parquet(ml_data_dir / "val.parquet")
    
    logger.info(f"✓ Train: {len(train_df):,}")
    logger.info(f"✓ Val: {len(val_df):,}")
    
    # Use quote + author with BERT's [SEP] token
    X_train = train_df['quotation'] + " [SEP] " + train_df['speaker']
    y_train = train_df['label']
    
    X_val = val_df['quotation'] + " [SEP] " + val_df['speaker']
    y_val = val_df['label']
    
    logger.info("Input format: 'quote [SEP] speaker' (BERT separator)")
    logger.info(f"Example: {X_train.iloc[0][:100]}...")
    
    # Train model
    model = QuoteBERT(
        max_len=128,
        batch_size=16,
        epochs=3,
        lr=2e-5
    )
    
    logger.info("\n⚠️  BERT training will take 15-20 minutes on GPU")
    logger.info("    This is normal for transformer models\n")
    
    model.train(X_train, y_train, X_val, y_val)
    
    # Evaluate on validation
    logger.info("\n" + "="*80)
    logger.info("VALIDATION RESULTS")
    logger.info("="*80)
    
    val_results = model.evaluate(X_val, y_val, "validation")
    
    # Save model
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / "bert_model.pth"
    model.save(model_path)
    
    logger.info(f"\n{'='*80}")
    logger.info("✅ TRAINING COMPLETE")
    logger.info("="*80)
    logger.info(f"Model saved: {model_path}")
    logger.info(f"Validation accuracy: {val_results['accuracy']:.4f}")
    logger.info(f"Validation F1: {val_results['f1']:.4f}")


if __name__ == "__main__":
    main()