"""
Train XGBoost model on numerical features.
Optimized for speed.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import logging

from src.config import PROCESSED_DATA_DIR
from src.models.xgboost_model import QuoteXGBoost

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    
    logger.info("="*80)
    logger.info("TRAINING XGBOOST")
    logger.info("="*80)
    
    # Load data
    ml_data_dir = PROCESSED_DATA_DIR / "ml_data"
    
    logger.info("Loading training data")
    train_df = pd.read_parquet(ml_data_dir / "train.parquet")
    val_df = pd.read_parquet(ml_data_dir / "val.parquet")
    
    logger.info(f"✓ Train: {len(train_df):,}")
    logger.info(f"✓ Val: {len(val_df):,}")
    
    # Separate features and labels
    feature_cols = [c for c in train_df.columns if c not in ['quotation', 'speaker', 'label']]
    
    X_train = train_df[feature_cols]
    y_train = train_df['label']
    
    X_val = val_df[feature_cols]
    y_val = val_df['label']
    
    logger.info(f"Features: {len(feature_cols)}")
    
    # Train model (optimized hyperparameters)
    model = QuoteXGBoost(
        n_estimators=100,  # Reduced from 200 for speed
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    
    model.train(X_train, y_train, X_val, y_val)
    
    # Evaluate on validation
    logger.info("\n" + "="*80)
    logger.info("VALIDATION RESULTS")
    logger.info("="*80)
    
    val_results = model.evaluate(X_val, y_val, "validation")
    
    # Feature importance
    model.get_feature_importance(top_n=15)
    
    # Save model
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / "xgboost_model.pkl"
    model.save(model_path)
    
    logger.info(f"\n{'='*80}")
    logger.info("✅ TRAINING COMPLETE")
    logger.info("="*80)
    logger.info(f"Model saved: {model_path}")
    logger.info(f"Validation accuracy: {val_results['accuracy']:.4f}")


if __name__ == "__main__":
    main()