"""
Evaluate all trained models on test set.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import logging

from src.config import PROCESSED_DATA_DIR
from src.models.xgboost_model import QuoteXGBoost
from src.models.bilstm_model import QuoteBiLSTM
from src.models.bert_model import QuoteBERT

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    
    logger.info("="*80)
    logger.info("MODEL EVALUATION ON TEST SET")
    logger.info("="*80)
    
    # Load test data
    ml_data_dir = PROCESSED_DATA_DIR / "ml_data"
    test_df = pd.read_parquet(ml_data_dir / "test.parquet")
    
    logger.info(f"\nTest set: {len(test_df):,} examples")
    logger.info(f"Classes: {test_df['label'].value_counts().to_dict()}\n")
    
    models_dir = Path("models")
    results = {}
    
    # XGBoost
    logger.info("="*80)
    logger.info("1/3: XGBOOST")
    logger.info("="*80)
    
    feature_cols = [c for c in test_df.columns if c not in ['quotation', 'speaker', 'label']]
    X_test = test_df[feature_cols]
    y_test = test_df['label']
    
    xgb = QuoteXGBoost.load(models_dir / "xgboost_model.pkl")
    results['XGBoost'] = xgb.evaluate(X_test, y_test, "test")
    
    # BiLSTM
    logger.info("\n" + "="*80)
    logger.info("2/3: BILSTM")
    logger.info("="*80)
    
    X_test_bilstm = test_df['quotation'] + " [AUTHOR] " + test_df['speaker']
    
    bilstm = QuoteBiLSTM.load(models_dir / "bilstm_model.pth")
    results['BiLSTM'] = bilstm.evaluate(X_test_bilstm, y_test, "test")
    
    # BERT
    logger.info("\n" + "="*80)
    logger.info("3/3: BERT")
    logger.info("="*80)
    
    X_test_bert = test_df['quotation'] + " [SEP] " + test_df['speaker']
    
    bert = QuoteBERT.load(models_dir / "bert_model.pth")
    results['BERT'] = bert.evaluate(X_test_bert, y_test, "test")
    
    # Summary
    logger.info("\n" + "="*80)
    logger.info("FINAL COMPARISON")
    logger.info("="*80)
    
    comparison = []
    for model_name, res in results.items():
        comparison.append({
            'Model': model_name,
            'Accuracy': f"{res['accuracy']:.4f}",
            'Precision': f"{res['precision']:.4f}",
            'Recall': f"{res['recall']:.4f}",
            'F1': f"{res['f1']:.4f}"
        })
    
    comparison_df = pd.DataFrame(comparison)
    comparison_df = comparison_df.sort_values('Accuracy', ascending=False)
    
    logger.info(f"\n{comparison_df.to_string(index=False)}")
    
    # Save results
    results_dir = Path("evaluation_results")
    results_dir.mkdir(exist_ok=True)
    
    comparison_df.to_csv(results_dir / "model_comparison.csv", index=False)
    
    logger.info(f"\n{'='*80}")
    logger.info("✅ EVALUATION COMPLETE")
    logger.info("="*80)
    logger.info(f"\nResults saved: evaluation_results/model_comparison.csv")
    
    best = comparison_df.iloc[0]
    logger.info(f"\n🏆 Best Model: {best['Model']} ({best['Accuracy']} accuracy)")


if __name__ == "__main__":
    main()