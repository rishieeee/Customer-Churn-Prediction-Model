"""
Master execution script for the complete Telco Churn ML pipeline.

This script orchestrates all 13 steps of the machine learning pipeline:
1. Problem definition (done)
2. Data loading
3. Data inspection
4. Data cleaning
5. Category standardization
6. Encoding
7. Train-test split
8. Feature scaling
9. Model training (+ cross-validation)
10. Evaluation
11. Cross-validation analysis
12. Feature importance
13. Model comparison

Run this script to execute the entire pipeline end-to-end.
"""

import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================================
# STEP 1-8: PREPROCESSING (Data Loading through Scaling)
# ============================================================================

def run_preprocessing():
    """
    Execute preprocessing pipeline steps 1-8.
    
    Covers: Problem definition, data loading, inspection, cleaning,
    standardization, encoding, train-test split, feature scaling.
    """
    print("\n" + "="*80)
    print("STEP 1-8: DATA PREPROCESSING PIPELINE")
    print("="*80)
    
    try:
        from src.preprocess import (
            load_raw, clean_data, encode_features, split_scale, save_processed
        )
        
        # Load raw data
        print("\n[1] Loading raw data...")
        raw_df = load_raw(r"data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
        print(f"    ✓ Loaded {raw_df.shape[0]} rows × {raw_df.shape[1]} columns")
        
        # Clean data
        print("\n[2-5] Cleaning & standardizing data...")
        cleaned_df = clean_data(raw_df)
        print(f"    ✓ Cleaned data: {cleaned_df.shape}")
        print(f"    ✓ Removed customerID, standardized service categories")
        
        # Encode features
        print("\n[6] Encoding categorical features...")
        encoded_df = encode_features(cleaned_df)
        print(f"    ✓ Encoded data: {encoded_df.shape}")
        print(f"    ✓ All columns numeric: {encoded_df.dtypes.apply(lambda x: x in ['int64', 'float64']).all()}")
        
        # Split and scale
        print("\n[7-8] Splitting data (80/20) and scaling features...")
        X_train, X_test, y_train, y_test, scaler = split_scale(encoded_df)
        print(f"    ✓ Training: {X_train.shape[0]} samples")
        print(f"    ✓ Test: {X_test.shape[0]} samples")
        print(f"    ✓ Features scaled with StandardScaler")
        
        # Save processed data
        print("\n    Saving processed data...")
        save_processed(X_train, r"data/processed/X_train_scaled.csv")
        save_processed(X_test, r"data/processed/X_test_scaled.csv")
        save_processed(y_train.to_frame(), r"data/processed/y_train.csv")
        save_processed(y_test.to_frame(), r"data/processed/y_test.csv")
        save_processed(encoded_df, r"data/processed/telco_churn_clean.csv")
        
        import joblib
        import os
        os.makedirs('artifacts', exist_ok=True)
        joblib.dump(scaler, 'artifacts/scaler.pkl')
        
        print("    ✓ All files saved to data/processed/ and artifacts/")
        
        return True
        
    except Exception as e:
        print(f"\n    ✗ ERROR in preprocessing: {str(e)}")
        return False


# ============================================================================
# STEP 9-13: MODEL TRAINING & EVALUATION
# ============================================================================

def run_model_training():
    """
    Execute model training pipeline steps 9-13.
    
    Covers: Model training with CV, evaluation, cross-validation,
    feature importance, and model comparison.
    """
    print("\n" + "="*80)
    print("STEP 9-13: MODEL TRAINING & EVALUATION")
    print("="*80)
    
    try:
        from src.preprocess import (
            load_raw, clean_data, encode_features, split_scale
        )
        from src.train import run_training_experiments, print_experiment_summary
        
        # Load prepared data
        print("\n[9] Loading training data...")
        import pandas as pd
        X_train = pd.read_csv("data/processed/X_train_scaled.csv", index_col=0)
        X_test = pd.read_csv("data/processed/X_test_scaled.csv", index_col=0)
        y_train = pd.read_csv("data/processed/y_train.csv").squeeze()
        y_test = pd.read_csv("data/processed/y_test.csv").squeeze()
        print(f"    ✓ Training data: {X_train.shape}")
        print(f"    ✓ Test data: {X_test.shape}")
        
        # Train models
        print("\n[9] Training 6 models with hyperparameter tuning...")
        print("    Models: LogisticRegression (2), RandomForest (2), XGBoost (2)")
        results = run_training_experiments(X_train, X_test, y_train, y_test)
        
        # Print summary
        print("\n[10-13] Model comparison...")
        print_experiment_summary(results)
        
        return True
        
    except Exception as e:
        print(f"\n    ✗ ERROR in model training: {str(e)}")
        return False


def run_model_evaluation():
    """
    Execute detailed model evaluation.
    
    Generates plots and comprehensive metrics.
    """
    print("\n" + "="*80)
    print("DETAILED MODEL EVALUATION")
    print("="*80)
    
    try:
        from src.evaluate import (
            load_evaluation_data, load_best_model, load_model_metadata,
            print_classification_report, plot_confusion_matrix,
            plot_roc_curve, plot_precision_recall_curve,
            perform_cross_validation, extract_feature_importance,
            plot_feature_importance, print_feature_importance
        )
        
        # Load data and model
        print("\nLoading best model and evaluation data...")
        X_train, X_test, y_train, y_test = load_evaluation_data()
        model = load_best_model()
        metadata = load_model_metadata()
        
        print(f"\nBest Model: {metadata['model_name']}")
        print(f"Model Type: {metadata['model_type']}")
        
        # Generate predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Evaluation metrics
        print("\n[10] Classification Report...")
        print_classification_report(y_test, y_pred, y_pred_proba)
        
        # Plots
        print("\nGenerating visualization plots...")
        plot_confusion_matrix(y_test, y_pred)
        plot_roc_curve(y_test, y_pred_proba)
        plot_precision_recall_curve(y_test, y_pred_proba)
        
        # Cross-validation
        print("\n[11] Cross-Validation Analysis...")
        cv_scores = perform_cross_validation(model, X_train, y_train, cv_folds=5)
        
        # Feature importance
        print("\n[12] Feature Importance Analysis...")
        feature_importance_df = extract_feature_importance(
            model, X_train.columns.tolist(), metadata['model_type']
        )
        
        if feature_importance_df is not None:
            print_feature_importance(feature_importance_df, top_n=15)
            plot_feature_importance(feature_importance_df, top_n=15)
        
        # Summary
        print("\n" + "="*80)
        print("EVALUATION COMPLETE")
        print("="*80)
        print("\nGenerated Files:")
        print("  ✓ reports/confusion_matrix.png")
        print("  ✓ reports/roc_curve.png")
        print("  ✓ reports/precision_recall_curve.png")
        print("  ✓ reports/feature_importance.png")
        
        return True
        
    except Exception as e:
        print(f"\n    ✗ ERROR in evaluation: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def run_unit_tests():
    """
    Execute unit tests for preprocessing module.
    """
    print("\n" + "="*80)
    print("UNIT TESTS - PREPROCESSING MODULE")
    print("="*80)
    
    try:
        import subprocess
        result = subprocess.run(
            ["pytest", "tests/tests.py", "-v", "--tb=short"],
            capture_output=False
        )
        return result.returncode == 0
        
    except Exception as e:
        print(f"\n    ✗ ERROR running tests: {str(e)}")
        return False


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Execute complete ML pipeline.
    """
    print("\n")
    print("█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + "  TELCO CUSTOMER CHURN PREDICTION - COMPLETE ML PIPELINE".center(78) + "█")
    print("█" + "  13-Step Machine Learning Workflow".center(78) + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)
    
    start_time = time.time()
    
    # Step 1-8: Preprocessing
    success_preprocess = run_preprocessing()
    
    if not success_preprocess:
        print("\n✗ Preprocessing failed. Stopping pipeline.")
        return False
    
    # Step 9-13: Model Training
    success_training = run_model_training()
    
    if not success_training:
        print("\n✗ Model training failed. Continuing with evaluation...")
    
    # Detailed Evaluation
    success_evaluation = run_model_evaluation()
    
    # Unit Tests
    print("\nOptional: Running unit tests...")
    success_tests = run_unit_tests()
    
    # Final Summary
    elapsed_time = time.time() - start_time
    
    print("\n" + "█" * 80)
    print("█" + " " * 78 + "█")
    print("█" + "  PIPELINE EXECUTION COMPLETE".center(78) + "█")
    print("█" + " " * 78 + "█")
    print("█" * 80)
    
    print(f"\nTotal Execution Time: {elapsed_time:.2f} seconds")
    
    print("\n✅ SUMMARY:")
    print(f"  Preprocessing: {'✓ SUCCESS' if success_preprocess else '✗ FAILED'}")
    print(f"  Model Training: {'✓ SUCCESS' if success_training else '✗ FAILED'}")
    print(f"  Evaluation: {'✓ SUCCESS' if success_evaluation else '✗ FAILED'}")
    print(f"  Unit Tests: {'✓ SUCCESS' if success_tests else '✗ FAILED'}")
    
    print("\n📊 OUTPUTS:")
    print("  Data: data/processed/")
    print("  Models: artifacts/")
    print("  Reports: reports/")
    print("  Logs: MLflow in mlruns/")
    
    print("\n📖 Next Steps:")
    print("  1. Review reports/ for visualizations")
    print("  2. Check README.md for detailed documentation")
    print("  3. Use src/model.py for predictions on new data")
    print("  4. Run mlflow ui to see experiment tracking")
    
    return success_preprocess and success_evaluation


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
