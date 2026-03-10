"""
Model training and experimentation module.

This module handles:
- Loading preprocessed training data
- Training multiple ML models with different hyperparameters
- Evaluating models on test data
- Logging experiments to MLflow
- Saving the best model to artifacts/
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Any
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.model_selection import cross_val_score, StratifiedKFold

try:
    import mlflow
    import mlflow.sklearn
    import mlflow.xgboost
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("Warning: MLflow not installed. Install with: pip install mlflow")


# ============================================================================
# CONFIGURATION
# ============================================================================

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Ensure artifacts directory exists
ARTIFACTS_DIR.mkdir(exist_ok=True)

# Model hyperparameters to experiment with
MODEL_CONFIGS = {
    "Logistic Regression - Default": {
        "model_type": "LogisticRegression",
        "params": {
            "max_iter": 1000,
            "random_state": 42,
            "solver": "lbfgs"
        }
    },
    "Logistic Regression - L2 Strong": {
        "model_type": "LogisticRegression",
        "params": {
            "max_iter": 1000,
            "random_state": 42,
            "solver": "lbfgs",
            "C": 0.1,  # Stronger regularization
        }
    },
    "Random Forest - 100 Trees": {
        "model_type": "RandomForest",
        "params": {
            "n_estimators": 100,
            "max_depth": 10,
            "random_state": 42,
            "n_jobs": -1,
            "class_weight": "balanced"
        }
    },
    "Random Forest - 200 Trees Deep": {
        "model_type": "RandomForest",
        "params": {
            "n_estimators": 200,
            "max_depth": 15,
            "min_samples_split": 5,
            "random_state": 42,
            "n_jobs": -1,
            "class_weight": "balanced"
        }
    },
    "XGBoost - Default": {
        "model_type": "XGBoost",
        "params": {
            "n_estimators": 100,
            "max_depth": 5,
            "learning_rate": 0.1,
            "random_state": 42,
            "eval_metric": "logloss",
            "scale_pos_weight": 2.75  # Account for class imbalance (73.5% / 26.5%)
        }
    },
    "XGBoost - Tuned": {
        "model_type": "XGBoost",
        "params": {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "eval_metric": "logloss",
            "scale_pos_weight": 2.75
        }
    },
}


# ============================================================================
# DATA LOADING
# ============================================================================

def load_processed_data(data_dir: Path = DATA_PROCESSED_DIR) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.Series, pd.Series
]:
    """
    Load preprocessed training and test data.
    
    Args:
        data_dir: Path to processed data directory
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    X_train_path = data_dir / "X_train_scaled.csv"
    X_test_path = data_dir / "X_test_scaled.csv"
    y_train_path = data_dir / "y_train.csv"
    y_test_path = data_dir / "y_test.csv"
    
    # Load X data (has index from preprocess.py)
    X_train = pd.read_csv(X_train_path, index_col=0)
    X_test = pd.read_csv(X_test_path, index_col=0)
    
    # Load y data - read without index_col, then squeeze to Series
    # (y files don't have explicit index column, just the Churn data)
    y_train = pd.read_csv(y_train_path).squeeze()
    y_test = pd.read_csv(y_test_path).squeeze()
    
    print(f"Loaded training data: X_train {X_train.shape}, y_train {y_train.shape}")
    print(f"Loaded test data: X_test {X_test.shape}, y_test {y_test.shape}")
    
    return X_train, X_test, y_train, y_test


# ============================================================================
# CROSS-VALIDATION
# ============================================================================

def compute_cv_scores(model: Any, X_train: pd.DataFrame, y_train: pd.Series,
                     cv_folds: int = 5) -> Dict[str, float]:
    """
    Compute cross-validation scores for a model.
    
    Args:
        model: Model to evaluate
        X_train: Training features
        y_train: Training target
        cv_folds: Number of cross-validation folds
        
    Returns:
        Dictionary with mean and std of CV scores
    """
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Compute CV scores for different metrics
    cv_accuracy = cross_val_score(model, X_train, y_train, cv=skf, scoring='accuracy')
    cv_f1 = cross_val_score(model, X_train, y_train, cv=skf, scoring='f1')
    cv_auc = cross_val_score(model, X_train, y_train, cv=skf, scoring='roc_auc')
    
    return {
        "cv_accuracy_mean": cv_accuracy.mean(),
        "cv_accuracy_std": cv_accuracy.std(),
        "cv_f1_mean": cv_f1.mean(),
        "cv_f1_std": cv_f1.std(),
        "cv_auc_mean": cv_auc.mean(),
        "cv_auc_std": cv_auc.std(),
    }


# ============================================================================
# MODEL TRAINING
# ============================================================================

def create_model(model_type: str, params: Dict[str, Any]) -> Any:
    """
    Create a model instance based on type and parameters.
    
    Args:
        model_type: Type of model ("LogisticRegression", "RandomForest", "XGBoost")
        params: Dictionary of hyperparameters
        
    Returns:
        Initialized model instance
    """
    if model_type == "LogisticRegression":
        return LogisticRegression(**params)
    elif model_type == "RandomForest":
        return RandomForestClassifier(**params)
    elif model_type == "XGBoost":
        return XGBClassifier(**params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def train_model(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> Any:
    """
    Train a model on training data.
    
    Args:
        model: Model instance to train
        X_train: Training features
        y_train: Training target
        
    Returns:
        Trained model
    """
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, float]:
    """
    Evaluate model on test data and compute metrics.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        
    Returns:
        Dictionary of evaluation metrics
    """
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Metrics
    metrics = {
        "auc_roc": roc_auc_score(y_test, y_pred_proba),
        "f1": f1_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "accuracy": (y_pred == y_test).mean(),
    }
    
    return metrics, y_pred, y_pred_proba


# ============================================================================
# MLFLOW LOGGING
# ============================================================================

def log_experiment(
    model_name: str,
    model_type: str,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    model: Any
) -> str:
    """
    Log experiment details to MLflow.
    
    Args:
        model_name: Name of the model configuration
        model_type: Type of model
        params: Hyperparameters used
        metrics: Evaluation metrics
        model: Trained model instance
        
    Returns:
        Run ID
    """
    if not MLFLOW_AVAILABLE:
        print(f"Skipping MLflow logging (not installed)")
        return None
    
    with mlflow.start_run(run_name=model_name):
        # Log parameters
        mlflow.log_params(params)
        
        # Log metrics
        mlflow.log_metrics(metrics)
        
        # Log model metadata
        mlflow.log_param("model_type", model_type)
        
        # Log model artifact
        model_path = ARTIFACTS_DIR / f"model_{model_name.replace(' ', '_').replace('-', '_')}.pkl"
        joblib.dump(model, model_path)
        mlflow.log_artifact(str(model_path))
        
        run_id = mlflow.active_run().info.run_id
        print(f"Logged to MLflow - Run ID: {run_id}")
        return run_id


# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def run_training_experiments(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    model_configs: Dict = None
) -> Dict[str, Dict[str, Any]]:
    """
    Run training experiments for all model configurations.
    
    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training target
        y_test: Test target
        model_configs: Dictionary of model configurations
        
    Returns:
        Dictionary mapping model names to their results
    """
    if model_configs is None:
        model_configs = MODEL_CONFIGS
    
    results = {}
    best_auc = -1
    best_model_name = None
    best_model = None
    
    print("\n" + "="*80)
    print("STARTING MODEL TRAINING EXPERIMENTS")
    print("="*80 + "\n")
    
    for model_name, config in model_configs.items():
        print(f"\n{'─'*80}")
        print(f"Training: {model_name}")
        print(f"{'─'*80}")
        
        try:
            # Create model
            model_type = config["model_type"]
            params = config["params"]
            model = create_model(model_type, params)
            
            # Train model
            print(f"Training model...")
            model = train_model(model, X_train, y_train)
            
            # Evaluate model on test set
            print(f"Evaluating model on test set...")
            metrics, y_pred, y_pred_proba = evaluate_model(model, X_test, y_test)
            
            # Cross-validation on training set
            print(f"Computing cross-validation scores...")
            cv_scores = compute_cv_scores(model, X_train, y_train, cv_folds=5)
            
            # Store results
            results[model_name] = {
                "model": model,
                "model_type": model_type,
                "params": params,
                "metrics": metrics,
                "cv_scores": cv_scores,
                "y_pred": y_pred,
                "y_pred_proba": y_pred_proba
            }
            
            # Print test results
            print(f"Test Results:")
            for metric_name, metric_value in metrics.items():
                print(f"  {metric_name}: {metric_value:.4f}")
            
            # Print CV results
            print(f"Cross-Validation Results (5-Fold):")
            print(f"  AUC-ROC: {cv_scores['cv_auc_mean']:.4f} (+/- {cv_scores['cv_auc_std']:.4f})")
            print(f"  F1 Score: {cv_scores['cv_f1_mean']:.4f} (+/- {cv_scores['cv_f1_std']:.4f})")
            print(f"  Accuracy: {cv_scores['cv_accuracy_mean']:.4f} (+/- {cv_scores['cv_accuracy_std']:.4f})")
            
            # Log to MLflow
            log_experiment(model_name, model_type, params, metrics, model)
            
            # Track best model (by test AUC-ROC)
            if metrics["auc_roc"] > best_auc:
                best_auc = metrics["auc_roc"]
                best_model_name = model_name
                best_model = model
                
        except Exception as e:
            print(f"ERROR training {model_name}: {str(e)}")
            results[model_name] = {"error": str(e)}
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"\nBest Model: {best_model_name}")
    print(f"Best Test AUC-ROC: {best_auc:.4f}")
    
    # Save best model
    if best_model is not None:
        best_model_path = ARTIFACTS_DIR / "best_model.pkl"
        joblib.dump(best_model, best_model_path)
        print(f"Best model saved to: {best_model_path}")
        
        # Save best model metadata
        metadata = {
            "model_name": best_model_name,
            "model_type": results[best_model_name]["model_type"],
            "params": results[best_model_name]["params"],
            "metrics": results[best_model_name]["metrics"],
            "cv_scores": results[best_model_name]["cv_scores"]
        }
        metadata_path = ARTIFACTS_DIR / "best_model_metadata.pkl"
        joblib.dump(metadata, metadata_path)
        print(f"Metadata saved to: {metadata_path}")
    
    return results


def print_experiment_summary(results: Dict[str, Dict[str, Any]]) -> None:
    """
    Print a summary table of all experiments.
    
    Args:
        results: Dictionary of training results
    """
    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY")
    print("="*80 + "\n")
    
    summary_data = []
    for model_name, result in results.items():
        if "error" in result:
            summary_data.append({
                "Model": model_name,
                "AUC-ROC": "ERROR",
                "F1": "ERROR",
                "Precision": "ERROR",
                "Recall": "ERROR"
            })
        else:
            metrics = result["metrics"]
            summary_data.append({
                "Model": model_name,
                "AUC-ROC": f"{metrics['auc_roc']:.4f}",
                "F1": f"{metrics['f1']:.4f}",
                "Precision": f"{metrics['precision']:.4f}",
                "Recall": f"{metrics['recall']:.4f}"
            })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
    print("\n")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Set MLflow experiment name
    if MLFLOW_AVAILABLE:
        mlflow.set_experiment("telco_churn_experiments")
    
    # Load data
    print("\nLoading preprocessed data...")
    X_train, X_test, y_train, y_test = load_processed_data()
    
    # Run experiments
    results = run_training_experiments(X_train, X_test, y_train, y_test)
    
    # Print summary
    print_experiment_summary(results)
    
    print("\n✓ Model training complete!")
    print(f"Models saved to: {ARTIFACTS_DIR}")
    print(f"Next step: Review best model and run src/evaluate.py for detailed analysis")
