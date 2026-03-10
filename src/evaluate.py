"""
Model evaluation and analysis module.

This module provides comprehensive evaluation functions:
- ROC-AUC curves and PR curves
- Confusion matrices and classification reports
- Cross-validation scoring
- Feature importance analysis
- Model comparison visualizations
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Any
import joblib
import warnings

from sklearn.metrics import (
    roc_curve, roc_auc_score, auc, confusion_matrix, classification_report,
    precision_recall_curve, f1_score, precision_score, recall_score, accuracy_score
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Create reports directory
REPORTS_DIR.mkdir(exist_ok=True)

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


# ============================================================================
# DATA LOADING
# ============================================================================

def load_evaluation_data(data_dir: Path = DATA_PROCESSED_DIR) -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.Series, pd.Series
]:
    """
    Load preprocessed evaluation data.
    
    Args:
        data_dir: Path to processed data directory
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    X_train = pd.read_csv(data_dir / "X_train_scaled.csv", index_col=0)
    X_test = pd.read_csv(data_dir / "X_test_scaled.csv", index_col=0)
    y_train = pd.read_csv(data_dir / "y_train.csv").squeeze()
    y_test = pd.read_csv(data_dir / "y_test.csv").squeeze()
    
    return X_train, X_test, y_train, y_test


def load_best_model(model_path: Path = ARTIFACTS_DIR / "best_model.pkl"):
    """Load the trained best model from disk."""
    return joblib.load(model_path)


def load_model_metadata(metadata_path: Path = ARTIFACTS_DIR / "best_model_metadata.pkl"):
    """Load model metadata (name, params, metrics) from disk."""
    return joblib.load(metadata_path)


# ============================================================================
# CLASSIFICATION METRICS
# ============================================================================

def compute_classification_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        
    Returns:
        Dictionary of metrics
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    return metrics


def print_classification_report(y_true: pd.Series, y_pred: np.ndarray, 
                                 y_pred_proba: np.ndarray) -> None:
    """
    Print detailed classification report with all metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels (binary)
        y_pred_proba: Predicted probabilities
    """
    print("\n" + "="*80)
    print("CLASSIFICATION REPORT")
    print("="*80 + "\n")
    
    # Standard metrics
    metrics = compute_classification_metrics(y_true, y_pred)
    print("Standard Metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"  {metric_name.upper():15s}: {metric_value:.4f}")
    
    # AUC-ROC
    auc_roc = roc_auc_score(y_true, y_pred_proba)
    print(f"  {'AUC-ROC':15s}: {auc_roc:.4f}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(f"  True Negatives : {cm[0, 0]:5d}")
    print(f"  False Positives: {cm[0, 1]:5d}")
    print(f"  False Negatives: {cm[1, 0]:5d}")
    print(f"  True Positives : {cm[1, 1]:5d}")
    
    # Classification report
    print("\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=['No Churn (0)', 'Churn (1)']))


# ============================================================================
# CONFUSION MATRIX VISUALIZATION
# ============================================================================

def plot_confusion_matrix(y_true: pd.Series, y_pred: np.ndarray, 
                         save_path: Path = REPORTS_DIR / "confusion_matrix.png") -> None:
    """
    Plot and save confusion matrix heatmap.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Path to save figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'])
    plt.title('Confusion Matrix - Best Model', fontsize=14, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Confusion matrix saved to {save_path}")
    plt.close()


# ============================================================================
# ROC CURVE
# ============================================================================

def plot_roc_curve(y_true: pd.Series, y_pred_proba: np.ndarray,
                   save_path: Path = REPORTS_DIR / "roc_curve.png") -> Tuple[float, float]:
    """
    Plot and save ROC-AUC curve.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        save_path: Path to save figure
        
    Returns:
        Tuple of (fpr, tpr, auc_score)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    auc_score = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2.5, label=f'ROC Curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=11)
    plt.ylabel('True Positive Rate', fontsize=11)
    plt.title('ROC-AUC Curve - Best Model', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ ROC curve saved to {save_path}")
    plt.close()
    
    return fpr, tpr, auc_score


# ============================================================================
# PRECISION-RECALL CURVE
# ============================================================================

def plot_precision_recall_curve(y_true: pd.Series, y_pred_proba: np.ndarray,
                                save_path: Path = REPORTS_DIR / "precision_recall_curve.png") -> None:
    """
    Plot and save Precision-Recall curve.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities
        save_path: Path to save figure
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='green', lw=2.5, label='Precision-Recall Curve')
    plt.xlabel('Recall', fontsize=11)
    plt.ylabel('Precision', fontsize=11)
    plt.title('Precision-Recall Curve - Best Model', fontsize=14, fontweight='bold')
    plt.legend(loc="best", fontsize=10)
    plt.grid(alpha=0.3)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Precision-Recall curve saved to {save_path}")
    plt.close()


# ============================================================================
# CROSS-VALIDATION
# ============================================================================

def perform_cross_validation(model: Any, X_train: pd.DataFrame, y_train: pd.Series,
                            cv_folds: int = 5) -> Dict[str, np.ndarray]:
    """
    Perform stratified k-fold cross-validation.
    
    Args:
        model: Trained model
        X_train: Training features
        y_train: Training target
        cv_folds: Number of folds
        
    Returns:
        Dictionary with cross-validation scores for different metrics
    """
    print("\n" + "="*80)
    print("CROSS-VALIDATION ANALYSIS")
    print("="*80 + "\n")
    
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Compute cross-validation scores
    cv_scores = {}
    
    # Accuracy
    accuracy_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='accuracy')
    cv_scores['accuracy'] = accuracy_scores
    print(f"Accuracy CV Scores: {accuracy_scores}")
    print(f"  Mean: {accuracy_scores.mean():.4f} (+/- {accuracy_scores.std():.4f})\n")
    
    # Precision
    precision_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='precision')
    cv_scores['precision'] = precision_scores
    print(f"Precision CV Scores: {precision_scores}")
    print(f"  Mean: {precision_scores.mean():.4f} (+/- {precision_scores.std():.4f})\n")
    
    # Recall
    recall_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='recall')
    cv_scores['recall'] = recall_scores
    print(f"Recall CV Scores: {recall_scores}")
    print(f"  Mean: {recall_scores.mean():.4f} (+/- {recall_scores.std():.4f})\n")
    
    # F1
    f1_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='f1')
    cv_scores['f1'] = f1_scores
    print(f"F1 CV Scores: {f1_scores}")
    print(f"  Mean: {f1_scores.mean():.4f} (+/- {f1_scores.std():.4f})\n")
    
    # AUC-ROC
    auc_scores = cross_val_score(model, X_train, y_train, cv=skf, scoring='roc_auc')
    cv_scores['auc_roc'] = auc_scores
    print(f"AUC-ROC CV Scores: {auc_scores}")
    print(f"  Mean: {auc_scores.mean():.4f} (+/- {auc_scores.std():.4f})\n")
    
    return cv_scores


# ============================================================================
# FEATURE IMPORTANCE
# ============================================================================

def extract_feature_importance(model: Any, feature_names: list, 
                               model_type: str) -> pd.DataFrame:
    """
    Extract feature importance from model.
    
    Args:
        model: Trained model
        feature_names: List of feature names
        model_type: Type of model (for determining how to extract importance)
        
    Returns:
        DataFrame with features and their importance scores
    """
    if model_type == "LogisticRegression":
        # Use absolute coefficients as importance
        importance = np.abs(model.coef_[0])
    elif model_type in ["RandomForest", "XGBoost"]:
        # Use feature_importances_ attribute
        importance = model.feature_importances_
    else:
        print(f"Feature importance not available for model type: {model_type}")
        return None
    
    # Create DataFrame and sort by importance
    feature_importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importance
    }).sort_values('Importance', ascending=False).reset_index(drop=True)
    
    return feature_importance_df


def plot_feature_importance(feature_importance_df: pd.DataFrame, top_n: int = 15,
                            save_path: Path = REPORTS_DIR / "feature_importance.png") -> None:
    """
    Plot and save top N feature importances as horizontal bar chart.
    
    Args:
        feature_importance_df: DataFrame with features and importances
        top_n: Number of top features to display
        save_path: Path to save figure
    """
    top_features = feature_importance_df.head(top_n)
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(top_features)), top_features['Importance'], color='steelblue')
    plt.yticks(range(len(top_features)), top_features['Feature'])
    plt.xlabel('Importance Score', fontsize=11)
    plt.ylabel('Feature', fontsize=11)
    plt.title(f'Top {top_n} Most Important Features', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Feature importance plot saved to {save_path}")
    plt.close()


def print_feature_importance(feature_importance_df: pd.DataFrame, top_n: int = 15) -> None:
    """
    Print top N feature importances in a formatted table.
    
    Args:
        feature_importance_df: DataFrame with features and importances
        top_n: Number of top features to display
    """
    print("\n" + "="*80)
    print(f"TOP {top_n} FEATURE IMPORTANCES")
    print("="*80 + "\n")
    
    top_features = feature_importance_df.head(top_n)
    print(top_features.to_string(index=True))
    print("\n")


# ============================================================================
# MODEL COMPARISON
# ============================================================================

def plot_model_comparison(results_dict: Dict[str, Dict], 
                         save_path: Path = REPORTS_DIR / "model_comparison.png") -> None:
    """
    Plot comparison of all trained models.
    
    Args:
        results_dict: Dictionary with model results (from train.py)
        save_path: Path to save figure
    """
    # Extract metrics for each model
    models = []
    auc_scores = []
    f1_scores = []
    precision_scores = []
    recall_scores = []
    
    for model_name, result in results_dict.items():
        if "error" not in result:
            models.append(model_name.replace(" - ", "\n"))
            auc_scores.append(result["metrics"]["auc_roc"])
            f1_scores.append(result["metrics"]["f1"])
            precision_scores.append(result["metrics"]["precision"])
            recall_scores.append(result["metrics"]["recall"])
    
    # Create comparison plot
    x = np.arange(len(models))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - 1.5*width, auc_scores, width, label='AUC-ROC', color='steelblue')
    ax.bar(x - 0.5*width, f1_scores, width, label='F1 Score', color='orange')
    ax.bar(x + 0.5*width, precision_scores, width, label='Precision', color='green')
    ax.bar(x + 1.5*width, recall_scores, width, label='Recall', color='red')
    
    ax.set_xlabel('Models', fontsize=11)
    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.legend(fontsize=10)
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Model comparison plot saved to {save_path}")
    plt.close()


# ============================================================================
# MAIN EVALUATION PIPELINE
# ============================================================================

def run_full_evaluation() -> None:
    """
    Run complete evaluation pipeline on best model.
    """
    print("\n" + "="*80)
    print("STARTING MODEL EVALUATION")
    print("="*80)
    
    # Load data
    print("\nLoading evaluation data...")
    X_train, X_test, y_train, y_test = load_evaluation_data()
    
    # Load best model
    print("Loading best model...")
    model = load_best_model()
    metadata = load_model_metadata()
    
    print(f"\nBest Model: {metadata['model_name']}")
    print(f"Model Type: {metadata['model_type']}")
    print(f"Hyperparameters: {metadata['params']}\n")
    
    # Generate predictions
    print("Generating predictions on test set...")
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # 1. Classification Report
    print_classification_report(y_test, y_pred, y_pred_proba)
    
    # 2. Confusion Matrix Plot
    plot_confusion_matrix(y_test, y_pred)
    
    # 3. ROC Curve
    plot_roc_curve(y_test, y_pred_proba)
    
    # 4. Precision-Recall Curve
    plot_precision_recall_curve(y_test, y_pred_proba)
    
    # 5. Cross-Validation
    cv_scores = perform_cross_validation(model, X_train, y_train, cv_folds=5)
    
    # 6. Feature Importance
    print("\n" + "="*80)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("="*80 + "\n")
    
    feature_importance_df = extract_feature_importance(
        model, 
        X_train.columns.tolist(),
        metadata['model_type']
    )
    
    if feature_importance_df is not None:
        print_feature_importance(feature_importance_df, top_n=15)
        plot_feature_importance(feature_importance_df, top_n=15)
    else:
        print("Feature importance not available for this model type.\n")
    
    # Save evaluation summary
    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)
    print(f"\nAll evaluation plots saved to: {REPORTS_DIR}")
    print("\nGenerated Files:")
    print("  ✓ confusion_matrix.png")
    print("  ✓ roc_curve.png")
    print("  ✓ precision_recall_curve.png")
    print("  ✓ feature_importance.png")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    run_full_evaluation()
