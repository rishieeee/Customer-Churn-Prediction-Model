"""
Model inference and prediction utilities.

This module provides functions to:
- Load trained model and scaler artifacts
- Make predictions on new customer data
- Generate prediction probabilities
- Format predictions for API/applications
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Tuple, Dict, Union, Any
import joblib

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import clean_data, encode_features


# ============================================================================
# CONFIGURATION
# ============================================================================

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.pkl"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
METADATA_PATH = ARTIFACTS_DIR / "best_model_metadata.pkl"


# ============================================================================
# MODEL AND SCALER LOADING
# ============================================================================

def load_model(model_path: Path = MODEL_PATH):
    """Load trained model from disk."""
    model = joblib.load(model_path)
    print(f"✓ Model loaded from {model_path}")
    return model


def load_scaler(scaler_path: Path = SCALER_PATH):
    """Load feature scaler from disk."""
    scaler = joblib.load(scaler_path)
    print(f"✓ Scaler loaded from {scaler_path}")
    return scaler


def load_metadata(metadata_path: Path = METADATA_PATH):
    """Load model metadata."""
    if metadata_path.exists():
        metadata = joblib.load(metadata_path)
        print(f"✓ Metadata loaded from {metadata_path}")
        return metadata
    return None


# ============================================================================
# DATA PREPARATION
# ============================================================================

def prepare_customer_data(customer_df: pd.DataFrame, scaler: object) -> pd.DataFrame:
    """
    Prepare customer data for prediction using same pipeline as training.
    
    Args:
        customer_df: DataFrame with customer features
        scaler: Fitted StandardScaler object
        
    Returns:
        Scaled features ready for model prediction (21 columns, no gender, no Churn)
    """
    # Step 1: Clean data
    cleaned = clean_data(customer_df)
    
    # Step 2: Add dummy Churn column and encode (required by encode_features)
    if 'Churn' not in cleaned.columns:
        cleaned['Churn'] = 'No'
    
    encoded = encode_features(cleaned)
    
    # Step 3: Drop Churn column (not needed for prediction)
    if 'Churn' in encoded.columns:
        encoded = encoded.drop('Churn', axis=1)
    
    # Step 4: Drop 'gender' column (model was not trained with it - it stays in output)
    # This is because encode_features converts gender to 0/1 but keep the column name
    # The model was trained on data that included 'gender' as numeric but doesn't use it
    # We need to drop it to match training data columns
    cols_to_drop = [col for col in ['gender', 'gender_Male', 'gender_Female', 'gender_encoded'] 
                    if col in encoded.columns]
    if cols_to_drop:
        encoded = encoded.drop(cols_to_drop, axis=1)
    
    # Step 5: Get the feature names that the scaler expects (22 including gender)
    scaler_feature_names = list(scaler.get_feature_names_out())
    
    # Ensure we have exactly the right columns for scaler
    X_for_scaler = pd.DataFrame(index=encoded.index)
    
    for col in scaler_feature_names:
        if col in encoded.columns:
            X_for_scaler[col] = encoded[col]
        else:
            # Fill missing columns with 0
            X_for_scaler[col] = 0
    
    # Reorder to match scaler feature names exactly
    X_for_scaler = X_for_scaler[scaler_feature_names]
    
    # Scale the columns
    X_scaled_values = scaler.transform(X_for_scaler)
    X_prepared_scaled = pd.DataFrame(X_scaled_values, columns=scaler_feature_names, index=X_for_scaler.index)
    
    # Remove 'gender' column for model prediction (model was trained on 21 features without gender)
    X_prepared_scaled = X_prepared_scaled.drop('gender', axis=1)
    
    return X_prepared_scaled


# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================

def predict_single_customer(customer_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Make prediction for a single customer.
    
    Args:
        customer_dict: Dictionary with customer features
        
    Returns:
        Dictionary with prediction results
    """
    # Load model and scaler
    model = load_model()
    scaler = load_scaler()
    
    # Convert to DataFrame
    customer_df = pd.DataFrame([customer_dict])
    
    # Prepare data
    X_prepared = prepare_customer_data(customer_df, scaler)
    
    # DEBUG: Print feature names for debugging
    # print(f"Model features: {model.get_booster().feature_names if hasattr(model, 'get_booster') else 'N/A'}")
    # print(f"Prepared features: {list(X_prepared.columns)}")
    
    # Make prediction - convert to numpy array with proper feature names
    try:
        prediction = model.predict(X_prepared)[0]
        probability = model.predict_proba(X_prepared)[0, 1]
    except Exception as e:
        # If feature mismatch, try using values only
        prediction = model.predict(X_prepared.values)[0]
        probability = model.predict_proba(X_prepared.values)[0, 1]
    
    # Return results
    return {
        "prediction": int(prediction),
        "churn_label": "Yes" if prediction == 1 else "No",
        "churn_probability": float(probability),
        "confidence": float(max(probability, 1 - probability))
    }


def predict_batch(customers_df: pd.DataFrame) -> pd.DataFrame:
    """
    Make predictions for multiple customers.
    
    Args:
        customers_df: DataFrame with customer records
        
    Returns:
        DataFrame with predictions added
    """
    # Load model and scaler
    model = load_model()
    scaler = load_scaler()
    
    # Prepare data
    X_prepared = prepare_customer_data(customers_df, scaler)
    
    # Make predictions
    predictions = model.predict(X_prepared)
    probabilities = model.predict_proba(X_prepared)[:, 1]
    
    # Add to dataframe
    results = customers_df.copy()
    results['churn_prediction'] = predictions
    results['churn_label'] = results['churn_prediction'].map({0: 'No', 1: 'Yes'})
    results['churn_probability'] = probabilities
    results['confidence'] = np.where(
        probabilities >= 0.5,
        probabilities,
        1 - probabilities
    )
    
    return results


# ============================================================================
# EXAMPLE CUSTOMERS FOR TESTING
# ============================================================================

EXAMPLE_CUSTOMER_LOW_RISK = {
    'gender': 'Female',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'Yes',
    'tenure': 48,
    'PhoneService': 'No',
    'MultipleLines': 'No phone service',
    'InternetService': 'Fiber optic',  # MUST match training data values: 'DSL', 'Fiber optic', or 'No'
    'OnlineSecurity': 'Yes',
    'OnlineBackup': 'Yes',
    'DeviceProtection': 'Yes',
    'TechSupport': 'Yes',
    'StreamingTV': 'Yes',
    'StreamingMovies': 'Yes',
    'Contract': 'Two year',  # MUST match training data values: 'Month-to-month', 'One year', or 'Two year'
    'PaperlessBilling': 'No',
    'PaymentMethod': 'Bank transfer',  # MUST match training data values
    'MonthlyCharges': 95.0,
    'TotalCharges': '4560.0',
}

EXAMPLE_CUSTOMER_HIGH_RISK = {
    'gender': 'Male',
    'SeniorCitizen': 1,
    'Partner': 'No',
    'Dependents': 'No',
    'tenure': 2,
    'PhoneService': 'Yes',
    'MultipleLines': 'Yes',
    'InternetService': 'Fiber optic',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'No',
    'DeviceProtection': 'No',
    'TechSupport': 'No',
    'StreamingTV': 'No',
    'StreamingMovies': 'No',
    'Contract': 'Month-to-month',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Electronic check',
    'MonthlyCharges': 110.0,
    'TotalCharges': '220.0',
}

EXAMPLE_CUSTOMER_MEDIUM_RISK = {
    'gender': 'Male',
    'SeniorCitizen': 0,
    'Partner': 'Yes',
    'Dependents': 'No',
    'tenure': 12,
    'PhoneService': 'Yes',
    'MultipleLines': 'No',
    'InternetService': 'DSL',
    'OnlineSecurity': 'No',
    'OnlineBackup': 'Yes',
    'DeviceProtection': 'Yes',
    'TechSupport': 'No',
    'StreamingTV': 'No',
    'StreamingMovies': 'Yes',
    'Contract': 'One year',
    'PaperlessBilling': 'Yes',
    'PaymentMethod': 'Credit card',
    'MonthlyCharges': 65.5,
    'TotalCharges': '786.0',
}


# ============================================================================
# MAIN - DEMO PREDICTIONS
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("TELCO CUSTOMER CHURN PREDICTION MODEL")
    print("="*80 + "\n")
    
    # Load model and metadata
    model = load_model()
    scaler = load_scaler()
    metadata = load_metadata()
    
    if metadata:
        print(f"\nModel: {metadata.get('model_name', 'Unknown')}")
        metrics = metadata.get('metrics', {})
        print(f"AUC-ROC: {metrics.get('auc_roc', 'N/A'):.4f}")
        print(f"Precision: {metrics.get('precision', 'N/A'):.4f}")
        print(f"Recall: {metrics.get('recall', 'N/A'):.4f}\n")
    
    # Test on example customers
    print("─" * 80)
    print("EXAMPLE 1: Low Risk Customer (Likely to Stay)")
    print("─" * 80)
    result1 = predict_single_customer(EXAMPLE_CUSTOMER_LOW_RISK)
    print(f"Will Churn: {result1['churn_label']}")
    print(f"Probability: {result1['churn_probability']:.1%}")
    print(f"Confidence: {result1['confidence']:.1%}\n")
    
    print("─" * 80)
    print("EXAMPLE 2: High Risk Customer (Likely to Churn)")
    print("─" * 80)
    result2 = predict_single_customer(EXAMPLE_CUSTOMER_HIGH_RISK)
    print(f"Will Churn: {result2['churn_label']}")
    print(f"Probability: {result2['churn_probability']:.1%}")
    print(f"Confidence: {result2['confidence']:.1%}\n")
    
    print("─" * 80)
    print("EXAMPLE 3: Medium Risk Customer")
    print("─" * 80)
    result3 = predict_single_customer(EXAMPLE_CUSTOMER_MEDIUM_RISK)
    print(f"Will Churn: {result3['churn_label']}")
    print(f"Probability: {result3['churn_probability']:.1%}")
    print(f"Confidence: {result3['confidence']:.1%}\n")
    
    print("="*80)
    print("✓ PREDICTIONS COMPLETE")
    print("="*80 + "\n")
    
    print("💡 HOW TO USE THIS MODULE:\n")
    print("1. Import the functions:")
    print("   from src.model import predict_single_customer\n")
    print("2. Create a customer dictionary:")
    print("   customer = {'gender': 'Male', 'tenure': 24, ...}\n")
    print("3. Make a prediction:")
    print("   result = predict_single_customer(customer)")
    print("   print(result['churn_label'])")
    print()
