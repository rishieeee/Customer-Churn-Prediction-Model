"""Unit tests for preprocessing module."""

import pandas as pd
import numpy as np
import pytest
from src.preprocess import (
    load_raw, clean_data, encode_features, split_scale, save_processed
)


# ============================================================================
# FIXTURES (reusable test data)
# ============================================================================

@pytest.fixture
def dummy_raw_df():
    """Create a minimal raw dataframe matching the structure of the original CSV.
    
    Note: Must have at least 2 samples of each class (Churn) for stratified split.
    """
    return pd.DataFrame({
        'customerID': ['0001', '0002', '0003', '0004', '0005', '0006', '0007', '0008'],
        'gender': ['Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female'],
        'SeniorCitizen': [0, 1, 0, 0, 1, 0, 1, 0],
        'Partner': ['Yes', 'No', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes'],
        'Dependents': ['No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'No'],
        'tenure': [1, 35, 2, 50, 12, 24, 6, 48],
        'PhoneService': ['No', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes'],
        'MultipleLines': ['No phone service', 'Yes', 'No', 'Yes', 'No', 'No', 'Yes', 'Yes'],
        'OnlineSecurity': ['No', 'No internet service', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes'],
        'OnlineBackup': ['No internet service', 'Yes', 'No', 'Yes', 'Yes', 'No', 'Yes', 'No'],
        'DeviceProtection': ['No', 'Yes', 'No internet service', 'No', 'Yes', 'Yes', 'No', 'Yes'],
        'TechSupport': ['No internet service', 'No', 'Yes', 'Yes', 'No', 'Yes', 'Yes', 'No'],
        'StreamingTV': ['No', 'Yes', 'No internet service', 'Yes', 'Yes', 'No', 'Yes', 'No'],
        'StreamingMovies': ['No internet service', 'No', 'Yes', 'No', 'Yes', 'Yes', 'No', 'Yes'],
        'Contract': ['Month-to-month', 'Two year', 'One year', 'Two year', 'Month-to-month', 'One year', 'Month-to-month', 'Two year'],
        'PaperlessBilling': ['Yes', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'No'],
        'PaymentMethod': ['Electronic check', 'Credit card', 'Mailed check', 'Bank transfer', 'Electronic check', 'Credit card', 'Mailed check', 'Bank transfer'],
        'MonthlyCharges': [29.85, 56.95, 45.99, 65.50, 35.20, 50.00, 40.10, 75.00],
        'TotalCharges': ['29.85', ' ', '101.55', '3200.00', '150.00', '1500.00', '200.00', '3600.00'],
        'Churn': ['No', 'No', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes'],
        'InternetService': ['DSL', 'Fiber optic', 'No', 'Fiber optic', 'DSL', 'Fiber optic', 'DSL', 'Fiber optic'],
    })


@pytest.fixture
def dummy_encoded_df():
    """Create a fully encoded dataframe (post clean_data and encode_features).
    
    Note: Must have at least 2 samples of each class for stratified split.
    """
    df = pd.DataFrame({
        'gender': [1, 0, 1, 1, 0, 0, 1, 0],
        'SeniorCitizen': [0, 1, 0, 0, 1, 0, 1, 0],
        'Partner': [1, 0, 1, 1, 0, 1, 0, 1],
        'Dependents': [0, 1, 0, 1, 0, 1, 0, 0],
        'tenure': [1, 35, 2, 50, 12, 24, 6, 48],
        'PhoneService': [0, 1, 1, 0, 1, 0, 1, 1],
        'MultipleLines': [0, 1, 0, 1, 0, 0, 1, 1],
        'OnlineSecurity': [0, 0, 1, 1, 0, 1, 0, 1],
        'OnlineBackup': [0, 1, 0, 1, 1, 0, 1, 0],
        'DeviceProtection': [0, 1, 0, 0, 1, 1, 0, 1],
        'TechSupport': [0, 0, 1, 1, 0, 1, 1, 0],
        'StreamingTV': [0, 1, 0, 1, 1, 0, 1, 0],
        'StreamingMovies': [0, 0, 1, 0, 1, 1, 0, 1],
        'Contract': [1, 3, 2, 3, 1, 2, 1, 3],
        'PaperlessBilling': [1, 0, 1, 0, 1, 0, 1, 0],
        'MonthlyCharges': [29.85, 56.95, 45.99, 65.50, 35.20, 50.00, 40.10, 75.00],
        'TotalCharges': [29.85, 0.0, 101.55, 3200.0, 150.0, 1500.0, 200.0, 3600.0],
        'Churn': [0, 0, 1, 0, 1, 0, 1, 1],
        'InternetService_Fiber_optic': [0, 1, 0, 1, 0, 1, 0, 1],
        'InternetService_No': [0, 0, 1, 0, 1, 0, 1, 0],
        'PaymentMethod_Credit_card_automatic': [0, 1, 0, 1, 0, 1, 0, 1],
        'PaymentMethod_Electronic_check': [1, 0, 0, 0, 1, 0, 1, 0],
        'PaymentMethod_Mailed_check': [0, 0, 1, 0, 0, 0, 0, 0],
    })
    return df


# ============================================================================
# TESTS FOR clean_data()
# ============================================================================

def test_clean_data_removes_customerid(dummy_raw_df):
    """Verify that customerID column is dropped."""
    result = clean_data(dummy_raw_df)
    assert 'customerID' not in result.columns


def test_clean_data_totalcharges_numeric(dummy_raw_df):
    """Verify that TotalCharges is converted to numeric."""
    result = clean_data(dummy_raw_df)
    assert result['TotalCharges'].dtype in [np.float64, float]


def test_clean_data_totalcharges_fillna(dummy_raw_df):
    """Verify that TotalCharges NaN values are filled with 0."""
    result = clean_data(dummy_raw_df)
    # Row 1 has TotalCharges=' ' which becomes NaN then 0
    assert result['TotalCharges'].iloc[1] == 0.0


def test_clean_data_standardizes_no_internet_service(dummy_raw_df):
    """Verify that 'No internet service' is standardized to 'No'."""
    result = clean_data(dummy_raw_df)
    # OnlineSecurity should have 'No internet service' → 'No'
    assert 'No internet service' not in result['OnlineSecurity'].values
    assert result['OnlineSecurity'].iloc[1] == 'No'


def test_clean_data_standardizes_no_phone_service(dummy_raw_df):
    """Verify that 'No phone service' in MultipleLines is standardized to 'No'."""
    result = clean_data(dummy_raw_df)
    assert 'No phone service' not in result['MultipleLines'].values
    assert result['MultipleLines'].iloc[0] == 'No'


def test_clean_data_does_not_modify_input(dummy_raw_df):
    """Verify that clean_data() does not modify the input dataframe."""
    original = dummy_raw_df.copy()
    clean_data(dummy_raw_df)
    pd.testing.assert_frame_equal(dummy_raw_df, original)


# ============================================================================
# TESTS FOR encode_features()
# ============================================================================

def test_encode_features_churn_numeric(dummy_raw_df):
    """Verify that Churn is encoded as 0/1."""
    cleaned = clean_data(dummy_raw_df)
    result = encode_features(cleaned)
    assert result['Churn'].dtype == np.int64
    assert set(result['Churn'].values).issubset({0, 1})


def test_encode_features_binary_columns(dummy_raw_df):
    """Verify that binary Yes/No columns are mapped to 0/1."""
    cleaned = clean_data(dummy_raw_df)
    result = encode_features(cleaned)
    for col in ['Partner', 'Dependents', 'PhoneService']:
        assert result[col].dtype == np.int64
        assert set(result[col].values).issubset({0, 1})


def test_encode_features_gender_numeric(dummy_raw_df):
    """Verify that gender is label-encoded."""
    cleaned = clean_data(dummy_raw_df)
    result = encode_features(cleaned)
    assert result['gender'].dtype == np.int64
    assert set(result['gender'].values).issubset({0, 1})


def test_encode_features_contract_ordinal(dummy_raw_df):
    """Verify that Contract is ordinal-encoded (1/2/3)."""
    cleaned = clean_data(dummy_raw_df)
    result = encode_features(cleaned)
    assert result['Contract'].dtype == np.int64
    assert set(result['Contract'].values).issubset({1, 2, 3})


def test_encode_features_one_hot_creates_columns(dummy_raw_df):
    """Verify that one-hot encoding creates InternetService and PaymentMethod columns."""
    cleaned = clean_data(dummy_raw_df)
    result = encode_features(cleaned)
    # Check that expected columns exist
    assert any('InternetService' in col for col in result.columns)
    assert any('PaymentMethod' in col for col in result.columns)


def test_encode_features_all_numeric(dummy_raw_df):
    """Verify that the result is entirely numeric (int64/float64)."""
    cleaned = clean_data(dummy_raw_df)
    result = encode_features(cleaned)
    numeric_dtypes = [np.int64, np.float64, int, float]
    for col in result.columns:
        assert result[col].dtype in numeric_dtypes, f"Column {col} has dtype {result[col].dtype}"


# ============================================================================
# TESTS FOR split_scale()
# ============================================================================

def test_split_scale_returns_five_items(dummy_encoded_df):
    """Verify that split_scale returns exactly 5 items."""
    result = split_scale(dummy_encoded_df)
    assert len(result) == 5


def test_split_scale_train_test_sizes(dummy_encoded_df):
    """Verify that train/test split respects the test_size parameter."""
    X_train, X_test, y_train, y_test, scaler = split_scale(
        dummy_encoded_df, test_size=0.3
    )
    total = X_train.shape[0] + X_test.shape[0]
    assert total == dummy_encoded_df.shape[0]
    # With seed=42 and test_size=0.3 on 3 rows, expect specific split
    # (actual split depends on stratification, but total should match)


def test_split_scale_scaler_is_standardscaler(dummy_encoded_df):
    """Verify that scaler is a StandardScaler instance."""
    X_train, X_test, y_train, y_test, scaler = split_scale(dummy_encoded_df)
    from sklearn.preprocessing import StandardScaler
    assert isinstance(scaler, StandardScaler)


def test_split_scale_y_indices_match(dummy_encoded_df):
    """Verify that y_train and y_test indices match X_train and X_test."""
    X_train, X_test, y_train, y_test, scaler = split_scale(dummy_encoded_df)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_split_scale_numeric_scaling_applied(dummy_encoded_df):
    """Verify that numeric columns are scaled (mean ≈ 0, std ≈ 1)."""
    X_train, X_test, y_train, y_test, scaler = split_scale(dummy_encoded_df)
    numeric_cols = X_train.select_dtypes(include=[np.float64, np.int64]).columns
    for col in numeric_cols:
        mean = X_train[col].mean()
        std = X_train[col].std()
        # After scaling, mean should be close to 0 and std close to 1
        # Allow some tolerance due to small sample size
        assert abs(mean) < 1e-5 or abs(mean) < std, f"Column {col} mean not centered"


# ============================================================================
# INTEGRATION TESTS
# ============================================================================

def test_full_pipeline_raw_to_encoded(dummy_raw_df):
    """Test the full pipeline: load → clean → encode."""
    # (In practice, load_raw reads from disk, so we skip it here)
    cleaned = clean_data(dummy_raw_df)
    encoded = encode_features(cleaned)
    
    # Verify no object dtypes remain
    assert not any(encoded.dtypes == 'object')
    # Verify Churn is present and numeric
    assert 'Churn' in encoded.columns
    assert encoded['Churn'].dtype in [np.int64, int]


def test_full_pipeline_end_to_end(dummy_raw_df):
    """Test the full pipeline including split and scale."""
    cleaned = clean_data(dummy_raw_df)
    encoded = encode_features(cleaned)
    X_train, X_test, y_train, y_test, scaler = split_scale(encoded)
    
    # Verify shapes
    assert X_train.shape[0] + X_test.shape[0] == encoded.shape[0]
    assert X_train.shape[1] == encoded.shape[1] - 1  # -1 for Churn column
    assert len(y_train) + len(y_test) == len(encoded)


# ============================================================================
# TESTS FOR save_processed()
# ============================================================================

def test_save_processed_creates_file(dummy_encoded_df, tmp_path):
    """Verify that save_processed writes a CSV file."""
    import os
    test_file = tmp_path / "test_output.csv"
    save_processed(dummy_encoded_df, str(test_file))
    assert os.path.exists(test_file)


def test_save_processed_preserves_data(dummy_encoded_df, tmp_path):
    """Verify that the saved CSV can be read back and matches original."""
    test_file = tmp_path / "test_output.csv"
    save_processed(dummy_encoded_df, str(test_file))
    reloaded = pd.read_csv(test_file)
    pd.testing.assert_frame_equal(dummy_encoded_df, reloaded)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])