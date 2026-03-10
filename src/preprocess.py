"""Preprocessing utilities for telco churn dataset.

This module provides reusable functions for loading, cleaning, encoding,
scaling, and splitting the customer data.  It mirrors the steps performed
in the EDA notebook but packages them so they can be imported by training
and serving scripts.  A simple command-line entrypoint allows regenerating
processed CSVs and scaler artifacts.
"""

from __future__ import annotations

import os
from typing import Tuple

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_raw(path: str) -> pd.DataFrame:
    """Read the raw CSV file from *path* and return a DataFrame.

    Parameters
    ----------
    path : str
        Full path to the raw CSV.  Example: ``data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv``

    Returns
    -------
    pd.DataFrame
        Unmodified DataFrame as read from disk.
    """
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Perform basic cleaning operations on the dataframe.

    * Convert ``TotalCharges`` to numeric and fill NaNs with 0
    * Drop ``customerID`` column
    * Standardize text values such as "No internet service" → "No"
    * Replace "No phone service" in ``MultipleLines``

    The input dataframe is **not** modified in place; a copy is returned.
    """
    data = df.copy()

    # TotalCharges conversion
    data['TotalCharges'] = pd.to_numeric(data['TotalCharges'], errors='coerce')
    data['TotalCharges'] = data['TotalCharges'].fillna(0)

    # drop identifier
    if 'customerID' in data.columns:
        data = data.drop('customerID', axis=1)

    # standardize service categories
    service_cols = [
        'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    for col in service_cols:
        if col in data.columns:
            data[col] = data[col].replace('No internet service', 'No')

    # phone service special case
    if 'MultipleLines' in data.columns:
        data['MultipleLines'] = data['MultipleLines'].replace('No phone service', 'No')

    return data


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical columns according to the notebook's logic.

    This function expects the dataframe to be cleaned by :func:`clean_data`.
    After mapping it returns a completely numeric dataset ready for modeling.
    """
    data = df.copy()

    # map target
    data['Churn'] = data['Churn'].map({'No': 0, 'Yes': 1})

    # binary columns
    binary_cols = [
        'Partner','Dependents','PhoneService','MultipleLines',
        'OnlineSecurity','OnlineBackup','DeviceProtection',
        'TechSupport','StreamingTV','StreamingMovies','PaperlessBilling'
    ]
    for col in binary_cols:
        if col in data.columns:
            data[col] = data[col].map({'Yes': 1, 'No': 0})

    # gender label map
    if 'gender' in data.columns:
        data['gender'] = data['gender'].map({'Male': 1, 'Female': 0})

    # ordinal contract
    if 'Contract' in data.columns:
        mapping = {'Month-to-month': 1, 'One year': 2, 'Two year': 3}
        data['Contract'] = data['Contract'].map(mapping)

    # one-hot encoding for InternetService and PaymentMethod
    one_hot_cols = []
    for col in ['InternetService', 'PaymentMethod']:
        if col in data.columns:
            one_hot_cols.append(col)
    if one_hot_cols:
        data = pd.get_dummies(data, columns=one_hot_cols, drop_first=True)

    # clean column names
    data.columns = data.columns.str.replace(' ', '_').str.replace('(', '').str.replace(')', '')

    # convert bool dummies to int
    bool_cols = data.select_dtypes(include='bool').columns
    for col in bool_cols:
        data[col] = data[col].astype(int)

    return data


def split_scale(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler]:
    """Split the data into train/test sets and scale numeric features.

    Parameters
    ----------
    df : pd.DataFrame
        Fully encoded dataframe containing the target column ``Churn``.
    test_size : float, optional
        Fraction of data to reserve for testing.
    random_state : int, optional
        Seed for reproducibility.

    Returns
    -------
    X_train, X_test, y_train, y_test, scaler
    """
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y)

    numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train[numeric_cols])
    X_test_scaled = scaler.transform(X_test[numeric_cols])

    X_train_scaled = pd.DataFrame(X_train_scaled, columns=numeric_cols, index=X_train.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=numeric_cols, index=X_test.index)

    non_numeric = [c for c in X.columns if c not in numeric_cols]
    X_train_final = pd.concat([X_train_scaled, X_train[non_numeric]], axis=1)
    X_test_final = pd.concat([X_test_scaled, X_test[non_numeric]], axis=1)

    return X_train_final, X_test_final, y_train, y_test, scaler


def save_processed(df: pd.DataFrame, path: str) -> None:
    """Write the dataframe to *path* as CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":
    # run the full pipeline, mimicking the notebook
    raw = load_raw(r"data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    clean = clean_data(raw)
    encoded = encode_features(clean)

    save_processed(encoded, r"data/processed/telco_churn_clean.csv")

    X_train, X_test, y_train, y_test, scaler = split_scale(encoded)
    
    # Save X and y separately for training scripts
    save_processed(X_train, r"data/processed/X_train_scaled.csv")
    save_processed(X_test, r"data/processed/X_test_scaled.csv")
    save_processed(y_train.to_frame(), r"data/processed/y_train.csv")
    save_processed(y_test.to_frame(), r"data/processed/y_test.csv")
    
    # Also save with Churn column included (for backward compatibility)
    X_train['Churn'] = y_train.values
    X_test['Churn'] = y_test.values
    save_processed(X_train, r"data/processed/X_train_scaled_with_churn.csv")
    save_processed(X_test, r"data/processed/X_test_scaled_with_churn.csv")

    os.makedirs('artifacts', exist_ok=True)
    joblib.dump(scaler, 'artifacts/scaler.pkl')
    print("Pipeline complete!")
    print("✓ data/processed/X_train_scaled.csv")
    print("✓ data/processed/X_test_scaled.csv")
    print("✓ data/processed/y_train.csv")
    print("✓ data/processed/y_test.csv")
    print("✓ data/processed/telco_churn_clean.csv")
    print("✓ artifacts/scaler.pkl")
