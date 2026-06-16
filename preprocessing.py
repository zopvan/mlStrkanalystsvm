"""
Preprocessing module for stroke analysis dataset.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer


def load_data(filepath):
    """Load dataset from a CSV file."""
    df = pd.read_csv(filepath)
    return df


def encode_categorical(df, columns):
    """Encode categorical columns using LabelEncoder (one encoder per column)."""
    df = df.copy()
    for col in columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
    return df


def impute_missing(df, strategy="mean"):
    """Impute missing values in numeric columns."""
    imputer = SimpleImputer(strategy=strategy)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df = df.copy()
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    return df


def preprocess(df, target_col="stroke", test_size=0.2, random_state=42):
    """
    Full preprocessing pipeline:
    - Encode categoricals
    - Impute missing values
    - Scale features
    - Split into train/test sets
    """
    categorical_cols = [
        col for col in df.select_dtypes(include=["object"]).columns if col != target_col
    ]
    df = encode_categorical(df, categorical_cols)
    df = impute_missing(df)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
