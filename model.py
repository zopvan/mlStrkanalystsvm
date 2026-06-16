"""
SVM model module for stroke analysis.
"""

import joblib
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


def build_model(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=42):
    """Build and return an SVM classifier."""
    model = SVC(
        kernel=kernel,
        C=C,
        gamma=gamma,
        probability=probability,
        random_state=random_state,
    )
    return model


def train(model, X_train, y_train):
    """Train the SVM model."""
    model.fit(X_train, y_train)
    return model


def evaluate(model, X_test, y_test):
    """Evaluate the model and return a metrics dictionary."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }

    if y_prob is not None:
        metrics["roc_auc"] = roc_auc_score(y_test, y_prob)

    return metrics


def save_model(model, filepath):
    """Save the trained model to disk."""
    joblib.dump(model, filepath)


def load_model(filepath):
    """Load a trained model from disk."""
    return joblib.load(filepath)
