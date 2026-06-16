"""
Training script for the SVM stroke analysis model.

Usage:
    python train.py --data <path_to_csv> [--output <model_output_path>]
"""

import argparse
import os

from preprocessing import preprocess, load_data
from model import build_model, train, evaluate, save_model


def main():
    parser = argparse.ArgumentParser(description="Train SVM model for stroke analysis")
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to the stroke dataset CSV file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="svm_stroke_model.pkl",
        help="Path to save the trained model (default: svm_stroke_model.pkl)",
    )
    parser.add_argument("--kernel", type=str, default="rbf", help="SVM kernel type")
    parser.add_argument("--C", type=float, default=1.0, help="Regularization parameter")
    parser.add_argument("--gamma", type=str, default="scale", help="Kernel coefficient")
    args = parser.parse_args()

    print(f"Loading data from: {args.data}")
    df = load_data(args.data)

    print("Preprocessing data...")
    X_train, X_test, y_train, y_test, scaler = preprocess(df)

    print(f"Building SVM model (kernel={args.kernel}, C={args.C}, gamma={args.gamma})...")
    model = build_model(kernel=args.kernel, C=args.C, gamma=args.gamma)

    print("Training model...")
    model = train(model, X_train, y_train)

    print("Evaluating model...")
    metrics = evaluate(model, X_test, y_test)

    print(f"\nAccuracy : {metrics['accuracy']:.4f}")
    if "roc_auc" in metrics:
        print(f"ROC-AUC  : {metrics['roc_auc']:.4f}")
    print("\nClassification Report:")
    print(metrics["classification_report"])
    print("Confusion Matrix:")
    print(metrics["confusion_matrix"])

    print(f"\nSaving model to: {args.output}")
    save_model(model, args.output)

    scaler_path = args.output.replace(".pkl", "_scaler.pkl")
    save_model(scaler, scaler_path)
    print(f"Scaler saved to: {scaler_path}")
    print("Done.")


if __name__ == "__main__":
    main()
