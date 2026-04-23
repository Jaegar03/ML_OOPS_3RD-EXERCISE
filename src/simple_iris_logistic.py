"""
Simple Logistic Regression on Iris Dataset
This script trains a Logistic Regression model on the Iris dataset,
evaluates it, and saves the model and scaler artifacts.
"""

import os
import pickle
from datetime import datetime

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main():
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(
        multi_class='multinomial',
        solver='lbfgs',
        max_iter=200,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)

    print("Simple Iris Logistic Regression")
    print("=" * 36)
    print(f"Train samples: {X_train.shape[0]}")
    print(f"Test samples:  {X_test.shape[0]}")
    print(f"Accuracy:     {accuracy_score(y_test, y_pred):.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=iris.target_names))

    models_dir = os.path.join(os.path.dirname(__file__), '..', 'models')
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(models_dir, 'logistic_regression_simple.pkl')
    scaler_path = os.path.join(models_dir, 'scaler_simple.pkl')
    metadata_path = os.path.join(models_dir, 'metadata_simple.json')

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)

    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)

    metadata = {
        'created_at': datetime.now().isoformat(),
        'model_type': 'Logistic Regression',
        'dataset': 'Iris',
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'feature_names': iris.feature_names,
        'class_names': iris.target_names.tolist(),
    }

    with open(metadata_path, 'w') as f:
        import json
        json.dump(metadata, f, indent=4)

    print(f"Model saved: {model_path}")
    print(f"Scaler saved: {scaler_path}")
    print(f"Metadata saved: {metadata_path}")


if __name__ == '__main__':
    main()
