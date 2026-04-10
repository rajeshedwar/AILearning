"""Example usage of the AI Learning modules."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sklearn.datasets import load_iris, load_diabetes, make_moons

from src import LinearRegressionModel, ClassificationModel, NeuralNetwork


def example_linear_regression():
    print("=" * 50)
    print("Example 1: Linear Regression")
    print("=" * 50)

    data = load_diabetes()
    X, y = data.data, data.target

    model = LinearRegressionModel()
    metrics = model.train(X, y)

    print(f"Train R²:  {metrics['train_r2']:.4f}")
    print(f"Test  R²:  {metrics['test_r2']:.4f}")
    print(f"Train MSE: {metrics['train_mse']:.2f}")
    print(f"Test  MSE: {metrics['test_mse']:.2f}")
    print()


def example_classification():
    print("=" * 50)
    print("Example 2: Classification (Random Forest)")
    print("=" * 50)

    data = load_iris()
    X, y = data.data, data.target

    model = ClassificationModel(n_estimators=100)
    metrics = model.train(X, y)

    print(f"Train Accuracy: {metrics['train_accuracy']:.4f}")
    print(f"Test  Accuracy: {metrics['test_accuracy']:.4f}")
    print("\nClassification Report:")
    print(metrics["classification_report"])

    importances = model.feature_importance(feature_names=list(data.feature_names))
    print("Feature Importances:")
    for name, imp in importances:
        print(f"  {name}: {imp:.4f}")
    print()


def example_neural_network():
    print("=" * 50)
    print("Example 3: Neural Network from Scratch")
    print("=" * 50)

    X, y = make_moons(n_samples=500, noise=0.2, random_state=42)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std

    nn = NeuralNetwork(layer_sizes=[2, 16, 8, 1], learning_rate=0.05)
    nn.train(X_train_norm, y_train, epochs=500, verbose=False)

    train_preds = nn.predict(X_train_norm)
    test_preds = nn.predict(X_test_norm)
    train_acc = np.mean(train_preds == y_train)
    test_acc = np.mean(test_preds == y_test)

    print(f"Train Accuracy: {train_acc:.4f}")
    print(f"Test  Accuracy: {test_acc:.4f}")
    print(f"Final Loss:     {nn.loss_history[-1]:.4f}")
    print()


if __name__ == "__main__":
    example_linear_regression()
    example_classification()
    example_neural_network()
    print("All examples completed successfully!")
