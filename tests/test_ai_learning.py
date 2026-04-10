"""Tests for the AI Learning modules."""

import sys
import os
import pytest
import numpy as np
from sklearn.datasets import load_iris, load_diabetes, make_moons

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import LinearRegressionModel, ClassificationModel, NeuralNetwork


class TestLinearRegressionModel:
    def setup_method(self):
        data = load_diabetes()
        self.X, self.y = data.data, data.target

    def test_train_returns_metrics(self):
        model = LinearRegressionModel()
        metrics = model.train(self.X, self.y)
        assert "train_r2" in metrics
        assert "test_r2" in metrics
        assert "train_mse" in metrics
        assert "test_mse" in metrics

    def test_train_r2_positive(self):
        model = LinearRegressionModel()
        metrics = model.train(self.X, self.y)
        assert metrics["test_r2"] > 0

    def test_predict_before_train_raises(self):
        model = LinearRegressionModel()
        with pytest.raises(RuntimeError):
            model.predict(self.X[:5])

    def test_predict_shape(self):
        model = LinearRegressionModel()
        model.train(self.X, self.y)
        preds = model.predict(self.X[:10])
        assert preds.shape == (10,)

    def test_is_trained_flag(self):
        model = LinearRegressionModel()
        assert not model.is_trained
        model.train(self.X, self.y)
        assert model.is_trained


class TestClassificationModel:
    def setup_method(self):
        data = load_iris()
        self.X, self.y = data.data, data.target
        self.feature_names = list(data.feature_names)

    def test_train_returns_metrics(self):
        model = ClassificationModel()
        metrics = model.train(self.X, self.y)
        assert "train_accuracy" in metrics
        assert "test_accuracy" in metrics
        assert "classification_report" in metrics
        assert "confusion_matrix" in metrics

    def test_accuracy_reasonable(self):
        model = ClassificationModel()
        metrics = model.train(self.X, self.y)
        assert metrics["test_accuracy"] > 0.8

    def test_predict_before_train_raises(self):
        model = ClassificationModel()
        with pytest.raises(RuntimeError):
            model.predict(self.X[:5])

    def test_predict_proba_before_train_raises(self):
        model = ClassificationModel()
        with pytest.raises(RuntimeError):
            model.predict_proba(self.X[:5])

    def test_feature_importance_before_train_raises(self):
        model = ClassificationModel()
        with pytest.raises(RuntimeError):
            model.feature_importance()

    def test_predict_shape(self):
        model = ClassificationModel()
        model.train(self.X, self.y)
        preds = model.predict(self.X[:10])
        assert preds.shape == (10,)

    def test_predict_proba_shape(self):
        model = ClassificationModel()
        model.train(self.X, self.y)
        proba = model.predict_proba(self.X[:10])
        assert proba.shape == (10, 3)

    def test_feature_importance_sorted(self):
        model = ClassificationModel()
        model.train(self.X, self.y)
        importances = model.feature_importance(feature_names=self.feature_names)
        assert len(importances) == 4
        values = [imp for _, imp in importances]
        assert values == sorted(values, reverse=True)


class TestNeuralNetwork:
    def setup_method(self):
        X, y = make_moons(n_samples=200, noise=0.2, random_state=42)
        mean, std = X.mean(axis=0), X.std(axis=0)
        self.X = (X - mean) / std
        self.y = y

    def test_train_returns_loss_history(self):
        nn = NeuralNetwork([2, 8, 1], learning_rate=0.05)
        history = nn.train(self.X, self.y, epochs=50, verbose=False)
        assert len(history) == 50

    def test_loss_decreases(self):
        nn = NeuralNetwork([2, 8, 1], learning_rate=0.05)
        history = nn.train(self.X, self.y, epochs=200, verbose=False)
        assert history[-1] < history[0]

    def test_predict_binary(self):
        nn = NeuralNetwork([2, 8, 1], learning_rate=0.05)
        nn.train(self.X, self.y, epochs=200, verbose=False)
        preds = nn.predict(self.X)
        assert set(preds).issubset({0, 1})
        assert preds.shape == (len(self.X),)

    def test_predict_proba_range(self):
        nn = NeuralNetwork([2, 8, 1], learning_rate=0.05)
        nn.train(self.X, self.y, epochs=100, verbose=False)
        proba = nn.predict_proba(self.X)
        assert np.all(proba >= 0) and np.all(proba <= 1)

    def test_accuracy_reasonable(self):
        nn = NeuralNetwork([2, 16, 8, 1], learning_rate=0.05)
        nn.train(self.X, self.y, epochs=500, verbose=False)
        preds = nn.predict(self.X)
        acc = np.mean(preds == self.y)
        assert acc > 0.8

    def test_weight_initialization(self):
        nn = NeuralNetwork([2, 4, 1])
        assert nn.weights[0].shape == (2, 4)
        assert nn.weights[1].shape == (4, 1)
        assert nn.biases[0].shape == (1, 4)
        assert nn.biases[1].shape == (1, 1)
