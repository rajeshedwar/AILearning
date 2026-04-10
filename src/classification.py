"""Classification module for AI Learning."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler


class ClassificationModel:
    """A classification model using Random Forest with training, evaluation, and visualization."""

    def __init__(self, n_estimators=100, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state
        )
        self.scaler = StandardScaler()
        self.is_trained = False
        self.classes_ = None

    def train(self, X, y, test_size=0.2, random_state=42):
        """Train the classification model.

        Args:
            X: Feature matrix (array-like of shape (n_samples, n_features)).
            y: Target labels (array-like of shape (n_samples,)).
            test_size: Proportion of dataset for test split.
            random_state: Random seed for reproducibility.

        Returns:
            dict: Training and test metrics including accuracy and classification report.
        """
        X = np.array(X)
        y = np.array(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        self.classes_ = self.model.classes_

        train_pred = self.model.predict(X_train_scaled)
        test_pred = self.model.predict(X_test_scaled)

        return {
            "train_accuracy": accuracy_score(y_train, train_pred),
            "test_accuracy": accuracy_score(y_test, test_pred),
            "classification_report": classification_report(y_test, test_pred),
            "confusion_matrix": confusion_matrix(y_test, test_pred),
        }

    def predict(self, X):
        """Predict class labels.

        Args:
            X: Feature matrix (array-like of shape (n_samples, n_features)).

        Returns:
            numpy.ndarray: Predicted class labels.

        Raises:
            RuntimeError: If the model has not been trained yet.
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before making predictions.")
        X_scaled = self.scaler.transform(np.array(X))
        return self.model.predict(X_scaled)

    def predict_proba(self, X):
        """Predict class probabilities.

        Args:
            X: Feature matrix (array-like of shape (n_samples, n_features)).

        Returns:
            numpy.ndarray: Predicted class probabilities of shape (n_samples, n_classes).

        Raises:
            RuntimeError: If the model has not been trained yet.
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before making predictions.")
        X_scaled = self.scaler.transform(np.array(X))
        return self.model.predict_proba(X_scaled)

    def feature_importance(self, feature_names=None):
        """Get feature importances from the trained model.

        Args:
            feature_names: Optional list of feature name strings.

        Returns:
            list: Sorted list of (feature_name, importance) tuples, descending.

        Raises:
            RuntimeError: If the model has not been trained yet.
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before getting feature importances.")
        importances = self.model.feature_importances_
        n_features = len(importances)
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]
        return sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)

    def plot_confusion_matrix(self, X, y, title="Confusion Matrix"):
        """Plot confusion matrix for the given data.

        Args:
            X: Feature matrix (array-like of shape (n_samples, n_features)).
            y: True labels (array-like of shape (n_samples,)).
            title: Plot title string.
        """
        predictions = self.predict(X)
        cm = confusion_matrix(y, predictions)
        plt.figure(figsize=(6, 5))
        plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        plt.title(title)
        plt.colorbar()
        classes = self.classes_ if self.classes_ is not None else np.unique(y)
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png")
        plt.close()
        print("Plot saved to confusion_matrix.png")
