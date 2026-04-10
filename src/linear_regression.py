"""Linear Regression module for AI Learning."""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler


class LinearRegressionModel:
    """A linear regression model with training, evaluation, and visualization."""

    def __init__(self):
        self.model = LinearRegression()
        self.scaler = StandardScaler()
        self.is_trained = False

    def train(self, X, y, test_size=0.2, random_state=42):
        """Train the linear regression model.

        Args:
            X: Feature matrix (array-like of shape (n_samples, n_features)).
            y: Target values (array-like of shape (n_samples,)).
            test_size: Proportion of dataset for test split.
            random_state: Random seed for reproducibility.

        Returns:
            dict: Training and test metrics.
        """
        X = np.array(X)
        y = np.array(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True

        train_pred = self.model.predict(X_train_scaled)
        test_pred = self.model.predict(X_test_scaled)

        return {
            "train_mse": mean_squared_error(y_train, train_pred),
            "test_mse": mean_squared_error(y_test, test_pred),
            "train_r2": r2_score(y_train, train_pred),
            "test_r2": r2_score(y_test, test_pred),
        }

    def predict(self, X):
        """Make predictions using the trained model.

        Args:
            X: Feature matrix (array-like of shape (n_samples, n_features)).

        Returns:
            numpy.ndarray: Predicted values.

        Raises:
            RuntimeError: If the model has not been trained yet.
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before making predictions.")
        X_scaled = self.scaler.transform(np.array(X))
        return self.model.predict(X_scaled)

    def plot(self, X, y, title="Linear Regression"):
        """Plot actual vs predicted values.

        Args:
            X: Feature matrix (array-like of shape (n_samples, n_features)).
            y: Target values (array-like of shape (n_samples,)).
            title: Plot title string.
        """
        predictions = self.predict(X)
        plt.figure(figsize=(8, 5))
        plt.scatter(y, predictions, alpha=0.6, edgecolors="k")
        min_val = min(y.min(), predictions.min())
        max_val = max(y.max(), predictions.max())
        plt.plot([min_val, max_val], [min_val, max_val], "r--", label="Perfect fit")
        plt.xlabel("Actual Values")
        plt.ylabel("Predicted Values")
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig("linear_regression_plot.png")
        plt.close()
        print("Plot saved to linear_regression_plot.png")
