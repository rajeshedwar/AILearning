"""Simple neural network implementation for AI Learning."""

import numpy as np


class NeuralNetwork:
    """A simple feedforward neural network implemented from scratch using NumPy.

    This implementation demonstrates the core concepts of neural networks:
    forward propagation, backpropagation, and gradient descent.
    """

    def __init__(self, layer_sizes, learning_rate=0.01, random_state=42):
        """Initialize the neural network.

        Args:
            layer_sizes: List of ints specifying the number of neurons in each layer,
                         e.g. [input_size, hidden_size, output_size].
            learning_rate: Step size for gradient descent weight updates.
            random_state: Random seed for reproducibility.
        """
        np.random.seed(random_state)
        self.layer_sizes = layer_sizes
        self.learning_rate = learning_rate
        self.weights = []
        self.biases = []
        self.loss_history = []

        for i in range(len(layer_sizes) - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(
                2.0 / layer_sizes[i]
            )
            b = np.zeros((1, layer_sizes[i + 1]))
            self.weights.append(w)
            self.biases.append(b)

    @staticmethod
    def _relu(z):
        return np.maximum(0, z)

    @staticmethod
    def _relu_derivative(z):
        return (z > 0).astype(float)

    @staticmethod
    def _sigmoid(z):
        z_clipped = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    @staticmethod
    def _sigmoid_derivative(a):
        return a * (1.0 - a)

    def _forward(self, X):
        """Perform forward propagation.

        Args:
            X: Input data of shape (n_samples, input_size).

        Returns:
            tuple: (activations, pre_activations) where activations is a list of
                   activation arrays per layer and pre_activations is a list of
                   pre-activation (z) arrays per layer.
        """
        activations = [X]
        pre_activations = []

        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = activations[-1] @ w + b
            pre_activations.append(z)
            if i < len(self.weights) - 1:
                a = self._relu(z)
            else:
                a = self._sigmoid(z)
            activations.append(a)

        return activations, pre_activations

    def _backward(self, activations, pre_activations, y):
        """Perform backpropagation.

        Args:
            activations: List of activation arrays from forward pass.
            pre_activations: List of pre-activation arrays from forward pass.
            y: True labels of shape (n_samples, output_size).

        Returns:
            tuple: (weight_gradients, bias_gradients) lists of gradient arrays.
        """
        n = y.shape[0]
        weight_grads = [None] * len(self.weights)
        bias_grads = [None] * len(self.biases)

        delta = activations[-1] - y

        for i in reversed(range(len(self.weights))):
            weight_grads[i] = activations[i].T @ delta / n
            bias_grads[i] = np.sum(delta, axis=0, keepdims=True) / n
            if i > 0:
                delta = delta @ self.weights[i].T * self._relu_derivative(
                    pre_activations[i - 1]
                )

        return weight_grads, bias_grads

    def train(self, X, y, epochs=1000, verbose=True):
        """Train the neural network.

        Args:
            X: Input data of shape (n_samples, input_size).
            y: Target labels of shape (n_samples, output_size).
            epochs: Number of training iterations over the full dataset.
            verbose: If True, print loss every 100 epochs.

        Returns:
            list: Loss values recorded after each epoch.
        """
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)

        self.loss_history = []

        for epoch in range(epochs):
            activations, pre_activations = self._forward(X)
            output = activations[-1]

            eps = 1e-15
            output_clipped = np.clip(output, eps, 1 - eps)
            loss = -np.mean(y * np.log(output_clipped) + (1 - y) * np.log(1 - output_clipped))
            self.loss_history.append(loss)

            weight_grads, bias_grads = self._backward(activations, pre_activations, y)

            for i in range(len(self.weights)):
                self.weights[i] -= self.learning_rate * weight_grads[i]
                self.biases[i] -= self.learning_rate * bias_grads[i]

            if verbose and (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - Loss: {loss:.4f}")

        return self.loss_history

    def predict(self, X):
        """Predict binary class labels.

        Args:
            X: Input data of shape (n_samples, input_size).

        Returns:
            numpy.ndarray: Predicted class labels (0 or 1) of shape (n_samples,).
        """
        X = np.array(X, dtype=float)
        activations, _ = self._forward(X)
        return (activations[-1] >= 0.5).astype(int).flatten()

    def predict_proba(self, X):
        """Predict output probabilities.

        Args:
            X: Input data of shape (n_samples, input_size).

        Returns:
            numpy.ndarray: Predicted probabilities of shape (n_samples, output_size).
        """
        X = np.array(X, dtype=float)
        activations, _ = self._forward(X)
        return activations[-1]

    def plot_loss(self):
        """Plot the training loss curve."""
        import matplotlib.pyplot as plt

        plt.figure(figsize=(8, 4))
        plt.plot(self.loss_history)
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Neural Network Training Loss")
        plt.tight_layout()
        plt.savefig("neural_network_loss.png")
        plt.close()
        print("Plot saved to neural_network_loss.png")
