# AILearning

A Python-based AI/Machine Learning learning module featuring practical implementations of core ML algorithms from scratch and using scikit-learn.

## Modules

### Linear Regression (`src/linear_regression.py`)
Train and evaluate a linear regression model with feature scaling. Includes methods for training, prediction, and plotting actual vs. predicted values.

### Classification (`src/classification.py`)
Random Forest classifier with training, accuracy evaluation, feature importance ranking, and confusion matrix visualization.

### Neural Network (`src/neural_network.py`)
A feedforward neural network built from scratch using NumPy. Demonstrates forward propagation, backpropagation, and gradient descent — the foundations of deep learning.

## Getting Started

### Prerequisites

- Python 3.9+

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run examples

```bash
python examples/example_usage.py
```

### Run tests

```bash
python -m pytest tests/ -v
```

## Project Structure

```
AILearning/
├── src/
│   ├── __init__.py
│   ├── linear_regression.py   # Linear regression with scikit-learn
│   ├── classification.py      # Random Forest classification
│   └── neural_network.py      # Neural network from scratch (NumPy)
├── examples/
│   └── example_usage.py       # End-to-end usage examples
├── tests/
│   └── test_ai_learning.py    # Unit tests
└── requirements.txt
```

## Example Output

```
Example 1: Linear Regression
Train R²:  0.5279   Test R²:  0.4526

Example 2: Classification (Random Forest)
Train Accuracy: 1.0000   Test Accuracy: 0.9000

Example 3: Neural Network from Scratch
Train Accuracy: 0.8950   Test Accuracy: 0.9000
```
