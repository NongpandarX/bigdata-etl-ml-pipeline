"""From-Scratch Numerical Methods & Machine Learning Models (Linear, Logistic, K-Means)."""

from __future__ import annotations

import math
import random


def standardize(X: list[list[float]]) -> tuple[list[list[float]], list[float], list[float]]:
    """Z-score standardization per feature column."""
    n = len(X)
    d = len(X[0])
    means = [sum(row[j] for row in X) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in X) / n
        stds.append(math.sqrt(var) or 1.0)
    scaled = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X]
    return scaled, means, stds


class LinearRegressionGD:
    """Batch Gradient Descent Linear Regression."""

    def __init__(self, lr: float = 0.05, epochs: int = 400):
        self.lr = lr
        self.epochs = epochs
        self.weights: list[float] = []
        self.bias: float = 0.0

    def fit(self, X: list[list[float]], y: list[float]) -> "LinearRegressionGD":
        n, d = len(X), len(X[0])
        self.weights = [0.0] * d
        self.bias = 0.0
        for _ in range(self.epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            for xi, yi in zip(X, y):
                pred = self.predict_one(xi)
                err = pred - yi
                for j in range(d):
                    grad_w[j] += err * xi[j]
                grad_b += err
            for j in range(d):
                self.weights[j] -= (self.lr * 2.0 / n) * grad_w[j]
            self.bias -= (self.lr * 2.0 / n) * grad_b
        return self

    def predict_one(self, x: list[float]) -> float:
        return sum(w * xj for w, xj in zip(self.weights, x)) + self.bias

    def evaluate(self, X: list[list[float]], y: list[float]) -> dict:
        preds = [self.predict_one(xi) for xi in X]
        mse = sum((p - yi) ** 2 for p, yi in zip(preds, y)) / len(y)
        mean_y = sum(y) / len(y)
        ss_tot = sum((yi - mean_y) ** 2 for yi in y) or 1.0
        ss_res = sum((p - yi) ** 2 for p, yi in zip(preds, y))
        return {"rmse": round(math.sqrt(mse), 2), "r2": round(1.0 - ss_res / ss_tot, 4)}


class LogisticRegressionGD:
    """Binary Logistic Regression trained with Gradient Descent on Binary Cross-Entropy."""

    def __init__(self, lr: float = 0.1, epochs: int = 500):
        self.lr = lr
        self.epochs = epochs
        self.weights: list[float] = []
        self.bias: float = 0.0

    @staticmethod
    def _sigmoid(z: float) -> float:
        z = max(-500.0, min(500.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def fit(self, X: list[list[float]], y: list[int]) -> "LogisticRegressionGD":
        n, d = len(X), len(X[0])
        self.weights = [0.0] * d
        self.bias = 0.0
        for _ in range(self.epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            for xi, yi in zip(X, y):
                p = self.predict_proba(xi)
                err = p - yi
                for j in range(d):
                    grad_w[j] += err * xi[j]
                grad_b += err
            for j in range(d):
                self.weights[j] -= (self.lr / n) * grad_w[j]
            self.bias -= (self.lr / n) * grad_b
        return self

    def predict_proba(self, x: list[float]) -> float:
        return self._sigmoid(sum(w * xj for w, xj in zip(self.weights, x)) + self.bias)

    def predict(self, x: list[float], threshold: float = 0.5) -> int:
        return 1 if self.predict_proba(x) >= threshold else 0

    def evaluate(self, X: list[list[float]], y: list[int]) -> dict:
        tp = fp = tn = fn = 0
        for xi, yi in zip(X, y):
            pred = self.predict(xi)
            if pred == 1 and yi == 1:
                tp += 1
            elif pred == 1 and yi == 0:
                fp += 1
            elif pred == 0 and yi == 0:
                tn += 1
            else:
                fn += 1
        total = tp + fp + tn + fn
        accuracy = (tp + tn) / total if total else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return {
            "accuracy": round(accuracy, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }


def kmeans_cluster(X: list[list[float]], k: int = 3, max_iter: int = 50, seed: int = 42) -> tuple[list[int], list[list[float]]]:
    """Unsupervised K-Means clustering using Euclidean distance."""
    rng = random.Random(seed)
    centroids = [list(pt) for pt in rng.sample(X, min(k, len(X)))]
    assignments = [0] * len(X)

    for _ in range(max_iter):
        changed = False
        for i, pt in enumerate(X):
            best_c = min(
                range(len(centroids)),
                key=lambda c: sum((pt[j] - centroids[c][j]) ** 2 for j in range(len(pt))),
            )
            if assignments[i] != best_c:
                assignments[i] = best_c
                changed = True
        if not changed:
            break
        for c in range(len(centroids)):
            members = [X[i] for i, a in enumerate(assignments) if a == c]
            if members:
                centroids[c] = [sum(m[j] for m in members) / len(members) for j in range(len(X[0]))]
    return assignments, centroids
