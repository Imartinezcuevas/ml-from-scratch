from abc import ABC, abstractmethod
import numpy as np
from .exceptions import NotFittedError

class BaseModel(ABC):
    """Abstract base class for ML models."""

    def __init__(self):
        self.is_fitted = False

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train the model on data X and labels y"""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels for input X"""
        pass

    def score(self, X: np.ndarray, y: np.ndarray, metric=None) -> np.ndarray:
        """Evaluate model predictions against y.
            Uses custom metric if provided, else defaults:
            - Accuracy for binary classification
            - RMSE for regression
        """
        if not self.is_fitted:
            raise NotFittedError("Model must be fitted before scoring.")
    
        y_pred = self.predict(X)

        if metric is not None:
            return metric(y, y_pred)
        
        #Default metrics
        if set(np.unique(y)).issubset({0, 1}):
            return np.mean(y == y_pred)
        else:
            return np.sqrt(np.mean((y - y_pred) ** 2))