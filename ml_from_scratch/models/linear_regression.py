import numpy as np
from ..core.base import BaseModel
from ..core.exceptions import NotFittedError

class LinearRegression(BaseModel):
    def __init__(self, lr: float = 0.01, n_iter: int = 1000):
        super().__init__()
        self.lr = lr
        self.n_iter = n_iter
        self.theta = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        X_bias = np.c_[np.ones(X.shape[0]), X]
        n_features = X_bias.shape[1]

        self.theta = np.zeros(n_features)

        for _ in range(self.n_iter):
            gradient = -2 / len(y) *  X_bias.T.dot(y - X_bias.dot(self.theta))
            self.theta -= self.lr * gradient

        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise NotFittedError("Model must be fitted before predicting")
        X_bias = np.c_[np.ones(X.shape[0]), X]
        return X_bias.dot(self.theta)