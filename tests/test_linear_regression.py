import numpy as np
from ml_from_scratch.models.linear_regression import LinearRegression

def test_linear_regression_basic():
    X = np.array([[1], [2], [3], [4]])
    y = np.array([2, 4, 6, 8])
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    assert np.allclose(y_pred, y, atol=1e-1), f"Prediction {y_pred} not close to {y}"