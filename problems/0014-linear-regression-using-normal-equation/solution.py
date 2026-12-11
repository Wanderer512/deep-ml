import numpy as np

def linear_regression_normal_equation(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    # Solves (XᵀX) θ = Xᵀy, which gives θ = (XᵀX)⁻¹ Xᵀy
    theta = np.linalg.solve(X.T @ X, X.T @ y)
    return theta