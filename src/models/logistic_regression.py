"""Logistic Regression classifier implementation."""

import numpy as np
from sklearn.linear_model import LogisticRegression as SKLearnLogisticRegression


class LogisticRegressionClassifier:
    """
    Logistic Regression classifier wrapper.
    
    Mathematical Foundation:
    Logistic Regression models the probability of binary classification using 
    the sigmoid (logistic) function:
    
    P(y=1|x) = 1 / (1 + e^(-z))
    where z = w^T x + b
    
    The model learns weights w and bias b by maximizing the log-likelihood:
    L(w, b) = Σ [y_i * log(p_i) + (1-y_i) * log(1-p_i)]
    
    Optimization typically uses gradient descent or L-BFGS.
    
    Advantages:
    - Fast training and prediction
    - Interpretable coefficients
    - Probabilistic outputs
    - Works well with high-dimensional sparse data (like TF-IDF)
    
    Disadvantages:
    - Assumes linear decision boundary
    - May underfit complex patterns
    """
    
    def __init__(
        self,
        max_iter: int = 1000,
        random_state: int = 42,
        n_jobs: int = -1
    ):
        """
        Initialize Logistic Regression classifier.
        
        Args:
            max_iter: Maximum number of iterations
            random_state: Random seed for reproducibility
            n_jobs: Number of CPU cores to use (-1 for all)
        """
        self.max_iter = max_iter
        self.random_state = random_state
        self.n_jobs = n_jobs
        
        self.model = SKLearnLogisticRegression(
            max_iter=max_iter,
            random_state=random_state,
            n_jobs=n_jobs
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegressionClassifier':
        """
        Train the classifier.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels (n_samples,)
            
        Returns:
            self
        """
        self.model.fit(X, y)
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            Predicted labels (n_samples,)
        """
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            Class probabilities (n_samples, n_classes)
        """
        return self.model.predict_proba(X)
    
    def get_params(self, deep: bool = True) -> dict:
        """Get model parameters."""
        return self.model.get_params(deep=deep)
    
    def set_params(self, **params) -> 'LogisticRegressionClassifier':
        """Set model parameters."""
        self.model.set_params(**params)
        return self
