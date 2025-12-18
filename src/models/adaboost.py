"""AdaBoost classifier implementation."""

import numpy as np
from sklearn.ensemble import AdaBoostClassifier as SKLearnAdaBoost


class AdaBoostClassifier:
    """
    AdaBoost (Adaptive Boosting) classifier wrapper.
    
    Mathematical Foundation:
    AdaBoost is an ensemble method that combines multiple weak learners 
    (typically decision stumps) into a strong classifier.
    
    Algorithm:
    1. Initialize weights: w_i = 1/N for all samples
    2. For each weak learner t:
       a. Train weak learner on weighted data
       b. Calculate error: ε_t = Σ w_i * I(y_i ≠ h_t(x_i))
       c. Calculate learner weight: α_t = log((1-ε_t)/ε_t)
       d. Update sample weights: w_i *= exp(α_t * I(y_i ≠ h_t(x_i)))
       e. Normalize weights
    3. Final prediction: H(x) = sign(Σ α_t * h_t(x))
    
    The algorithm focuses on samples that are hard to classify by 
    increasing their weights in subsequent iterations.
    
    Advantages:
    - Often achieves high accuracy
    - Less prone to overfitting than single decision trees
    - Automatically performs feature selection
    - No hyperparameter tuning required (though learning rate helps)
    
    Disadvantages:
    - Sensitive to noisy data and outliers
    - Can be slow to train with many estimators
    - May overfit if weak learners are too complex
    """
    
    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 1.0,
        random_state: int = 42
    ):
        """
        Initialize AdaBoost classifier.
        
        Args:
            n_estimators: Number of weak learners
            learning_rate: Weight applied to each classifier
            random_state: Random seed for reproducibility
        """
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        
        self.model = SKLearnAdaBoost(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=random_state
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'AdaBoostClassifier':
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
    
    def set_params(self, **params) -> 'AdaBoostClassifier':
        """Set model parameters."""
        self.model.set_params(**params)
        return self
