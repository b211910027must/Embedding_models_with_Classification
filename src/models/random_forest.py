"""Random Forest classifier implementation."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier as SKLearnRandomForest


class RandomForestClassifier:
    """
    Random Forest classifier wrapper.
    
    Mathematical Foundation:
    Random Forest is an ensemble learning method that constructs multiple 
    decision trees during training and outputs the mode of classes.
    
    Key Concepts:
    1. Bootstrap Aggregating (Bagging): Each tree is trained on a random 
       sample of the data with replacement
    2. Random Feature Selection: At each split, only a random subset of 
       features is considered
    3. Voting: Final prediction is the majority vote across all trees
    
    Decision Tree Split Criterion (Gini Impurity):
    Gini(node) = 1 - Σ p_i^2
    where p_i is the proportion of samples of class i at the node
    
    Information Gain at split:
    IG = Gini(parent) - Σ (N_child / N_parent) * Gini(child)
    
    Advantages:
    - High accuracy on many problems
    - Robust to overfitting (with enough trees)
    - Handles non-linear relationships well
    - Provides feature importance
    - Works well with high-dimensional data
    - Minimal hyperparameter tuning needed
    
    Disadvantages:
    - Can be slow to train with many trees/features
    - Larger model size (memory intensive)
    - Less interpretable than single decision tree
    - May overfit on noisy datasets
    """
    
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = None,
        random_state: int = 42,
        n_jobs: int = -1
    ):
        """
        Initialize Random Forest classifier.
        
        Args:
            n_estimators: Number of trees in the forest
            max_depth: Maximum depth of trees (None for unlimited)
            random_state: Random seed for reproducibility
            n_jobs: Number of CPU cores to use (-1 for all)
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.n_jobs = n_jobs
        
        self.model = SKLearnRandomForest(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=n_jobs
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RandomForestClassifier':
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
    
    def get_feature_importances(self) -> np.ndarray:
        """Get feature importances from the trained model."""
        return self.model.feature_importances_
    
    def get_params(self, deep: bool = True) -> dict:
        """Get model parameters."""
        return self.model.get_params(deep=deep)
    
    def set_params(self, **params) -> 'RandomForestClassifier':
        """Set model parameters."""
        self.model.set_params(**params)
        return self
