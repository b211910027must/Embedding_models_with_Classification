"""LSTM classifier implementation using TensorFlow/Keras."""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.base import BaseEstimator, ClassifierMixin


class LSTMClassifier(BaseEstimator, ClassifierMixin):
    """
    LSTM (Long Short-Term Memory) classifier using TensorFlow/Keras.
    
    Mathematical Foundation:
    LSTM is a type of Recurrent Neural Network (RNN) designed to handle 
    long-term dependencies in sequential data.
    
    LSTM Cell Equations:
    1. Forget gate: f_t = σ(W_f · [h_{t-1}, x_t] + b_f)
    2. Input gate: i_t = σ(W_i · [h_{t-1}, x_t] + b_i)
    3. Candidate cell state: C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C)
    4. Cell state update: C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t
    5. Output gate: o_t = σ(W_o · [h_{t-1}, x_t] + b_o)
    6. Hidden state: h_t = o_t ⊙ tanh(C_t)
    
    where:
    - σ is sigmoid function
    - ⊙ is element-wise multiplication
    - W are weight matrices, b are bias vectors
    
    Bidirectional LSTM processes sequences in both forward and backward 
    directions, capturing context from both past and future.
    
    Advantages:
    - Captures sequential dependencies and context
    - Handles variable-length sequences
    - Can learn complex temporal patterns
    - Bidirectional variant captures both directions
    
    Disadvantages:
    - Slower to train than traditional ML models
    - Requires more data for good performance
    - More hyperparameters to tune
    - Requires sequence data (not suitable for TF-IDF)
    """
    
    def __init__(
        self,
        input_dim: int = None,
        units: int = 128,
        dropout: float = 0.5,
        recurrent_dropout: float = 0.2,
        epochs: int = 10,
        batch_size: int = 32,
        validation_split: float = 0.2,
        random_state: int = 42
    ):
        """
        Initialize LSTM classifier.
        
        Args:
            input_dim: Input feature dimension (will be set on first fit)
            units: Number of LSTM units
            dropout: Dropout rate for LSTM layers
            recurrent_dropout: Recurrent dropout rate
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Fraction of training data to use for validation
            random_state: Random seed for reproducibility
        """
        self.input_dim = input_dim
        self.units = units
        self.dropout = dropout
        self.recurrent_dropout = recurrent_dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.random_state = random_state
        
        self.model = None
        self.history = None
        
        # Set random seeds
        tf.random.set_seed(random_state)
        np.random.seed(random_state)
    
    def _build_model(self, input_dim: int):
        """
        Build the LSTM model architecture.
        
        Args:
            input_dim: Input feature dimension
        """
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=(None, input_dim)),
            
            # Bidirectional LSTM layer
            layers.Bidirectional(
                layers.LSTM(
                    self.units,
                    dropout=self.dropout,
                    recurrent_dropout=self.recurrent_dropout,
                    return_sequences=False
                )
            ),
            
            # Dense layer with ReLU activation
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            
            # Output layer with sigmoid for binary classification
            layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
    
    def _prepare_sequences(self, X: np.ndarray) -> np.ndarray:
        """
        Prepare data for LSTM (add sequence dimension if needed).
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Reshaped data (n_samples, 1, n_features)
        """
        if len(X.shape) == 2:
            # Add sequence dimension
            return np.expand_dims(X, axis=1)
        return X
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LSTMClassifier':
        """
        Train the LSTM classifier.
        
        Args:
            X: Feature matrix (n_samples, n_features) or (n_samples, seq_len, n_features)
            y: Labels (n_samples,)
            
        Returns:
            self
        """
        # Prepare sequences
        X_seq = self._prepare_sequences(X)
        
        # Build model if not already built
        if self.model is None:
            input_dim = X_seq.shape[-1]
            self._build_model(input_dim)
        
        # Train model
        self.history = self.model.fit(
            X_seq, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=self.validation_split,
            verbose=0
        )
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Feature matrix (n_samples, n_features) or (n_samples, seq_len, n_features)
            
        Returns:
            Predicted labels (n_samples,)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        X_seq = self._prepare_sequences(X)
        predictions = self.model.predict(X_seq, verbose=0)
        return (predictions > 0.5).astype(int).flatten()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix (n_samples, n_features) or (n_samples, seq_len, n_features)
            
        Returns:
            Class probabilities (n_samples, 2)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        X_seq = self._prepare_sequences(X)
        proba_positive = self.model.predict(X_seq, verbose=0).flatten()
        proba_negative = 1 - proba_positive
        return np.vstack([proba_negative, proba_positive]).T
    
    def get_params(self, deep: bool = True) -> dict:
        """Get model parameters."""
        return {
            'input_dim': self.input_dim,
            'units': self.units,
            'dropout': self.dropout,
            'recurrent_dropout': self.recurrent_dropout,
            'epochs': self.epochs,
            'batch_size': self.batch_size,
            'validation_split': self.validation_split,
            'random_state': self.random_state
        }
    
    def set_params(self, **params) -> 'LSTMClassifier':
        """Set model parameters."""
        for key, value in params.items():
            setattr(self, key, value)
        return self
    
    def save(self, path: str):
        """Save the LSTM model."""
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        self.model.save(path)
    
    def load(self, path: str):
        """Load an LSTM model."""
        self.model = keras.models.load_model(path)
