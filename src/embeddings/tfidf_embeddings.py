"""TF-IDF embedding implementation."""

from typing import List, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


class TFIDFEmbedding:
    """
    TF-IDF (Term Frequency-Inverse Document Frequency) embedding.
    
    TF-IDF measures the importance of a term in a document relative to a corpus.
    - TF (Term Frequency): How often a term appears in a document
    - IDF (Inverse Document Frequency): How rare/unique a term is across all documents
    
    Formula: TF-IDF(t, d) = TF(t, d) * IDF(t)
    where IDF(t) = log(N / df(t)) + 1
    N = total documents, df(t) = documents containing term t
    """
    
    def __init__(
        self, 
        ngram_range: Tuple[int, int] = (1, 1),
        max_features: int = 10000,
        min_df: int = 2,
        max_df: float = 0.95
    ):
        """
        Initialize TF-IDF embedding.
        
        Args:
            ngram_range: Range of n-grams to consider (e.g., (1,1) for unigram)
            max_features: Maximum number of features (vocabulary size)
            min_df: Minimum document frequency (ignore terms appearing in fewer documents)
            max_df: Maximum document frequency (ignore terms appearing in more documents)
        """
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.vectorizer = None
        
    def fit(self, texts: List[str]) -> 'TFIDFEmbedding':
        """
        Fit the TF-IDF vectorizer on training texts.
        
        Args:
            texts: List of text documents
            
        Returns:
            self
        """
        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            lowercase=True,
            strip_accents='unicode'
        )
        self.vectorizer.fit(texts)
        return self
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts to TF-IDF vectors.
        
        Args:
            texts: List of text documents
            
        Returns:
            TF-IDF feature matrix (n_samples, n_features)
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        return self.vectorizer.transform(texts).toarray()
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        Fit the vectorizer and transform texts in one step.
        
        Args:
            texts: List of text documents
            
        Returns:
            TF-IDF feature matrix (n_samples, n_features)
        """
        self.fit(texts)
        return self.transform(texts)
    
    def get_feature_names(self) -> List[str]:
        """Get the feature names (vocabulary)."""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        return self.vectorizer.get_feature_names_out().tolist()
    
    def get_vocab_size(self) -> int:
        """Get the vocabulary size."""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        return len(self.vectorizer.vocabulary_)


def create_tfidf_variants() -> dict:
    """
    Create TF-IDF embedding variants with different n-gram ranges.
    
    Returns:
        Dictionary with keys 'unigram', 'bigram', 'trigram' and TFIDFEmbedding values
    """
    return {
        'unigram': TFIDFEmbedding(ngram_range=(1, 1)),
        'bigram': TFIDFEmbedding(ngram_range=(1, 2)),
        'trigram': TFIDFEmbedding(ngram_range=(1, 3))
    }
