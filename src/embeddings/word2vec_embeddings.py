"""Word2Vec embedding implementation."""

from typing import List
import numpy as np
from gensim.models import Word2Vec
from nltk.tokenize import word_tokenize
import nltk


# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)


class Word2VecEmbedding:
    """
    Word2Vec embedding using Gensim.
    
    Word2Vec creates dense vector representations of words by predicting context.
    Two architectures:
    
    1. CBOW (Continuous Bag of Words): Predicts target word from context words
       - Faster training
       - Better for smaller datasets
       - Good for frequent words
    
    2. Skip-gram: Predicts context words from target word
       - Slower training
       - Better for larger datasets
       - Better for rare words
       
    Sentence embeddings are created using mean pooling of word vectors.
    """
    
    def __init__(
        self,
        vector_size: int = 300,
        window: int = 5,
        min_count: int = 2,
        workers: int = 4,
        sg: int = 0,  # 0 for CBOW, 1 for Skip-gram
        epochs: int = 10
    ):
        """
        Initialize Word2Vec embedding.
        
        Args:
            vector_size: Dimensionality of word vectors
            window: Context window size
            min_count: Minimum word frequency
            workers: Number of worker threads
            sg: Training algorithm (0=CBOW, 1=Skip-gram)
            epochs: Number of training epochs
        """
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.sg = sg
        self.epochs = epochs
        self.model = None
        
    def _tokenize_texts(self, texts: List[str]) -> List[List[str]]:
        """
        Tokenize texts into lists of words.
        
        Args:
            texts: List of text documents
            
        Returns:
            List of tokenized documents
        """
        return [word_tokenize(text.lower()) for text in texts]
    
    def fit(self, texts: List[str]) -> 'Word2VecEmbedding':
        """
        Train Word2Vec model on texts.
        
        Args:
            texts: List of text documents
            
        Returns:
            self
        """
        tokenized_texts = self._tokenize_texts(texts)
        
        self.model = Word2Vec(
            sentences=tokenized_texts,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            sg=self.sg,
            epochs=self.epochs
        )
        
        return self
    
    def _text_to_vector(self, text: str) -> np.ndarray:
        """
        Convert a single text to vector using mean pooling.
        
        Args:
            text: Input text
            
        Returns:
            Vector representation of the text
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        tokens = word_tokenize(text.lower())
        vectors = []
        
        for token in tokens:
            if token in self.model.wv:
                vectors.append(self.model.wv[token])
        
        if len(vectors) == 0:
            # Return zero vector if no words found in vocabulary
            return np.zeros(self.vector_size)
        
        # Mean pooling
        return np.mean(vectors, axis=0)
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts to Word2Vec vectors.
        
        Args:
            texts: List of text documents
            
        Returns:
            Feature matrix (n_samples, vector_size)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        vectors = [self._text_to_vector(text) for text in texts]
        return np.array(vectors)
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        Train the model and transform texts in one step.
        
        Args:
            texts: List of text documents
            
        Returns:
            Feature matrix (n_samples, vector_size)
        """
        self.fit(texts)
        return self.transform(texts)
    
    def get_vocab_size(self) -> int:
        """Get the vocabulary size."""
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        return len(self.model.wv)
    
    def save(self, path: str):
        """Save the Word2Vec model."""
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        self.model.save(path)
    
    def load(self, path: str):
        """Load a Word2Vec model."""
        self.model = Word2Vec.load(path)
