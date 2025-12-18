"""BERT and transformer-based embedding implementation."""

from typing import List, Literal
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm


class BERTEmbedding:
    """
    BERT-based embedding for feature extraction (no fine-tuning).
    
    BERT (Bidirectional Encoder Representations from Transformers) uses:
    - Transformer architecture with self-attention
    - Bidirectional context understanding
    - Pre-trained on large text corpora
    
    Supported models:
    - bert-base-uncased: 12 layers, 768 hidden size, 110M parameters
    - bert-large-uncased: 24 layers, 1024 hidden size, 340M parameters
    - distilbert-base-uncased: Distilled BERT, 6 layers, 66M parameters (faster)
    - roberta-base: RoBERTa variant, optimized training, 125M parameters
    - albert-base-v2: Parameter-efficient BERT, 12M parameters
    
    Pooling strategies:
    - CLS token: Use the [CLS] token representation
    - Mean pooling: Average all token representations
    """
    
    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        max_length: int = 512,
        batch_size: int = 16,
        pooling_strategy: Literal["cls", "mean"] = "cls",
        device: str = None
    ):
        """
        Initialize BERT embedding.
        
        Args:
            model_name: Name of the pre-trained model
            max_length: Maximum sequence length
            batch_size: Batch size for processing
            pooling_strategy: How to pool token embeddings ("cls" or "mean")
            device: Device to use ("cuda" or "cpu", None for auto-detect)
        """
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.pooling_strategy = pooling_strategy
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Load model and tokenizer
        print(f"Loading {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()  # Set to evaluation mode
        
        print(f"Model loaded on {self.device}")
    
    def _encode_batch(self, texts: List[str]) -> np.ndarray:
        """
        Encode a batch of texts.
        
        Args:
            texts: List of text documents
            
        Returns:
            Embeddings for the batch
        """
        # Tokenize
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # Move to device
        encoded = {key: val.to(self.device) for key, val in encoded.items()}
        
        # Get embeddings
        with torch.no_grad():
            outputs = self.model(**encoded)
        
        # Extract embeddings based on pooling strategy
        if self.pooling_strategy == "cls":
            # Use CLS token (first token)
            embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        elif self.pooling_strategy == "mean":
            # Mean pooling over all tokens
            attention_mask = encoded['attention_mask'].unsqueeze(-1).cpu().numpy()
            hidden_states = outputs.last_hidden_state.cpu().numpy()
            # Average only over non-padding tokens
            embeddings = (hidden_states * attention_mask).sum(axis=1) / attention_mask.sum(axis=1)
        else:
            raise ValueError(f"Invalid pooling strategy: {self.pooling_strategy}")
        
        return embeddings
    
    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transform texts to BERT embeddings.
        
        Args:
            texts: List of text documents
            
        Returns:
            Embedding matrix (n_samples, hidden_size)
        """
        all_embeddings = []
        
        # Process in batches
        for i in tqdm(range(0, len(texts), self.batch_size), 
                     desc=f"Encoding with {self.model_name}"):
            batch = texts[i:i + self.batch_size]
            embeddings = self._encode_batch(batch)
            all_embeddings.append(embeddings)
        
        return np.vstack(all_embeddings)
    
    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        For compatibility with other embeddings (BERT doesn't need fitting).
        
        Args:
            texts: List of text documents
            
        Returns:
            Embedding matrix (n_samples, hidden_size)
        """
        return self.transform(texts)
    
    def fit(self, texts: List[str]) -> 'BERTEmbedding':
        """
        For compatibility with other embeddings (BERT doesn't need fitting).
        
        Args:
            texts: List of text documents (not used)
            
        Returns:
            self
        """
        return self
    
    def get_embedding_size(self) -> int:
        """Get the size of the embedding vectors."""
        return self.model.config.hidden_size
    
    def save_embeddings(self, embeddings: np.ndarray, path: str):
        """Save embeddings to disk."""
        np.save(path, embeddings)
    
    @staticmethod
    def load_embeddings(path: str) -> np.ndarray:
        """Load embeddings from disk."""
        return np.load(path)


def get_supported_models() -> List[str]:
    """
    Get list of supported BERT-based models.
    
    Returns:
        List of model names
    """
    return [
        "bert-base-uncased",
        "bert-large-uncased",
        "distilbert-base-uncased",
        "roberta-base",
        "albert-base-v2"
    ]
