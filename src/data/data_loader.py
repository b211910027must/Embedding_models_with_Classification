"""Data loader for aclImdb dataset."""

import os
from pathlib import Path
from typing import Tuple, List
import numpy as np
from tqdm import tqdm


class IMDBDataLoader:
    """
    Loader for aclImdb dataset from local directory structure.
    
    Expected structure:
    aclImdb/
        train/
            pos/
            neg/
        test/
            pos/
            neg/
    """
    
    def __init__(self, dataset_path: str):
        """
        Initialize the data loader.
        
        Args:
            dataset_path: Path to the aclImdb directory
        """
        self.dataset_path = Path(dataset_path)
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset path not found: {dataset_path}")
    
    def _load_texts_from_folder(self, folder_path: Path) -> List[str]:
        """
        Load all text files from a folder.
        
        Args:
            folder_path: Path to the folder containing text files
            
        Returns:
            List of text strings
        """
        texts = []
        if not folder_path.exists():
            raise FileNotFoundError(f"Folder not found: {folder_path}")
        
        files = sorted(folder_path.glob("*.txt"))
        for file_path in tqdm(files, desc=f"Loading {folder_path.name}", leave=False):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    texts.append(f.read())
            except Exception as e:
                print(f"Error reading {file_path}: {e}")
        
        return texts
    
    def load_train(self, max_samples: int = None) -> Tuple[List[str], np.ndarray]:
        """
        Load training data.
        
        Args:
            max_samples: Maximum number of samples per class (for testing)
            
        Returns:
            Tuple of (texts, labels) where labels are 0 (negative) or 1 (positive)
        """
        train_path = self.dataset_path / "train"
        
        # Load positive samples
        pos_path = train_path / "pos"
        pos_texts = self._load_texts_from_folder(pos_path)
        if max_samples:
            pos_texts = pos_texts[:max_samples]
        pos_labels = np.ones(len(pos_texts), dtype=np.int32)
        
        # Load negative samples
        neg_path = train_path / "neg"
        neg_texts = self._load_texts_from_folder(neg_path)
        if max_samples:
            neg_texts = neg_texts[:max_samples]
        neg_labels = np.zeros(len(neg_texts), dtype=np.int32)
        
        # Combine
        texts = pos_texts + neg_texts
        labels = np.concatenate([pos_labels, neg_labels])
        
        print(f"Loaded {len(texts)} training samples "
              f"({len(pos_texts)} positive, {len(neg_texts)} negative)")
        
        return texts, labels
    
    def load_test(self, max_samples: int = None) -> Tuple[List[str], np.ndarray]:
        """
        Load test data.
        
        Args:
            max_samples: Maximum number of samples per class (for testing)
            
        Returns:
            Tuple of (texts, labels) where labels are 0 (negative) or 1 (positive)
        """
        test_path = self.dataset_path / "test"
        
        # Load positive samples
        pos_path = test_path / "pos"
        pos_texts = self._load_texts_from_folder(pos_path)
        if max_samples:
            pos_texts = pos_texts[:max_samples]
        pos_labels = np.ones(len(pos_texts), dtype=np.int32)
        
        # Load negative samples
        neg_path = test_path / "neg"
        neg_texts = self._load_texts_from_folder(neg_path)
        if max_samples:
            neg_texts = neg_texts[:max_samples]
        neg_labels = np.zeros(len(neg_texts), dtype=np.int32)
        
        # Combine
        texts = pos_texts + neg_texts
        labels = np.concatenate([pos_labels, neg_labels])
        
        print(f"Loaded {len(texts)} test samples "
              f"({len(pos_texts)} positive, {len(neg_texts)} negative)")
        
        return texts, labels
    
    def load_all(self, max_samples: int = None) -> Tuple[
        Tuple[List[str], np.ndarray], 
        Tuple[List[str], np.ndarray]
    ]:
        """
        Load both training and test data.
        
        Args:
            max_samples: Maximum number of samples per class (for testing)
            
        Returns:
            Tuple of ((train_texts, train_labels), (test_texts, test_labels))
        """
        train_data = self.load_train(max_samples)
        test_data = self.load_test(max_samples)
        return train_data, test_data
