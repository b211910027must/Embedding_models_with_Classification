"""Helper utility functions."""

import os
import json
import pickle
import random
from typing import Any, Dict
import numpy as np
import yaml


def load_config(config_path: str = "config/config.yaml") -> Dict:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def set_random_seed(seed: int = 42):
    """
    Set random seed for reproducibility across libraries.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    
    # Try to set TensorFlow seed if available
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    
    # Try to set PyTorch seed if available
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_results(results: Any, filepath: str, format: str = 'json'):
    """
    Save results to file.
    
    Args:
        results: Results object to save
        filepath: Path to save file
        format: Format ('json', 'pickle', 'npy')
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    if format == 'json':
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
    elif format == 'pickle':
        with open(filepath, 'wb') as f:
            pickle.dump(results, f)
    elif format == 'npy':
        np.save(filepath, results)
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    print(f"Results saved to {filepath}")


def load_results(filepath: str, format: str = 'json') -> Any:
    """
    Load results from file.
    
    Args:
        filepath: Path to file
        format: Format ('json', 'pickle', 'npy')
        
    Returns:
        Loaded results
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    
    if format == 'json':
        with open(filepath, 'r') as f:
            return json.load(f)
    elif format == 'pickle':
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    elif format == 'npy':
        return np.load(filepath, allow_pickle=True)
    else:
        raise ValueError(f"Unsupported format: {format}")


def ensure_dir(directory: str):
    """
    Ensure a directory exists, create if it doesn't.
    
    Args:
        directory: Directory path
    """
    os.makedirs(directory, exist_ok=True)


def get_project_root() -> str:
    """
    Get the project root directory.
    
    Returns:
        Path to project root
    """
    current_file = os.path.abspath(__file__)
    # Go up: helpers.py -> utils -> src -> project root
    return os.path.dirname(os.path.dirname(os.path.dirname(current_file)))


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable string.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}h"
