"""Evaluation metrics and cross-validation utilities."""

from typing import Dict, List, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None
) -> Dict[str, float]:
    """
    Evaluate model performance with multiple metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (for ROC-AUC)
        
    Returns:
        Dictionary of metric scores
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary'),
        'recall': recall_score(y_true, y_pred, average='binary'),
        'f1': f1_score(y_true, y_pred, average='binary')
    }
    
    # Add ROC-AUC if probabilities provided
    if y_proba is not None:
        if len(y_proba.shape) == 2:
            # Use probability of positive class
            y_proba = y_proba[:, 1]
        metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
    
    return metrics


def repeated_stratified_cv(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    n_repeats: int = 4,
    random_state: int = 42
) -> Dict[str, List[float]]:
    """
    Perform repeated stratified k-fold cross-validation.
    
    This performs stratified k-fold cross-validation multiple times with 
    different randomization in each repetition.
    
    Args:
        model: Classifier with fit, predict, and predict_proba methods
        X: Feature matrix
        y: Labels
        n_splits: Number of folds (default: 5)
        n_repeats: Number of repetitions (default: 4)
        random_state: Random seed
        
    Returns:
        Dictionary with lists of metric scores across all folds
    """
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state
    )
    
    # Storage for all fold results
    all_metrics = {
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'roc_auc': []
    }
    
    fold_num = 0
    total_folds = n_splits * n_repeats
    
    for train_idx, val_idx in rskf.split(X, y):
        fold_num += 1
        
        # Split data
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Train model
        model.fit(X_train, y_train)
        
        # Predict
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)
        
        # Evaluate
        fold_metrics = evaluate_model(y_val, y_pred, y_proba)
        
        # Store results
        for metric_name, metric_value in fold_metrics.items():
            all_metrics[metric_name].append(metric_value)
        
        # Print progress
        if fold_num % n_splits == 0:
            repeat_num = fold_num // n_splits
            print(f"Completed repeat {repeat_num}/{n_repeats}")
    
    return all_metrics


def create_comparison_table(
    results: Dict[str, Dict[str, List[float]]],
    output_path: str = None
) -> pd.DataFrame:
    """
    Create a comparison table of results from multiple models.
    
    Args:
        results: Nested dictionary with structure:
                 {model_name: {metric_name: [scores]}}
        output_path: Path to save CSV file (optional)
        
    Returns:
        DataFrame with mean ± std for each metric and model
    """
    rows = []
    
    for model_name, metrics in results.items():
        row = {'Model': model_name}
        
        for metric_name, scores in metrics.items():
            mean = np.mean(scores)
            std = np.std(scores)
            row[f'{metric_name}_mean'] = mean
            row[f'{metric_name}_std'] = std
            row[metric_name] = f"{mean:.4f} ± {std:.4f}"
        
        rows.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(rows)
    
    # Reorder columns: Model, then each metric (formatted), then mean/std columns
    metric_names = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    basic_cols = ['Model'] + [m for m in metric_names if m in df.columns]
    mean_std_cols = [col for col in df.columns if '_mean' in col or '_std' in col]
    df = df[basic_cols + mean_std_cols]
    
    # Save if path provided
    if output_path:
        df.to_csv(output_path, index=False)
        print(f"Comparison table saved to {output_path}")
    
    return df


def summarize_cv_results(cv_results: Dict[str, List[float]]) -> Dict[str, Dict[str, float]]:
    """
    Summarize cross-validation results with mean and std.
    
    Args:
        cv_results: Dictionary with metric names and lists of scores
        
    Returns:
        Dictionary with mean and std for each metric
    """
    summary = {}
    
    for metric_name, scores in cv_results.items():
        summary[metric_name] = {
            'mean': np.mean(scores),
            'std': np.std(scores),
            'min': np.min(scores),
            'max': np.max(scores)
        }
    
    return summary


def print_cv_summary(cv_results: Dict[str, List[float]]):
    """
    Print a formatted summary of cross-validation results.
    
    Args:
        cv_results: Dictionary with metric names and lists of scores
    """
    summary = summarize_cv_results(cv_results)
    
    print("\nCross-Validation Results:")
    print("-" * 60)
    print(f"{'Metric':<12} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10}")
    print("-" * 60)
    
    for metric_name, stats in summary.items():
        print(f"{metric_name:<12} "
              f"{stats['mean']:<10.4f} "
              f"{stats['std']:<10.4f} "
              f"{stats['min']:<10.4f} "
              f"{stats['max']:<10.4f}")
    
    print("-" * 60)
