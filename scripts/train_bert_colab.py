"""
Script to train models with BERT embeddings.
This script is optimized for Google Colab with T4 GPU.

Usage in Colab:
1. Upload this script and the src/ directory to Colab
2. Install requirements: !pip install -r requirements.txt
3. Run: !python train_bert_colab.py --dataset-path /content/aclImdb
"""

import os
import sys
import time
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.data import IMDBDataLoader
from src.embeddings import BERTEmbedding, get_supported_models
from src.models import LogisticRegressionClassifier, RandomForestClassifier
from src.evaluation import repeated_stratified_cv, print_cv_summary, create_comparison_table
from src.utils import load_config, set_random_seed, save_results, ensure_dir


def main(args):
    """Main training function for BERT embeddings."""
    
    # Set random seed
    set_random_seed(42)
    
    print("=" * 80)
    print("IMDB Sentiment Classification - BERT Embeddings")
    print("=" * 80)
    
    # Check GPU availability
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nDevice: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Load data
    print("\n[1/4] Loading IMDB dataset...")
    data_loader = IMDBDataLoader(args.dataset_path)
    (train_texts, train_labels), (test_texts, test_labels) = data_loader.load_all(
        max_samples=args.max_samples
    )
    
    # Combine for cross-validation
    all_texts = train_texts + test_texts
    all_labels = np.concatenate([train_labels, test_labels])
    
    print(f"Total samples: {len(all_texts)}")
    
    # Select models to use
    if args.bert_models:
        bert_models = args.bert_models.split(',')
    else:
        bert_models = ['bert-base-uncased', 'distilbert-base-uncased']
    
    print(f"\nBERT models to use: {bert_models}")
    
    # Initialize classifiers (use faster ones for BERT)
    print("\n[2/4] Initializing classifiers...")
    classifiers = {
        'Logistic Regression': LogisticRegressionClassifier(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    # Run experiments
    print("\n[3/4] Running experiments...")
    all_results = {}
    embeddings_cache = {}
    
    for model_name in bert_models:
        print(f"\n{'=' * 80}")
        print(f"BERT Model: {model_name}")
        print(f"{'=' * 80}")
        
        try:
            # Create BERT embedding
            bert_embedding = BERTEmbedding(
                model_name=model_name,
                max_length=args.max_length,
                batch_size=args.batch_size,
                pooling_strategy=args.pooling_strategy,
                device=device
            )
            
            # Extract embeddings
            print(f"Extracting embeddings...")
            start_time = time.time()
            X = bert_embedding.transform(all_texts)
            embed_time = time.time() - start_time
            print(f"Embedding completed in {embed_time:.2f}s")
            print(f"Embedding dimension: {X.shape[1]}")
            
            # Save embeddings
            if args.save_embeddings:
                embed_dir = Path(args.output_dir) / 'embeddings'
                ensure_dir(str(embed_dir))
                embed_path = embed_dir / f'{model_name.replace("/", "_")}_embeddings.npy'
                bert_embedding.save_embeddings(X, str(embed_path))
                print(f"Embeddings saved to {embed_path}")
            
            embeddings_cache[model_name] = X
            
            # Test each classifier
            for clf_name, clf_model in classifiers.items():
                print(f"\n  Classifier: {clf_name}")
                exp_name = f"BERT_{model_name}_{clf_name}"
                
                try:
                    # Run cross-validation
                    cv_results = repeated_stratified_cv(
                        model=clf_model,
                        X=X,
                        y=all_labels,
                        n_splits=args.n_splits,
                        n_repeats=args.n_repeats,
                        random_state=42
                    )
                    
                    # Store results
                    all_results[exp_name] = cv_results
                    
                    # Print summary
                    print_cv_summary(cv_results)
                    
                except Exception as e:
                    print(f"  Error in classification: {e}")
                    continue
            
            # Clear GPU memory
            if device == "cuda":
                import torch
                del bert_embedding
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"Error processing {model_name}: {e}")
            continue
    
    # Create comparison table
    print("\n[4/4] Creating comparison table...")
    results_dir = Path(args.output_dir) / 'tables'
    ensure_dir(str(results_dir))
    
    comparison_table = create_comparison_table(
        all_results,
        output_path=str(results_dir / 'bert_results.csv')
    )
    
    print("\n" + "=" * 80)
    print("Results Summary:")
    print("=" * 80)
    sorted_df = comparison_table.sort_values('accuracy_mean', ascending=False)
    print(sorted_df[['Model', 'accuracy', 'f1', 'roc_auc']].to_string(index=False))
    
    # Save detailed results
    save_results(
        all_results,
        str(results_dir / 'bert_detailed.json'),
        format='json'
    )
    
    print("\n" + "=" * 80)
    print("BERT training completed!")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train models with BERT embeddings")
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="data/aclImdb",
        help="Path to aclImdb dataset"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples per class (for testing)"
    )
    parser.add_argument(
        "--bert-models",
        type=str,
        default=None,
        help="Comma-separated list of BERT models (default: bert-base-uncased,distilbert-base-uncased)"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for BERT encoding"
    )
    parser.add_argument(
        "--pooling-strategy",
        type=str,
        default="cls",
        choices=["cls", "mean"],
        help="Pooling strategy for BERT embeddings"
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of cross-validation folds"
    )
    parser.add_argument(
        "--n-repeats",
        type=int,
        default=4,
        help="Number of cross-validation repeats"
    )
    parser.add_argument(
        "--save-embeddings",
        action="store_true",
        help="Save BERT embeddings to disk"
    )
    
    args = parser.parse_args()
    main(args)
