"""
Script to train traditional machine learning models with TF-IDF and Word2Vec embeddings.
"""

import os
import sys
import time
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import IMDBDataLoader
from src.embeddings import TFIDFEmbedding, Word2VecEmbedding, create_tfidf_variants
from src.models import LogisticRegressionClassifier, AdaBoostClassifier, RandomForestClassifier
from src.evaluation import repeated_stratified_cv, print_cv_summary, create_comparison_table
from src.utils import load_config, set_random_seed, save_results


def main(args):
    """Main training function."""
    
    # Load configuration
    config = load_config(args.config)
    set_random_seed(config['random_seed'])
    
    print("=" * 80)
    print("IMDB Sentiment Classification - Traditional ML Models")
    print("=" * 80)
    
    # Load data
    print("\n[1/5] Loading IMDB dataset...")
    data_loader = IMDBDataLoader(config['data']['dataset_path'])
    (train_texts, train_labels), (test_texts, test_labels) = data_loader.load_all(
        max_samples=args.max_samples
    )
    
    # Combine for cross-validation
    all_texts = train_texts + test_texts
    import numpy as np
    all_labels = np.concatenate([train_labels, test_labels])
    
    print(f"Total samples: {len(all_texts)}")
    print(f"Positive samples: {np.sum(all_labels)}")
    print(f"Negative samples: {len(all_labels) - np.sum(all_labels)}")
    
    # Initialize models
    print("\n[2/5] Initializing models...")
    models = {
        'Logistic Regression': LogisticRegressionClassifier(**config['classifiers']['logistic_regression']),
        'AdaBoost': AdaBoostClassifier(**config['classifiers']['adaboost']),
        'Random Forest': RandomForestClassifier(**config['classifiers']['random_forest'])
    }
    
    # Initialize embeddings
    print("\n[3/5] Creating embeddings...")
    embedding_configs = []
    
    # TF-IDF variants
    if not args.skip_tfidf:
        print("  - TF-IDF (unigram, bigram, trigram)")
        tfidf_variants = create_tfidf_variants()
        for variant_name, tfidf_model in tfidf_variants.items():
            embedding_configs.append(('TF-IDF', variant_name, tfidf_model))
    
    # Word2Vec variants
    if not args.skip_word2vec:
        print("  - Word2Vec (CBOW, Skip-gram)")
        w2v_config = config['word2vec']
        
        # CBOW
        w2v_cbow = Word2VecEmbedding(
            vector_size=w2v_config['vector_size'],
            window=w2v_config['window'],
            min_count=w2v_config['min_count'],
            workers=w2v_config['workers'],
            sg=w2v_config['variants']['cbow']['sg'],
            epochs=w2v_config['epochs']
        )
        embedding_configs.append(('Word2Vec', 'CBOW', w2v_cbow))
        
        # Skip-gram
        w2v_skipgram = Word2VecEmbedding(
            vector_size=w2v_config['vector_size'],
            window=w2v_config['window'],
            min_count=w2v_config['min_count'],
            workers=w2v_config['workers'],
            sg=w2v_config['variants']['skipgram']['sg'],
            epochs=w2v_config['epochs']
        )
        embedding_configs.append(('Word2Vec', 'Skip-gram', w2v_skipgram))
    
    # Run experiments
    print("\n[4/5] Running experiments...")
    all_results = {}
    
    for embed_type, variant_name, embedding_model in embedding_configs:
        print(f"\n{'=' * 80}")
        print(f"Embedding: {embed_type} - {variant_name}")
        print(f"{'=' * 80}")
        
        # Fit embedding and transform data
        print(f"Fitting {embed_type} {variant_name}...")
        start_time = time.time()
        X = embedding_model.fit_transform(all_texts)
        embed_time = time.time() - start_time
        print(f"Embedding completed in {embed_time:.2f}s")
        print(f"Feature dimension: {X.shape[1]}")
        
        # Test each classifier
        for model_name, model in models.items():
            print(f"\n  Model: {model_name}")
            exp_name = f"{embed_type}_{variant_name}_{model_name}"
            
            try:
                # Run cross-validation
                cv_results = repeated_stratified_cv(
                    model=model,
                    X=X,
                    y=all_labels,
                    n_splits=config['cross_validation']['n_splits'],
                    n_repeats=config['cross_validation']['n_repeats'],
                    random_state=config['cross_validation']['random_state']
                )
                
                # Store results
                all_results[exp_name] = cv_results
                
                # Print summary
                print_cv_summary(cv_results)
                
            except Exception as e:
                print(f"  Error: {e}")
                continue
    
    # Create comparison table
    print("\n[5/5] Creating comparison table...")
    results_dir = Path(config['output']['tables_dir'])
    results_dir.mkdir(parents=True, exist_ok=True)
    
    comparison_table = create_comparison_table(
        all_results,
        output_path=str(results_dir / 'traditional_ml_results.csv')
    )
    
    print("\n" + "=" * 80)
    print("Top 10 Results by Accuracy:")
    print("=" * 80)
    sorted_df = comparison_table.sort_values('accuracy_mean', ascending=False)
    print(sorted_df[['Model', 'accuracy', 'f1', 'roc_auc']].head(10).to_string(index=False))
    
    # Save detailed results
    save_results(
        all_results,
        str(results_dir / 'traditional_ml_detailed.json'),
        format='json'
    )
    
    print("\n" + "=" * 80)
    print("Training completed!")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train traditional ML models")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum samples per class (for testing)"
    )
    parser.add_argument(
        "--skip-tfidf",
        action="store_true",
        help="Skip TF-IDF embeddings"
    )
    parser.add_argument(
        "--skip-word2vec",
        action="store_true",
        help="Skip Word2Vec embeddings"
    )
    
    args = parser.parse_args()
    main(args)
