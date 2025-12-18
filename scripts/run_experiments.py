"""
Master script to run all experiments.
This will run both traditional ML and BERT-based experiments.
"""

import os
import sys
import time
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from src.data import IMDBDataLoader
from src.embeddings import (
    TFIDFEmbedding, Word2VecEmbedding, BERTEmbedding,
    create_tfidf_variants, get_supported_models
)
from src.models import (
    LogisticRegressionClassifier,
    AdaBoostClassifier,
    RandomForestClassifier,
    LSTMClassifier
)
from src.evaluation import repeated_stratified_cv, print_cv_summary, create_comparison_table
from src.utils import load_config, set_random_seed, save_results, ensure_dir


def run_traditional_experiments(config, all_texts, all_labels, args):
    """Run experiments with TF-IDF and Word2Vec."""
    
    print("\n" + "=" * 80)
    print("PART 1: Traditional Embeddings (TF-IDF, Word2Vec)")
    print("=" * 80)
    
    results = {}
    
    # Initialize models
    models = {
        'Logistic Regression': LogisticRegressionClassifier(**config['classifiers']['logistic_regression']),
        'AdaBoost': AdaBoostClassifier(**config['classifiers']['adaboost']),
        'Random Forest': RandomForestClassifier(**config['classifiers']['random_forest'])
    }
    
    # TF-IDF variants
    if not args.skip_tfidf:
        print("\n--- TF-IDF Embeddings ---")
        tfidf_variants = create_tfidf_variants()
        
        for variant_name, tfidf_model in tfidf_variants.items():
            print(f"\nTF-IDF {variant_name}:")
            X = tfidf_model.fit_transform(all_texts)
            print(f"  Feature dimension: {X.shape[1]}")
            
            for model_name, model in models.items():
                exp_name = f"TF-IDF_{variant_name}_{model_name}"
                print(f"  Testing {model_name}...", end=" ", flush=True)
                
                try:
                    cv_results = repeated_stratified_cv(
                        model=model,
                        X=X,
                        y=all_labels,
                        n_splits=config['cross_validation']['n_splits'],
                        n_repeats=config['cross_validation']['n_repeats'],
                        random_state=config['cross_validation']['random_state']
                    )
                    results[exp_name] = cv_results
                    mean_acc = np.mean(cv_results['accuracy'])
                    print(f"Accuracy: {mean_acc:.4f}")
                except Exception as e:
                    print(f"Error: {e}")
    
    # Word2Vec variants
    if not args.skip_word2vec:
        print("\n--- Word2Vec Embeddings ---")
        w2v_config = config['word2vec']
        
        for variant_name, sg_value in [('CBOW', 0), ('Skip-gram', 1)]:
            print(f"\nWord2Vec {variant_name}:")
            w2v_model = Word2VecEmbedding(
                vector_size=w2v_config['vector_size'],
                window=w2v_config['window'],
                min_count=w2v_config['min_count'],
                workers=w2v_config['workers'],
                sg=sg_value,
                epochs=w2v_config['epochs']
            )
            X = w2v_model.fit_transform(all_texts)
            print(f"  Feature dimension: {X.shape[1]}")
            
            for model_name, model in models.items():
                exp_name = f"Word2Vec_{variant_name}_{model_name}"
                print(f"  Testing {model_name}...", end=" ", flush=True)
                
                try:
                    cv_results = repeated_stratified_cv(
                        model=model,
                        X=X,
                        y=all_labels,
                        n_splits=config['cross_validation']['n_splits'],
                        n_repeats=config['cross_validation']['n_repeats'],
                        random_state=config['cross_validation']['random_state']
                    )
                    results[exp_name] = cv_results
                    mean_acc = np.mean(cv_results['accuracy'])
                    print(f"Accuracy: {mean_acc:.4f}")
                except Exception as e:
                    print(f"Error: {e}")
    
    return results


def run_bert_experiments(config, all_texts, all_labels, args):
    """Run experiments with BERT embeddings."""
    
    print("\n" + "=" * 80)
    print("PART 2: BERT Embeddings")
    print("=" * 80)
    
    results = {}
    
    # Use faster classifiers for BERT
    classifiers = {
        'Logistic Regression': LogisticRegressionClassifier(**config['classifiers']['logistic_regression']),
        'Random Forest': RandomForestClassifier(n_estimators=50, random_state=42)
    }
    
    # Select BERT models
    if args.bert_models:
        bert_models = args.bert_models.split(',')
    else:
        # Use subset for faster execution
        bert_models = ['bert-base-uncased', 'distilbert-base-uncased']
    
    print(f"BERT models: {bert_models}")
    
    for model_name in bert_models:
        print(f"\n--- {model_name} ---")
        
        try:
            bert_embedding = BERTEmbedding(
                model_name=model_name,
                max_length=config['bert']['max_length'],
                batch_size=config['bert']['batch_size'],
                pooling_strategy=config['bert']['pooling_strategy']
            )
            
            print("  Extracting embeddings...", end=" ", flush=True)
            start_time = time.time()
            X = bert_embedding.transform(all_texts)
            embed_time = time.time() - start_time
            print(f"Done ({embed_time:.2f}s)")
            print(f"  Feature dimension: {X.shape[1]}")
            
            for clf_name, clf_model in classifiers.items():
                exp_name = f"BERT_{model_name}_{clf_name}"
                print(f"  Testing {clf_name}...", end=" ", flush=True)
                
                try:
                    cv_results = repeated_stratified_cv(
                        model=clf_model,
                        X=X,
                        y=all_labels,
                        n_splits=config['cross_validation']['n_splits'],
                        n_repeats=config['cross_validation']['n_repeats'],
                        random_state=config['cross_validation']['random_state']
                    )
                    results[exp_name] = cv_results
                    mean_acc = np.mean(cv_results['accuracy'])
                    print(f"Accuracy: {mean_acc:.4f}")
                except Exception as e:
                    print(f"Error: {e}")
            
            # Clear memory
            del bert_embedding
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"Error processing {model_name}: {e}")
    
    return results


def main(args):
    """Main experiment runner."""
    
    # Load configuration
    config = load_config(args.config)
    set_random_seed(config['random_seed'])
    
    print("=" * 80)
    print("IMDB Sentiment Classification - Full Experiment Suite")
    print("=" * 80)
    print(f"Configuration: {args.config}")
    print(f"Max samples per class: {args.max_samples or 'All'}")
    
    # Load data
    print("\nLoading IMDB dataset...")
    data_loader = IMDBDataLoader(config['data']['dataset_path'])
    (train_texts, train_labels), (test_texts, test_labels) = data_loader.load_all(
        max_samples=args.max_samples
    )
    
    # Combine for cross-validation
    all_texts = train_texts + test_texts
    all_labels = np.concatenate([train_labels, test_labels])
    
    print(f"Total samples: {len(all_texts)}")
    print(f"Positive: {np.sum(all_labels)}, Negative: {len(all_labels) - np.sum(all_labels)}")
    
    # Run experiments
    all_results = {}
    
    # Traditional embeddings
    if not (args.skip_tfidf and args.skip_word2vec):
        traditional_results = run_traditional_experiments(config, all_texts, all_labels, args)
        all_results.update(traditional_results)
    
    # BERT embeddings
    if not args.skip_bert:
        bert_results = run_bert_experiments(config, all_texts, all_labels, args)
        all_results.update(bert_results)
    
    # Create comparison tables
    print("\n" + "=" * 80)
    print("Creating Results Summary")
    print("=" * 80)
    
    results_dir = Path(config['output']['tables_dir'])
    ensure_dir(str(results_dir))
    
    # Overall comparison
    comparison_table = create_comparison_table(
        all_results,
        output_path=str(results_dir / 'all_experiments_results.csv')
    )
    
    # Display top results
    print("\nTop 10 Results by Accuracy:")
    sorted_df = comparison_table.sort_values('accuracy_mean', ascending=False)
    print(sorted_df[['Model', 'accuracy', 'f1', 'roc_auc']].head(10).to_string(index=False))
    
    print("\nTop 10 Results by F1 Score:")
    sorted_df = comparison_table.sort_values('f1_mean', ascending=False)
    print(sorted_df[['Model', 'accuracy', 'f1', 'roc_auc']].head(10).to_string(index=False))
    
    # Save detailed results
    save_results(
        all_results,
        str(results_dir / 'all_experiments_detailed.json'),
        format='json'
    )
    
    print("\n" + "=" * 80)
    print("All experiments completed!")
    print(f"Results saved to: {results_dir}")
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all experiments")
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
    parser.add_argument(
        "--skip-bert",
        action="store_true",
        help="Skip BERT embeddings"
    )
    parser.add_argument(
        "--bert-models",
        type=str,
        default=None,
        help="Comma-separated list of BERT models"
    )
    
    args = parser.parse_args()
    main(args)
