# Embedding Models with Classification

A comprehensive study comparing different text embedding methods and classification models on the IMDB movie review dataset for sentiment analysis.

## 📋 Project Overview

This project systematically evaluates combinations of text embedding techniques and machine learning classifiers to determine the most effective approach for sentiment classification on movie reviews.

### Embedding Methods

1. **TF-IDF** (Term Frequency-Inverse Document Frequency)
   - Unigram, Bigram, and Trigram variants
   - Fast and interpretable
   - Works well with sparse high-dimensional data

2. **Word2Vec**
   - CBOW (Continuous Bag of Words)
   - Skip-gram
   - Dense semantic representations
   - Mean pooling for sentence embeddings

3. **BERT Variants** (Feature Extraction)
   - bert-base-uncased
   - bert-large-uncased
   - distilbert-base-uncased
   - roberta-base
   - albert-base-v2
   - Pre-trained transformers without fine-tuning

### Classification Models

1. **Logistic Regression** - Fast linear classifier
2. **AdaBoost** - Ensemble boosting method
3. **Random Forest** - Ensemble bagging method
4. **LSTM** (Bidirectional) - Deep learning for sequences

### Evaluation

- **Cross-Validation**: RepeatedStratifiedKFold (5 folds × 4 repeats = 20 runs)
- **Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Statistical Reporting**: Mean ± Standard Deviation

## 🗂️ Project Structure

```
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── .gitignore                    # Git ignore rules
├── config/
│   └── config.yaml               # Configuration parameters
├── data/
│   └── .gitkeep                  # Place aclImdb dataset here
├── notebooks/
│   ├── 01_data_exploration.ipynb        # Data analysis
│   ├── 02_traditional_embeddings.ipynb  # TF-IDF & Word2Vec
│   ├── 03_bert_embeddings.ipynb         # BERT experiments (Colab)
│   └── 04_results_analysis.ipynb        # Results visualization
├── src/
│   ├── data/
│   │   └── data_loader.py        # IMDB dataset loader
│   ├── embeddings/
│   │   ├── tfidf_embeddings.py   # TF-IDF implementation
│   │   ├── word2vec_embeddings.py # Word2Vec implementation
│   │   └── bert_embeddings.py    # BERT feature extraction
│   ├── models/
│   │   ├── logistic_regression.py
│   │   ├── adaboost.py
│   │   ├── random_forest.py
│   │   └── lstm_model.py         # TensorFlow/Keras LSTM
│   ├── evaluation/
│   │   └── metrics.py            # Evaluation utilities
│   └── utils/
│       └── helpers.py            # Helper functions
├── models/
│   └── saved/                    # Saved model weights
├── results/
│   ├── figures/                  # Plots and visualizations
│   └── tables/                   # Results tables (CSV)
├── reports/
│   └── report_mn.md              # Comprehensive report (Mongolian)
└── scripts/
    ├── train_traditional.py      # Train with TF-IDF & Word2Vec
    ├── train_bert_colab.py       # Train with BERT (for Colab)
    └── run_experiments.py        # Run all experiments

```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip or conda package manager
- (Optional) NVIDIA GPU with CUDA for BERT experiments

### Installation

1. Clone the repository:
```bash
git clone https://github.com/b211910027must/Embedding_models_with_Classification.git
cd Embedding_models_with_Classification
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the IMDB dataset:
   - Download from [Stanford AI Lab](https://ai.stanford.edu/~amaas/data/sentiment/)
   - Extract to `data/aclImdb/`
   - Expected structure:
     ```
     data/aclImdb/
     ├── train/
     │   ├── pos/
     │   └── neg/
     └── test/
         ├── pos/
         └── neg/
     ```

### Quick Start

**Run all experiments:**
```bash
python scripts/run_experiments.py
```

**Train with traditional methods only:**
```bash
python scripts/train_traditional.py
```

**Train with BERT (requires GPU):**
```bash
python scripts/train_bert_colab.py --dataset-path data/aclImdb
```

**Test with small sample:**
```bash
python scripts/run_experiments.py --max-samples 100
```

## 📊 Usage Examples

### Using Data Loader

```python
from src.data import IMDBDataLoader

loader = IMDBDataLoader("data/aclImdb")
(train_texts, train_labels), (test_texts, test_labels) = loader.load_all()
```

### Using TF-IDF Embeddings

```python
from src.embeddings import TFIDFEmbedding

tfidf = TFIDFEmbedding(ngram_range=(1, 2))  # Bigram
X_train = tfidf.fit_transform(train_texts)
X_test = tfidf.transform(test_texts)
```

### Using Word2Vec Embeddings

```python
from src.embeddings import Word2VecEmbedding

w2v = Word2VecEmbedding(vector_size=300, sg=1)  # Skip-gram
X_train = w2v.fit_transform(train_texts)
X_test = w2v.transform(test_texts)
```

### Using BERT Embeddings

```python
from src.embeddings import BERTEmbedding

bert = BERTEmbedding(model_name="bert-base-uncased")
X_train = bert.transform(train_texts)
X_test = bert.transform(test_texts)
```

### Training a Classifier

```python
from src.models import LogisticRegressionClassifier
from src.evaluation import repeated_stratified_cv

model = LogisticRegressionClassifier()
cv_results = repeated_stratified_cv(model, X, y, n_splits=5, n_repeats=4)
```

## 🔬 Experiments

### Configuration

Edit `config/config.yaml` to customize:
- Dataset paths
- Embedding parameters (vocabulary size, vector dimensions, etc.)
- Model hyperparameters
- Cross-validation settings
- Output directories

### Running on Google Colab

For BERT experiments with GPU:

1. Upload the project to Google Drive
2. Open `notebooks/03_bert_embeddings.ipynb` in Colab
3. Mount Google Drive
4. Install requirements: `!pip install -r requirements.txt`
5. Run experiments

Alternatively, use the script:
```bash
!python scripts/train_bert_colab.py --dataset-path /content/aclImdb --save-embeddings
```

## 📈 Results

Results are saved to:
- **Tables**: `results/tables/*.csv` - Comparison tables with metrics
- **Figures**: `results/figures/*.png` - Visualizations
- **Detailed**: `results/tables/*_detailed.json` - Full cross-validation results

### Sample Results Structure

```
Model                                    Accuracy          F1              ROC-AUC
TF-IDF_bigram_Logistic Regression       0.8750 ± 0.0084   0.8755 ± 0.0086 0.9421 ± 0.0056
BERT_bert-base_Logistic Regression      0.8923 ± 0.0071   0.8926 ± 0.0073 0.9567 ± 0.0048
Word2Vec_skipgram_Random Forest         0.8512 ± 0.0103   0.8516 ± 0.0106 0.9234 ± 0.0072
```

## 📖 Documentation

- **Report (Mongolian)**: `reports/report_mn.md`
  - Mathematical foundations of embedding methods
  - Detailed explanation of classification models
  - Experimental setup and parameters
  - Comprehensive results analysis
  - Conclusions and recommendations

## 🛠️ Development

### Code Style

The project follows:
- PEP 8 style guidelines
- Type hints for function signatures
- Comprehensive docstrings
- Modular and reusable code

### Testing

To test with a small dataset:
```bash
python scripts/run_experiments.py --max-samples 100
```

## 📝 Citation

If you use this project in your research, please cite:

```bibtex
@misc{imdb_embeddings_classification,
  title={IMDB Text Classification with Embeddings},
  author={Your Name},
  year={2024},
  url={https://github.com/b211910027must/Embedding_models_with_Classification}
}
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- IMDB dataset by Andrew Maas et al.
- Hugging Face for transformer models
- scikit-learn, gensim, and TensorFlow communities

## 📞 Contact

For questions or feedback, please open an issue on GitHub.

---

**Note**: This project is for educational and research purposes. BERT experiments require significant computational resources (GPU recommended).