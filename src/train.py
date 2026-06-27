"""
train.py
--------
Trains and evaluates two classifiers on IMDB sentiment data:
  1. Logistic Regression (primary — better accuracy)
  2. Naive Bayes (baseline — fast, interpretable)

Pipeline:
  TF-IDF Vectorizer → Classifier

Saves best model + vectorizer to /models/
Outputs accuracy, F1, confusion matrix, and classification report.
"""

import sys
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessor import preprocess_series


def load_data(data_path: str):
    """Load IMDB CSV dataset."""
    print(f"  Loading data from: {data_path}")
    df = pd.read_csv(data_path)

    # Standardize column names
    df.columns = [c.lower().strip() for c in df.columns]

    # Expect columns: 'review' and 'sentiment'
    if 'review' not in df.columns or 'sentiment' not in df.columns:
        raise ValueError(f"CSV must have 'review' and 'sentiment' columns. Found: {list(df.columns)}")

    # Encode labels: positive=1, negative=0
    df['label'] = (df['sentiment'].str.lower().str.strip() == 'positive').astype(int)

    print(f"  Total samples  : {len(df)}")
    print(f"  Positive       : {df['label'].sum()} ({df['label'].mean()*100:.1f}%)")
    print(f"  Negative       : {(1-df['label']).sum()} ({(1-df['label']).mean()*100:.1f}%)")

    return df


def preprocess_data(df):
    """Apply text cleaning to review column."""
    print("\n  Preprocessing text (cleaning, tokenizing, removing stopwords)...")
    df = df.copy()
    df['clean_review'] = preprocess_series(df['review'].tolist())
    return df


def build_pipeline(classifier_name: str):
    """Build a sklearn Pipeline: TF-IDF → Classifier."""
    tfidf = TfidfVectorizer(
        max_features=20000,
        ngram_range=(1, 2),      # unigrams + bigrams
        min_df=2,                 # ignore very rare terms
        sublinear_tf=True         # apply log(1+tf) scaling
    )

    if classifier_name == 'logistic_regression':
        clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    elif classifier_name == 'naive_bayes':
        clf = MultinomialNB(alpha=0.1)
    else:
        raise ValueError(f"Unknown classifier: {classifier_name}")

    return Pipeline([('tfidf', tfidf), ('clf', clf)])


def evaluate(pipeline, X_test, y_test, name: str):
    """Evaluate pipeline and print metrics."""
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"\n  {'='*50}")
    print(f"  {name} Results")
    print(f"  {'='*50}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

    return acc, f1, y_pred


def plot_confusion_matrix(y_test, y_pred, name: str, save_path: str):
    """Save confusion matrix plot."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'], ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(f'Confusion Matrix — {name}')
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"  Confusion matrix saved: {save_path}")


def train(data_path: str, models_dir: str = 'models'):
    """Full training pipeline."""
    os.makedirs(models_dir, exist_ok=True)

    # Load and preprocess
    df = load_data(data_path)
    df = preprocess_data(df)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_review'], df['label'],
        test_size=0.2, random_state=42, stratify=df['label']
    )
    print(f"\n  Train samples  : {len(X_train)}")
    print(f"  Test samples   : {len(X_test)}")

    results = {}

    for clf_name, display_name in [
        ('logistic_regression', 'Logistic Regression'),
        ('naive_bayes', 'Naive Bayes'),
    ]:
        print(f"\n  Training {display_name}...")
        pipeline = build_pipeline(clf_name)
        pipeline.fit(X_train, y_train)

        acc, f1, y_pred = evaluate(pipeline, X_test, y_test, display_name)
        results[clf_name] = {'pipeline': pipeline, 'acc': acc, 'f1': f1}

        # Confusion matrix
        cm_path = os.path.join(models_dir, f'confusion_matrix_{clf_name}.png')
        plot_confusion_matrix(y_test, y_pred, display_name, cm_path)

    # Save best model (highest F1)
    best_name = max(results, key=lambda k: results[k]['f1'])
    best_pipeline = results[best_name]['pipeline']

    model_path = os.path.join(models_dir, 'sentiment_model.joblib')
    joblib.dump(best_pipeline, model_path)
    print(f"\n  Best model     : {best_name} (F1={results[best_name]['f1']:.4f})")
    print(f"  Model saved    : {model_path}")

    # Comparison summary
    print(f"\n  {'='*50}")
    print(f"  MODEL COMPARISON SUMMARY")
    print(f"  {'='*50}")
    print(f"  {'Model':<25} {'Accuracy':>10} {'F1 Score':>10}")
    print(f"  {'-'*45}")
    for k, v in results.items():
        marker = " ← BEST" if k == best_name else ""
        print(f"  {k:<25} {v['acc']*100:>9.2f}% {v['f1']:>10.4f}{marker}")

    return best_pipeline


if __name__ == '__main__':
    data_path = sys.argv[1] if len(sys.argv) > 1 else 'data/IMDB Dataset.csv'
    train(data_path)
