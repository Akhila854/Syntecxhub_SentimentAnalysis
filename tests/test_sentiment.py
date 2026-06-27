"""
test_sentiment.py
-----------------
Unit tests for the Sentiment Analysis Tool.
"""

import sys
import os
import pytest
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessor import clean_text, preprocess_series
from src.train import build_pipeline


# ── Preprocessor tests ──────────────────────────────────────

def test_clean_removes_html():
    result = clean_text("<br />This is great!</b>")
    assert '<' not in result and '>' not in result

def test_clean_removes_urls():
    result = clean_text("Visit http://example.com for more info")
    assert 'http' not in result

def test_clean_removes_special_chars():
    result = clean_text("Hello!!! This is... amazing???")
    assert '!' not in result and '?' not in result

def test_clean_lowercases():
    result = clean_text("HELLO WORLD")
    assert result == result.lower()

def test_clean_keeps_negation():
    result = clean_text("This is not good at all")
    assert 'not' in result

def test_clean_empty_string():
    result = clean_text("")
    assert result == ""

def test_clean_non_string():
    result = clean_text(None)
    assert result == ""

def test_preprocess_series():
    texts = ["This is great!", "This is <b>terrible</b>", None]
    results = preprocess_series(texts)
    assert len(results) == 3
    assert isinstance(results[0], str)
    assert results[2] == ""


# ── Pipeline tests ───────────────────────────────────────────

def test_logistic_regression_pipeline_builds():
    pipeline = build_pipeline('logistic_regression')
    assert pipeline is not None

def test_naive_bayes_pipeline_builds():
    pipeline = build_pipeline('naive_bayes')
    assert pipeline is not None

def test_invalid_classifier_raises():
    with pytest.raises(ValueError):
        build_pipeline('random_forest_that_doesnt_exist')

def test_pipeline_trains_and_predicts():
    """Train on tiny dataset and verify predictions are valid labels."""
    pipeline = build_pipeline('logistic_regression')
    X_train = [
        "This movie was absolutely wonderful and amazing",
        "I loved every minute of this film great acting",
        "Fantastic story brilliant performances loved it",
        "Terrible movie awful waste of time horrible",
        "I hated this film boring and disappointing bad",
        "Worst movie ever dreadful acting terrible plot",
    ]
    y_train = [1, 1, 1, 0, 0, 0]
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(["great wonderful excellent"])
    assert predictions[0] in [0, 1]

def test_pipeline_predict_proba():
    """Probabilities must sum to 1."""
    pipeline = build_pipeline('logistic_regression')
    X = ["good great wonderful", "bad terrible awful",
         "okay decent average", "love this amazing", "hate this boring"]
    y = [1, 0, 1, 1, 0]
    pipeline.fit(X, y)

    proba = pipeline.predict_proba(["this is wonderful"])
    assert abs(sum(proba[0]) - 1.0) < 1e-6
