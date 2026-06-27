"""
preprocessor.py
---------------
Text cleaning and preprocessing pipeline for sentiment analysis.

Steps:
1. Remove HTML tags (common in IMDB reviews)
2. Remove URLs
3. Remove special characters and digits
4. Lowercase
5. Tokenize
6. Remove stopwords
7. Rejoin as clean string
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize


def download_nltk_data():
    resources = ['punkt', 'stopwords', 'punkt_tab']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass

download_nltk_data()

STOPWORDS = set(stopwords.words('english'))

# Keep negation words — they flip sentiment
KEEP_WORDS = {'not', 'no', 'nor', 'never'}
STOPWORDS = STOPWORDS - KEEP_WORDS


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r'<[^>]+>', ' ', text)          # remove HTML
    text = re.sub(r'http\S+|www\.\S+', ' ', text) # remove URLs
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)      # keep letters only
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    return ' '.join(tokens)


def preprocess_series(texts):
    return [clean_text(t) for t in texts]
