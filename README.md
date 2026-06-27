# Sentiment Analysis Tool

A Python NLP tool that classifies text as **Positive** or **Negative** using classical ML — TF-IDF features with Logistic Regression and Naive Bayes classifiers.

Built as part of the **Syntecxhub AI Internship Program – Week 2, Project 2**.

---

## What It Does

- Loads and preprocesses labeled text data (IMDB movie reviews)
- Cleans text: removes HTML, URLs, special characters, stopwords (keeps negation words)
- Converts text to TF-IDF features (unigrams + bigrams, 20,000 features)
- Trains and compares two classifiers: Logistic Regression vs Naive Bayes
- Evaluates with accuracy, F1 score, classification report, and confusion matrix
- Saves the best model to disk
- Interactive CLI: type any text, get sentiment + confidence score
- Logs all predictions to a conversation log file

---

## Pipeline

```
Raw Text → Clean & Tokenize → TF-IDF Vectorizer → Classifier → Sentiment + Confidence
```

**Why TF-IDF over CountVectorizer?**
TF-IDF penalizes words that appear in almost every document (like "the", "is") — giving more weight to words that are actually distinctive for sentiment. Combined with sublinear TF scaling (log(1+tf)), it handles high-frequency words better.

**Why keep negation words?**
Removing "not" would make "not good" and "good" look identical to the model — completely opposite sentiments. Negation words are excluded from the stopword list.

---

## Project Structure

```
Syntecxhub_SentimentAnalysis/
├── main.py                      # CLI entry point
├── src/
│   ├── preprocessor.py          # Text cleaning pipeline
│   └── train.py                 # Training, evaluation, model saving
├── data/
│   └── IMDB Dataset.csv         # Place dataset here (download below)
├── models/
│   ├── sentiment_model.joblib   # Saved best model (generated after training)
│   └── confusion_matrix_*.png   # Confusion matrix plots
├── tests/
│   └── test_sentiment.py        # 13 unit tests
└── README.md
```

---

## Dataset

Download the IMDB Movie Reviews dataset from Kaggle:
**https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews**

Place the file at: `data/IMDB Dataset.csv`

The CSV must have two columns: `review` and `sentiment` (positive/negative).

---

## How to Run

```bash
# Install dependencies
pip install scikit-learn pandas nltk joblib matplotlib seaborn

# Step 1: Train the model
python main.py --train

# Step 2: Run interactive predictions
python main.py --predict

# Predict a single text directly
python main.py --predict --text "This movie was absolutely amazing!"

# Use a custom dataset
python main.py --train --data path/to/your/data.csv
```

**Run tests:**
```bash
pip install pytest
python -m pytest tests/ -v
```

---

## Sample Output

```
=======================================================
   SENTIMENT ANALYSIS TOOL
=======================================================

  Text > This movie was absolutely fantastic, loved every minute!

  😊 Sentiment   : POSITIVE
  Confidence  : 94.3%
  Positive    : 94.3%
  Negative    : 5.7%

  Text > Terrible acting, boring plot, complete waste of time.

  😞 Sentiment   : NEGATIVE
  Confidence  : 97.1%
  Positive    : 2.9%
  Negative    : 97.1%
```

---

## Model Comparison (typical results on IMDB 50K)

| Model               | Accuracy | F1 Score |
|---------------------|----------|----------|
| Logistic Regression | ~89-90%  | ~0.89    |
| Naive Bayes         | ~85-87%  | ~0.85    |

Logistic Regression wins — it handles feature interactions better than Naive Bayes's independence assumption.

---

## Tech Stack

- Python 3.x
- `scikit-learn` — TF-IDF, classifiers, evaluation
- `nltk` — tokenization, stopwords
- `pandas` — data loading
- `joblib` — model persistence
- `matplotlib` + `seaborn` — confusion matrix visualization
- `pytest` — 13 unit tests

---

*Part of Syntecxhub AI Internship Program – Week 2*
