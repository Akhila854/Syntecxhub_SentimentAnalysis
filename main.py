"""
main.py
-------
CLI entry point for the Sentiment Analysis Tool.

Usage:
    python main.py --train                    # train on IMDB dataset
    python main.py --predict                  # interactive prediction CLI
    python main.py --predict --text "..."     # single text prediction
    python main.py --train --data path/to/data.csv  # custom dataset
"""

import sys
import os
import argparse
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.preprocessor import clean_text

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'sentiment_model.joblib')
LOG_PATH = os.path.join(os.path.dirname(__file__), 'conversation_log.txt')
DEFAULT_DATA = os.path.join(os.path.dirname(__file__), 'data', 'IMDB Dataset.csv')


def print_banner():
    print("\n" + "=" * 55)
    print("   SENTIMENT ANALYSIS TOOL")
    print("   Syntecxhub AI Internship | Week 2, Project 2")
    print("=" * 55)


def load_model():
    if not os.path.exists(MODEL_PATH):
        print("\n  Model not found. Run training first:")
        print("  python main.py --train")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def predict_sentiment(pipeline, text: str) -> dict:
    """Predict sentiment for a single text input."""
    cleaned = clean_text(text)
    label = pipeline.predict([cleaned])[0]
    proba = pipeline.predict_proba([cleaned])[0]
    confidence = max(proba) * 100

    return {
        'text': text,
        'cleaned': cleaned,
        'sentiment': 'POSITIVE' if label == 1 else 'NEGATIVE',
        'confidence': confidence,
        'positive_prob': proba[1] * 100,
        'negative_prob': proba[0] * 100,
    }


def format_result(result: dict) -> str:
    sentiment = result['sentiment']
    emoji = '😊' if sentiment == 'POSITIVE' else '😞'
    conf = result['confidence']

    lines = [
        f"\n  {emoji} Sentiment   : {sentiment}",
        f"  Confidence  : {conf:.1f}%",
        f"  Positive    : {result['positive_prob']:.1f}%",
        f"  Negative    : {result['negative_prob']:.1f}%",
    ]
    return '\n'.join(lines)


def log_conversation(text: str, result: dict):
    """Append prediction to conversation log file."""
    with open(LOG_PATH, 'a', encoding='utf-8') as f:
        f.write(f"Input     : {text}\n")
        f.write(f"Sentiment : {result['sentiment']}\n")
        f.write(f"Confidence: {result['confidence']:.1f}%\n")
        f.write("-" * 40 + "\n")


def run_interactive_cli(pipeline):
    """Interactive prediction loop."""
    print("\n  Type any text to get sentiment prediction.")
    print("  Type 'quit' or 'exit' to stop.")
    print(f"  Conversation log saved to: {LOG_PATH}\n")

    session_count = 0

    while True:
        try:
            text = input("  Text > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Exiting.")
            break

        if not text:
            continue

        if text.lower() in ('quit', 'exit', 'q'):
            print(f"\n  Session ended. {session_count} predictions made.")
            print(f"  Log saved to: {LOG_PATH}")
            break

        result = predict_sentiment(pipeline, text)
        print(format_result(result))
        log_conversation(text, result)
        session_count += 1
        print()


def main():
    print_banner()

    parser = argparse.ArgumentParser(description='Sentiment Analysis Tool')
    parser.add_argument('--train', action='store_true',
                        help='Train model on IMDB dataset')
    parser.add_argument('--predict', action='store_true',
                        help='Run interactive prediction CLI')
    parser.add_argument('--text', type=str, default=None,
                        help='Single text to predict (use with --predict)')
    parser.add_argument('--data', type=str, default=DEFAULT_DATA,
                        help='Path to training CSV (default: data/IMDB Dataset.csv)')
    args = parser.parse_args()

    if args.train:
        print(f"\n  Starting training pipeline...")
        from src.train import train
        train(args.data, models_dir=os.path.join(os.path.dirname(__file__), 'models'))

    elif args.predict:
        pipeline = load_model()
        print(f"\n  Model loaded successfully.")

        if args.text:
            result = predict_sentiment(pipeline, args.text)
            print(format_result(result))
            log_conversation(args.text, result)
        else:
            run_interactive_cli(pipeline)

    else:
        # Default: if model exists, go to predict; otherwise prompt to train
        if os.path.exists(MODEL_PATH):
            pipeline = load_model()
            print(f"\n  Model loaded successfully.")
            run_interactive_cli(pipeline)
        else:
            print("\n  No model found. Training first...")
            from src.train import train
            train(args.data, models_dir=os.path.join(os.path.dirname(__file__), 'models'))
            print("\n  Training complete. Starting prediction CLI...")
            pipeline = load_model()
            run_interactive_cli(pipeline)


if __name__ == '__main__':
    main()
