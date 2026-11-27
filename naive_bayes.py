"""Scikit-learn Naive Bayes."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import SelectPercentile, chi2
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import Pipeline

from preprocess import (
    LABEL_INV,
    MUSIC_COL,
    MUSIC_GENRES,
    SEASON_COL,
    SEASONS,
    VENUE_COL,
    VENUES,
    _multihot,
    get_text_columns,
)

PARAMS_DIR = Path(__file__).resolve().parent / "params"
MODEL_FILENAME = "nb_model.joblib"

CHECKBOX_QUESTIONS = (
    ("venue", VENUE_COL, VENUES),
    ("season", SEASON_COL, SEASONS),
    ("music", MUSIC_COL, MUSIC_GENRES),
)
BINARY_COLUMNS = [
    f"{prefix}_{option}"
    for prefix, _, options in CHECKBOX_QUESTIONS
    for option in options
]
TEXT_COLUMN = "_text_all"


def make_input(df):
    """Combine the 4 text responses and reuse checkbox encoding."""
    # The NB models use only these structured features. Their encoding needs
    # no imputation statistics, so it also works for a single survey response.
    binary = pd.concat(
        [
            _multihot(df[column], options).add_prefix(f"{prefix}_")
            for prefix, column, options in CHECKBOX_QUESTIONS
        ],
        axis=1,
    )
    text = get_text_columns(df).astype(str)
    binary[TEXT_COLUMN] = (
        text["food"] + " " + text["color"] + " " + text["song"] + " " + text["feeling"]
    )
    return binary


def build_pipeline():
    """Fit the text vocabulary and chi-squared selector inside each CV fold."""
    return Pipeline([
        ("features", ColumnTransformer([
            ("text", CountVectorizer(binary=True), TEXT_COLUMN),
            ("binary", "passthrough", BINARY_COLUMNS),
        ])),
        ("select", SelectPercentile(chi2, percentile=100)),
        ("clf", BernoulliNB(binarize=None)),
    ])


def predict_all(filename, model_path=PARAMS_DIR / MODEL_FILENAME):
    """Return sport names in CSV row order using a saved local model."""
    model = joblib.load(model_path)
    predictions = model.predict(make_input(pd.read_csv(filename)))
    return [LABEL_INV[label] for label in predictions]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename", type=Path, help="CSV of survey responses")
    parser.add_argument("--model", type=Path, default=PARAMS_DIR / MODEL_FILENAME)
    args = parser.parse_args()
    for label in predict_all(args.filename, args.model):
        print(label)
