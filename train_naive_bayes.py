"""
Tune Naive Bayes

Run python train_naive_bayes.py
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB

from naive_bayes import MODEL_FILENAME, PARAMS_DIR, build_pipeline, make_input
from preprocess import DATA_FILE, LABEL_INV, get_labels, split_by_student

SEED = 42
TEST_FRAC = 0.2
N_FOLDS = 5

# Percentiles keep the feature selection grid valid as the vocabulary shrinks
# or grows with min_df, n-grams, stop words, and the training fold.
COMMON_GRID = {
    "features__text__min_df": [3, 5, 10, 20],
    "features__text__ngram_range": [(1, 1), (1, 2)],
    "features__text__stop_words": [None, "english"],
    "select__percentile": [100, 75, 50, 25],
    "clf__alpha": [0.01, 0.1, 0.5, 1.0, 3.0, 10.0],
}
VARIANTS = [
    (BernoulliNB(binarize=None), True),
    (MultinomialNB(), False),
    (ComplementNB(), False),
]


def summarize_candidate(results, index):
    """Record the CV metrics and settings for one grid-search candidate."""
    params = results["params"][index]
    return {
        "model": type(params["clf"]).__name__,
        "params": {name: value for name, value in params.items() if name != "clf"},
        "cv_accuracy": float(results["mean_test_accuracy"][index]),
        "cv_accuracy_std": float(results["std_test_accuracy"][index]),
        "cv_macro_f1": float(results["mean_test_macro_f1"][index]),
        "cv_macro_f1_std": float(results["std_test_macro_f1"][index]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parent / DATA_FILE
    )
    parser.add_argument("--output-dir", type=Path, default=PARAMS_DIR)
    parser.add_argument("--jobs", type=int, default=1, help="GridSearchCV workers")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    y = get_labels(df)
    ids = df["id"]
    if pd.isna(y).any() or ids.isna().any():
        raise ValueError("Training rows must have known sport labels and student IDs.")

    dev, test = split_by_student(ids, val_frac=TEST_FRAC, seed=SEED)
    print(f"Development: {dev.sum()} rows from {ids[dev].nunique()} students")
    print(f"Test: {test.sum()} rows from {ids[test].nunique()} students", flush=True)

    search = GridSearchCV(
        build_pipeline(),
        [
            {**COMMON_GRID, "clf": [classifier], "features__text__binary": [binary]}
            for classifier, binary in VARIANTS
        ],
        scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
        refit="accuracy",
        cv=GroupKFold(n_splits=N_FOLDS),
        n_jobs=args.jobs,
        error_score="raise",
    )
    search.fit(make_input(df.loc[dev]), y[dev], groups=ids[dev])

    results = search.cv_results_
    best_by_variant = []
    for classifier, _ in VARIANTS:
        indices = [
            index for index, candidate in enumerate(results["param_clf"])
            if type(candidate) is type(classifier)
        ]
        best_index = max(indices, key=lambda index: results["mean_test_accuracy"][index])
        summary = summarize_candidate(results, best_index)
        best_by_variant.append(summary)
        print(
            f"{summary['model']}: CV accuracy {summary['cv_accuracy']:.4f}, "
            f"CV macro F1 {summary['cv_macro_f1']:.4f}"
        )

    winner = summarize_candidate(results, search.best_index_)
    print(f"Selected {winner['model']} with {winner['params']}")
    classes = list(LABEL_INV)
    names = [LABEL_INV[label] for label in classes]
    y_test = y[test]
    predictions = search.predict(make_input(df.loc[test]))
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions, labels=classes)
    report = classification_report(
        y_test, predictions, labels=classes, target_names=names,
        output_dict=True, zero_division=0,
    )
    macro_f1 = report["macro avg"]["f1-score"]

    print(f"Test accuracy {accuracy:.4f}, test macro F1 {macro_f1:.4f}")
    print("Confusion matrix (rows are actual labels, columns are predicted labels)")
    print(pd.DataFrame(matrix, index=names, columns=names).to_string())

    metrics = {
        "split": {
            "seed": SEED,
            "test_fraction": TEST_FRAC,
            "cv_folds": N_FOLDS,
            "development_students": int(ids[dev].nunique()),
            "test_students": int(ids[test].nunique()),
            "development_rows": int(dev.sum()),
            "test_rows": int(test.sum()),
        },
        "candidates_evaluated": len(results["params"]),
        "validation": best_by_variant,
        "selected": winner,
        "test": {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "labels": names,
            "confusion_matrix": matrix.tolist(),
            "classification_report": report,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / MODEL_FILENAME
    results_path = args.output_dir / "nb_results.json"
    joblib.dump(search.best_estimator_, model_path)
    results_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {model_path} and {results_path}")


if __name__ == "__main__":
    main()
