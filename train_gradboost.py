"""Train and evaluate one plain gradient boosting model (scikit-learn).

Run from the project root:
    python train_gradboost.py

This is the same experiment as train_catboost.py, with CatBoost swapped for
scikit-learn's GradientBoostingClassifier, so the two can be compared directly.

HOW IT DIFFERS FROM CATBOOST
    Both build many small decision trees one after another, each fixing the
    mistakes of the ones before. sklearn's trees are ordinary decision trees
    (each node picks its own best question), whereas CatBoost's are
    "symmetric" (every node on a level asks the same question). Ordinary
    trees are more flexible but can overfit more easily on small datasets.

WHAT THIS SCRIPT DOES
    1. Loads the survey data with the same feature code as the other scripts.
    2. Holds out 20% of students as a test set -- the same students that
       train.py and train_catboost.py use.
    3. Estimates accuracy with 5-fold cross-validation on the other 80%.
    4. Trains a final model on all of that 80% and scores it once on the test
       set.
    5. Prints which features the model relied on most.
"""

import json
import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss)
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from preprocess import LABEL_INV, load_data, split_by_student
from train_catboost import SEPARATE_TEXT, TEXT_FIELDS, TFIDF_MIN_DF, make_input

# ---------------------------------------------------------------- settings
SEED = 42        # same seed as train.py -> same test students
TEST_FRAC = 0.2  # same test fraction as train.py
N_FOLDS = 5      # number of cross-validation folds

# One fixed configuration, in the range train.py's random search explores.
GBDT_PARAMS = {
    # Number of trees to build.
    "n_estimators": 200,
    # How much each new tree is allowed to change the prediction.
    "learning_rate": 0.1,
    # Depth of each tree. Unlike CatBoost, sklearn's trees are not symmetric,
    # so depth 3 already allows quite specific rules.
    "max_depth": 3,
    # Fraction of rows each tree is trained on (< 1 = "stochastic" boosting,
    # which adds variety between trees and reduces overfitting).
    "subsample": 0.8,
    # Fraction of features each split may look at.
    "max_features": 0.6,
    # Fix the randomness so every run gives the same result.
    "random_state": SEED,
}


def build_pipeline(struct_cols, params=GBDT_PARAMS,
                   separate_text=SEPARATE_TEXT):
    """Feature preprocessing + gradient boosting, as one sklearn Pipeline.

    The features are built exactly as in train_catboost.build_pipeline, so
    any difference in scores comes from the model, not the features.
    """
    if separate_text:
        text_steps = [(field, TfidfVectorizer(min_df=TFIDF_MIN_DF), f"_{field}")
                      for field in TEXT_FIELDS]
    else:
        text_steps = [("text", TfidfVectorizer(min_df=TFIDF_MIN_DF), "_text_all")]

    features = ColumnTransformer(
        [("struct", "passthrough", struct_cols), *text_steps],
        sparse_threshold=0.0,
    )
    return Pipeline([
        ("features", features),
        ("clf", GradientBoostingClassifier(**params)),
    ])


# -------------------------------------------------------------------- main
def main():
    print("Loading data...")
    df, X_struct, X_text, y, ids = load_data()
    struct_cols = list(X_struct.columns)
    X_all = make_input(X_struct, X_text)

    # ---- 1. split off the test set (whole students, never seen in training)
    dev_mask, test_mask = split_by_student(ids, val_frac=TEST_FRAC, seed=SEED)
    X_dev = X_all[dev_mask].reset_index(drop=True)
    X_test = X_all[test_mask].reset_index(drop=True)
    y_dev, y_test = y[dev_mask], y[test_mask]
    groups_dev = ids[dev_mask].values
    print(f"Development: {len(X_dev)} rows ({len(set(groups_dev))} students)   "
          f"Test: {len(X_test)} rows")

    # ---- 2. cross-validation on the development set (grouped by student)
    print(f"\nRunning {N_FOLDS}-fold grouped cross-validation...")
    cv_scores = cross_validate(
        build_pipeline(struct_cols), X_dev, y_dev,
        groups=groups_dev,
        cv=GroupKFold(n_splits=N_FOLDS),
        scoring=["accuracy", "f1_macro", "neg_log_loss"],
        return_train_score=True,
        n_jobs=-1,  # sklearn's boosting is single-threaded, so run folds in parallel
    )
    cv_acc = cv_scores["test_accuracy"]
    cv_f1 = cv_scores["test_f1_macro"]
    cv_ll = -cv_scores["test_neg_log_loss"]
    train_acc = cv_scores["train_accuracy"]
    print(f"  CV accuracy : {cv_acc.mean():.4f} (+/- {cv_acc.std():.4f})")
    print(f"  CV macro-F1 : {cv_f1.mean():.4f}")
    print(f"  CV log loss : {cv_ll.mean():.4f}")
    print(f"  Train accuracy (on the training folds): {train_acc.mean():.4f}")

    # ---- 3. final model: train on all development data, test once
    print("\nTraining final model on all development data...")
    model = build_pipeline(struct_cols)
    model.fit(X_dev, y_dev)

    proba = model.predict_proba(X_test)
    pred = proba.argmax(axis=1)
    labels = [LABEL_INV[i] for i in range(3)]
    test_acc = accuracy_score(y_test, pred)
    test_f1 = f1_score(y_test, pred, average="macro")
    test_ll = log_loss(y_test, proba, labels=[0, 1, 2])
    cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])

    print("\n=== TEST SET ===")
    print(f"Accuracy : {test_acc:.4f}\nMacro-F1 : {test_f1:.4f}\n"
          f"Log loss : {test_ll:.4f}")
    print("\nPer-class report:")
    print(classification_report(y_test, pred, target_names=labels, digits=3))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(cm, index=labels, columns=labels))

    # ---- 4. which features did the trees use most?
    # sklearn's importances sum to 1; scale to 100 to match CatBoost's output.
    feature_names = model.named_steps["features"].get_feature_names_out()
    importances = model.named_steps["clf"].feature_importances_ * 100
    top = (pd.Series(importances, index=feature_names)
           .sort_values(ascending=False).head(15))
    top.index = [name.removeprefix("struct__") for name in top.index]
    print("\nTop 15 features by importance:")
    print(top.to_string(float_format=lambda v: f"{v:.2f}"))

    # ---- 5. save the numbers so they can be compared with other models
    os.makedirs("params", exist_ok=True)
    with open("params/gbdt_results.json", "w") as f:
        json.dump({
            "model": "gradient_boosting",
            "hyperparameters": GBDT_PARAMS,
            "tfidf_min_df": TFIDF_MIN_DF,
            "separate_text": SEPARATE_TEXT,
            "cv_acc": float(cv_acc.mean()),
            "cv_f1": float(cv_f1.mean()),
            "cv_log_loss": float(cv_ll.mean()),
            "test_accuracy": test_acc,
            "test_macro_f1": test_f1,
            "test_log_loss": test_ll,
            "labels": labels,
            "confusion_matrix": cm.tolist(),
        }, f, indent=2)
    print("\nSaved results to params/gbdt_results.json")

    # Use a distinct name so train.py's tuned "GBDT" row is left alone.
    table_path = "params/results.csv"
    row_name = "Gradient Boosting (sklearn)"
    row = {"model": row_name, "cv_acc": float(cv_acc.mean()),
           "test_acc": test_acc, "test_f1": test_f1}
    table = (pd.read_csv(table_path) if os.path.exists(table_path)
             else pd.DataFrame(columns=list(row)))
    table = table[table["model"] != row_name]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.to_csv(table_path, index=False)
    print(f"Updated the '{row_name}' row in {table_path}")


if __name__ == "__main__":
    main()
