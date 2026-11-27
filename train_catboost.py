"""Train and evaluate one simple CatBoost (gradient boosting) model.

Run from the project root:
    python train_catboost.py

WHAT GRADIENT BOOSTING IS
    Gradient boosting builds many small decision trees one after another.
    Each new tree is trained to fix the mistakes that the trees before it
    still make. The final prediction adds up the (small) votes of all trees.
    CatBoost is one popular library for this. Its trees are "symmetric"
    (every node on the same level asks the same question), which makes them
    fast and less prone to overfitting on small datasets like ours.

WHAT THIS SCRIPT DOES
    1. Loads the survey data with the same feature code as the other scripts.
    2. Holds out 20% of students as a test set -- the same students that
       train.py uses, so the test numbers can be compared to results.csv.
    3. Estimates accuracy with 5-fold cross-validation on the other 80%.
    4. Trains a final model on all of that 80% and scores it once on the test
       set.
    5. Prints which features the model relied on most.

    There is no hyperparameter search here: it uses one fixed, sensible
    configuration (see CATBOOST_PARAMS) so the code stays easy to follow.
"""

import json
import os

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss)
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.pipeline import Pipeline

# load_data reads the CSV and builds the numeric features; split_by_student
# makes a train/test split that keeps each student's 3 rows together.
from preprocess import LABEL_INV, load_data, split_by_student

# ---------------------------------------------------------------- settings
SEED = 42        # same seed as train.py -> same test students
TEST_FRAC = 0.2  # same test fraction as train.py
N_FOLDS = 5      # number of cross-validation folds
TFIDF_MIN_DF = 3 # ignore words used in fewer than 3 responses (tuned)
# True  = one TF-IDF vectorizer per text answer, so "orange" as a colour and
#         "orange" in a food answer become different features.
# False = glue all four answers into one string with one vectorizer.
SEPARATE_TEXT = True
TEXT_FIELDS = ["food", "color", "song", "feeling"]

# CatBoost configuration. The tuned values come from the randomized search in
# search_catboost.py (best of 40 by validation log loss; see
# params/catboost_search_best.json). Each setting is explained below.
CATBOOST_PARAMS = {
    # Number of trees to build. More trees = more chances to fix mistakes,
    # but also more risk of memorising the training data.
    "iterations": 352,
    # How much each new tree is allowed to change the prediction. Small
    # values learn slowly but generalise better.
    "learning_rate": 0.1193,
    # Depth of each tree. Depth 5 = up to 2^5 = 32 leaves per tree.
    # Shallower trees are simpler and overfit less.
    "depth": 5,
    # L2 regularization on the leaf values: larger = smoother, more
    # cautious predictions. CatBoost's default is 3.
    "l2_leaf_reg": 3,
    # Fraction of features each split may look at (1 = all of them).
    # Looking at a random subset adds variety between trees.
    "rsm": 0.6139,
    # Random noise added to split scores (default 1). More noise makes it
    # harder to memorise the training data.
    "random_strength": 2.4281,
    # How unevenly rows are weighted per tree (0 = all equal, default 1).
    "bagging_temperature": 0.2029,
    # "MultiClass" = softmax cross-entropy loss, for our 3 sports.
    "loss_function": "MultiClass",
    # Fix the randomness so every run gives the same result.
    "random_seed": SEED,
    # 0 = don't print a line for every tree while training.
    "verbose": 0,
    # Use all CPU cores.
    "thread_count": -1,
}


# ----------------------------------------------------------------- features
def make_input(X_struct, X_text):
    """Put the structured features and the text answers in one table.

    Each text answer gets its own column (_food, _color, _song, _feeling),
    plus _text_all, which glues all four into one string the way train.py
    does. build_pipeline uses one or the other depending on SEPARATE_TEXT.
    """
    df = X_struct.copy()
    for field in TEXT_FIELDS:
        df[f"_{field}"] = X_text[field]
    df["_text_all"] = (X_text["food"] + " " + X_text["color"] + " " +
                       X_text["song"] + " " + X_text["feeling"])
    return df


def build_pipeline(struct_cols, params=CATBOOST_PARAMS,
                   separate_text=SEPARATE_TEXT):
    """Feature preprocessing + CatBoost, chained into one sklearn Pipeline.

    Using a Pipeline matters for cross-validation: the TF-IDF vocabulary is
    re-learned from the training folds only, so no information about the
    validation fold leaks into training.

    `params` defaults to CATBOOST_PARAMS; pass a different dict to try other
    settings (sweep.py does this). `separate_text` overrides SEPARATE_TEXT.
    """
    # Text becomes one column per word, holding its TF-IDF weight: high when
    # a word is frequent in this response but rare overall.
    if separate_text:
        # One vectorizer per answer, each with its own vocabulary. The step
        # names ("food", "color", ...) become prefixes of the feature names,
        # e.g. "color__orange" vs "food__orange".
        text_steps = [(field, TfidfVectorizer(min_df=TFIDF_MIN_DF), f"_{field}")
                      for field in TEXT_FIELDS]
    else:
        text_steps = [("text", TfidfVectorizer(min_df=TFIDF_MIN_DF), "_text_all")]

    features = ColumnTransformer(
        [
            # Structured columns go in unchanged. Trees split on thresholds
            # ("is price > 100?"), so unlike logistic regression or neural
            # nets they don't need the features to be scaled.
            ("struct", "passthrough", struct_cols),
            *text_steps,
        ],
        # Return a normal (dense) numpy array instead of a sparse matrix;
        # the data is small, so this is simple and fast enough.
        sparse_threshold=0.0,
    )
    return Pipeline([
        ("features", features),
        ("clf", CatBoostClassifier(**params)),
    ])


# -------------------------------------------------------------------- main
def main():
    print("Loading data...")
    # X_struct: 26 numeric features, X_text: the 4 text answers,
    # y: labels 0/1/2, ids: student id for every row.
    df, X_struct, X_text, y, ids = load_data()
    struct_cols = list(X_struct.columns)
    X_all = make_input(X_struct, X_text)

    # ---- 1. split off the test set (whole students, never seen in training)
    dev_mask, test_mask = split_by_student(ids, val_frac=TEST_FRAC, seed=SEED)
    X_dev = X_all[dev_mask].reset_index(drop=True)
    X_test = X_all[test_mask].reset_index(drop=True)
    y_dev, y_test = y[dev_mask], y[test_mask]
    groups_dev = ids[dev_mask].values  # student id per development row
    print(f"Development: {len(X_dev)} rows ({len(set(groups_dev))} students)   "
          f"Test: {len(X_test)} rows")

    # ---- 2. cross-validation on the development set
    # GroupKFold splits by student id, so one person's three answers are
    # never split between the training and validation folds. Without this
    # the model could recognise a person's writing style and look better
    # than it really is.
    print(f"\nRunning {N_FOLDS}-fold grouped cross-validation...")
    cv_scores = cross_validate(
        build_pipeline(struct_cols), X_dev, y_dev,
        groups=groups_dev,
        cv=GroupKFold(n_splits=N_FOLDS),
        scoring=["accuracy", "f1_macro", "neg_log_loss"],
        return_train_score=True,  # also score the training folds
    )
    cv_acc = cv_scores["test_accuracy"]
    cv_f1 = cv_scores["test_f1_macro"]
    cv_ll = -cv_scores["test_neg_log_loss"]  # sklearn reports it negated
    train_acc = cv_scores["train_accuracy"]
    print(f"  CV accuracy : {cv_acc.mean():.4f} (+/- {cv_acc.std():.4f})")
    print(f"  CV macro-F1 : {cv_f1.mean():.4f}")
    print(f"  CV log loss : {cv_ll.mean():.4f}")
    # A big gap between training and CV accuracy means the model is
    # memorising the training data (overfitting).
    print(f"  Train accuracy (on the training folds): {train_acc.mean():.4f}")

    # ---- 3. final model: train on all development data, test once
    print("\nTraining final model on all development data...")
    model = build_pipeline(struct_cols)
    model.fit(X_dev, y_dev)

    proba = model.predict_proba(X_test)  # probability of each sport per row
    pred = proba.argmax(axis=1)           # pick the most likely sport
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
    # CatBoost scores each feature by how much it changed the predictions;
    # the scores add up to 100.
    feature_names = model.named_steps["features"].get_feature_names_out()
    importances = model.named_steps["clf"].get_feature_importance()
    top = (pd.Series(importances, index=feature_names)
           .sort_values(ascending=False).head(15))
    # Names look like "struct__price" or "color__orange". Drop "struct__" but
    # keep the text prefix so you can see which answer a word came from.
    top.index = [name.removeprefix("struct__") for name in top.index]
    print("\nTop 15 features by importance:")
    print(top.to_string(float_format=lambda v: f"{v:.2f}"))

    # ---- 5. save the numbers so they can be compared with other models
    os.makedirs("params", exist_ok=True)
    with open("params/catboost_results.json", "w") as f:
        json.dump({
            "model": "catboost",
            "hyperparameters": CATBOOST_PARAMS,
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
    print("\nSaved results to params/catboost_results.json")

    # Add (or replace) a CatBoost row in the shared comparison table, so it
    # sits next to the models from train.py.
    table_path = "params/results.csv"
    row = {"model": "CatBoost", "cv_acc": float(cv_acc.mean()),
           "test_acc": test_acc, "test_f1": test_f1}
    table = (pd.read_csv(table_path) if os.path.exists(table_path)
             else pd.DataFrame(columns=list(row)))
    table = table[table["model"] != "CatBoost"]  # drop the old row, if any
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.to_csv(table_path, index=False)
    print(f"Updated the CatBoost row in {table_path}")


if __name__ == "__main__":
    main()
