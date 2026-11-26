"""Randomized hyperparameter search for CatBoost with grouped cross-validation.

Run from the project root:
    python search_catboost.py              # 40 random configurations
    python search_catboost.py --n-iter 10  # quicker, fewer configurations

WHAT RANDOMIZED SEARCH DOES
    Instead of trying every combination on a grid, it draws N random
    combinations from the ranges in SEARCH_SPACE and scores each with the
    same 5-fold grouped cross-validation used elsewhere. With several
    settings to tune, random draws cover the important ones better than a
    coarse grid for the same number of runs.

HOW THE BEST CONFIGURATION IS CHOSEN
    By mean validation log loss (lower is better). Log loss uses the
    predicted probabilities, so it separates configurations that tie on
    accuracy -- many do on ~700 rows. Accuracy and macro-F1 are recorded too.

OUTPUTS (params/)
    catboost_search_results.csv   one row per configuration, best first
    catboost_search_best.json     best settings + its CV and test scores
"""

import argparse
import json
import os
import time

import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             log_loss)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

from preprocess import LABEL_INV, load_data, split_by_student
from train_catboost import (CATBOOST_PARAMS, N_FOLDS, SEED, SEPARATE_TEXT,
                            TEST_FRAC, TEXT_FIELDS, build_pipeline,
                            make_input)

# Ranges to sample from. Names are "<pipeline step>__<setting>": "clf" is
# CatBoost and "features__<step>" is a TF-IDF vectorizer (see build_pipeline).
SEARCH_SPACE = {
    # tree depth: whole numbers 3..8
    "clf__depth": randint(3, 9),
    # number of trees: whole numbers 200..1000
    "clf__iterations": randint(200, 1001),
    # step size, sampled on a log scale because it acts multiplicatively
    # (0.01 -> 0.03 matters as much as 0.1 -> 0.3)
    "clf__learning_rate": loguniform(0.01, 0.3),
    # L2 penalty on leaf values, also log scale: 1..30
    "clf__l2_leaf_reg": loguniform(1, 30),
    # fraction of features each split may look at: 0.3..1.0
    "clf__rsm": uniform(0.3, 0.7),
    # randomness added to split scores (0 = none): 0..5
    "clf__random_strength": uniform(0, 5),
    # how unevenly rows are weighted per tree (0 = all equal): 0..2
    "clf__bagging_temperature": uniform(0, 2),
}
# Drop words used in fewer than min_df responses. With separate text each
# answer has its own vectorizer, so each gets its own min_df.
TEXT_STEPS = TEXT_FIELDS if SEPARATE_TEXT else ["text"]
for step in TEXT_STEPS:
    SEARCH_SPACE[f"features__{step}__min_df"] = [2, 3, 5, 10]


def short_name(param):
    """'clf__depth' -> 'depth', 'features__color__min_df' -> 'color__min_df'."""
    return param.removeprefix("clf__").removeprefix("features__")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-iter", type=int, default=40,
                    help="number of random configurations to try")
    args = ap.parse_args()

    # ---- data and test split (same students as train.py / train_catboost.py)
    df, X_struct, X_text, y, ids = load_data()
    struct_cols = list(X_struct.columns)
    X_all = make_input(X_struct, X_text)

    dev_mask, test_mask = split_by_student(ids, val_frac=TEST_FRAC, seed=SEED)
    X_dev = X_all[dev_mask].reset_index(drop=True)
    X_test = X_all[test_mask].reset_index(drop=True)
    y_dev, y_test = y[dev_mask], y[test_mask]
    groups_dev = ids[dev_mask].values

    # ---- randomized search
    search = RandomizedSearchCV(
        build_pipeline(struct_cols),
        SEARCH_SPACE,
        n_iter=args.n_iter,
        cv=GroupKFold(n_splits=N_FOLDS),   # folds grouped by student id
        scoring={"acc": "accuracy", "f1": "f1_macro",
                 "log_loss": "neg_log_loss"},
        refit="log_loss",          # pick the best by log loss, then refit it
                                   # on all development data
        return_train_score=True,   # also record training accuracy
        random_state=SEED,         # same random configurations every run
        n_jobs=1,                  # CatBoost already uses every CPU core
        verbose=1,
    )
    print(f"Trying {args.n_iter} configurations x {N_FOLDS} folds...")
    t0 = time.time()
    search.fit(X_dev, y_dev, groups=groups_dev)
    print(f"Search took {time.time() - t0:.0f}s")

    # ---- tidy the results into one table and save it
    cv = pd.DataFrame(search.cv_results_)
    # one column per setting, without the "clf__" / "features__" prefix
    params = pd.DataFrame(list(cv["params"]))
    params.columns = [short_name(c) for c in params.columns]
    results = pd.concat([
        params,
        pd.DataFrame({
            # sklearn stores log loss negated (so "higher is better" for every
            # score); flip the sign back so lower = better, as usual.
            "cv_log_loss_mean": -cv["mean_test_log_loss"],
            "cv_log_loss_std": cv["std_test_log_loss"],
            "cv_acc_mean": cv["mean_test_acc"],
            "cv_acc_std": cv["std_test_acc"],
            "cv_f1_mean": cv["mean_test_f1"],
            "train_acc_mean": cv["mean_train_acc"],
            "fit_seconds": cv["mean_fit_time"],
        }),
    ], axis=1).sort_values("cv_log_loss_mean").reset_index(drop=True)

    os.makedirs("params", exist_ok=True)
    results.to_csv("params/catboost_search_results.csv", index=False)
    print("\nSaved all configurations to params/catboost_search_results.csv")

    print("\nTop 5 configurations (lowest validation log loss first):")
    print(results.head(5).to_string(index=False,
                                    float_format=lambda v: f"{v:.4f}"))

    # ---- evaluate the best configuration once on the test set
    # search.best_estimator_ was already refitted on all development data.
    best = search.best_estimator_
    proba = best.predict_proba(X_test)
    pred = proba.argmax(axis=1)
    labels = [LABEL_INV[i] for i in range(3)]
    test_acc = accuracy_score(y_test, pred)
    test_f1 = f1_score(y_test, pred, average="macro")
    test_ll = log_loss(y_test, proba, labels=[0, 1, 2])
    cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])

    print("\n=== BEST CONFIGURATION ON TEST SET ===")
    print(f"Accuracy : {test_acc:.4f}\nMacro-F1 : {test_f1:.4f}\n"
          f"Log loss : {test_ll:.4f}")
    print("Confusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(cm, index=labels, columns=labels))

    best_row = results.iloc[0]
    best_params = {short_name(k): (v.item() if hasattr(v, "item") else v)
                   for k, v in search.best_params_.items()}
    with open("params/catboost_search_best.json", "w") as f:
        json.dump({
            "model": "catboost_random_search",
            "n_iter": args.n_iter,
            "separate_text": SEPARATE_TEXT,
            "fixed_params": {k: v for k, v in CATBOOST_PARAMS.items()
                             if "clf__" + k not in SEARCH_SPACE},
            "best_params": best_params,
            "cv_log_loss": float(best_row["cv_log_loss_mean"]),
            "cv_acc": float(best_row["cv_acc_mean"]),
            "cv_f1": float(best_row["cv_f1_mean"]),
            "test_accuracy": test_acc,
            "test_macro_f1": test_f1,
            "test_log_loss": test_ll,
            "labels": labels,
            "confusion_matrix": cm.tolist(),
        }, f, indent=2)
    print("Saved best configuration to params/catboost_search_best.json")


if __name__ == "__main__":
    main()
