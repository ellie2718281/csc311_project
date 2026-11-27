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

    For every configuration, 5 brand-new models are trained (one per fold)
    and thrown away after scoring; only the scores are kept. The best
    configuration is then trained once more on all development data and
    scored on the test set.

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
from sklearn.model_selection import GroupKFold, ParameterSampler, cross_validate

from preprocess import LABEL_INV, load_data, split_by_student
from train_catboost import (CATBOOST_PARAMS, N_FOLDS, SEED, SEPARATE_TEXT,
                            TEST_FRAC, TEXT_FIELDS, build_pipeline,
                            make_input)

# Ranges to sample from. Every setting is drawn independently for each
# configuration.
SEARCH_SPACE = {
    # number of trees: whole numbers 200..1000
    "iterations": randint(200, 1001),
    # step size: 0.1..0.3, sampled on a log scale because it acts
    # multiplicatively (0.1 -> 0.15 matters about as much as 0.2 -> 0.3)
    "learning_rate": loguniform(0.1, 0.3),
    # tree depth: whole numbers 3..8, around CatBoost's default of 6
    "depth": randint(3, 9),
    # L2 penalty on leaf values: 1..30 on a log scale, around the default of 3
    # (the earlier sweep found no real difference between 3 and 10)
    "l2_leaf_reg": loguniform(1, 30),
    # drop words used in fewer than this many responses: 2, 3, 4 or 5.
    # One value shared by every text answer (TFIDF_MIN_DF in train_catboost.py)
    "min_df": randint(2, 6),
    # fraction of features each split may look at: 0.3..1.0, uniform
    "rsm": uniform(0.3, 0.7),
    # randomness added to split scores (0 = none, default 1): 0..5.
    # More randomness makes it harder to memorise the training data.
    "random_strength": uniform(0, 5),
    # how unevenly rows are weighted per tree (0 = all equal, default 1): 0..2
    "bagging_temperature": uniform(0, 2),
}


def make_model(struct_cols, cfg):
    """Pipeline for one sampled configuration."""
    clf_params = {k: v for k, v in cfg.items() if k != "min_df"}
    pipe = build_pipeline(struct_cols, {**CATBOOST_PARAMS, **clf_params})
    # Apply the one min_df to every text vectorizer in the pipeline.
    text_steps = TEXT_FIELDS if SEPARATE_TEXT else ["text"]
    pipe.set_params(**{f"features__{s}__min_df": cfg["min_df"]
                       for s in text_steps})
    return pipe


def to_python(v):
    """numpy number -> plain Python number, so it can be saved as JSON."""
    return v.item() if hasattr(v, "item") else v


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
    # random_state fixes the draws, so every run tries the same configurations.
    configs = [{k: to_python(v) for k, v in cfg.items()}
               for cfg in ParameterSampler(SEARCH_SPACE, n_iter=args.n_iter,
                                           random_state=SEED)]
    # The same 5 folds (grouped by student id) for every configuration.
    cv = GroupKFold(n_splits=N_FOLDS)

    print(f"Trying {args.n_iter} configurations x {N_FOLDS} folds...")
    records = []
    t0 = time.time()
    for i, cfg in enumerate(configs, 1):
        scores = cross_validate(
            make_model(struct_cols, cfg), X_dev, y_dev, groups=groups_dev,
            cv=cv, scoring={"acc": "accuracy", "f1": "f1_macro",
                            "log_loss": "neg_log_loss"},
            return_train_score=True,   # also record training accuracy
        )
        # sklearn stores log loss negated (so "higher is better" for every
        # score); flip the sign back so lower = better, as usual.
        ll = -scores["test_log_loss"]
        records.append({
            **cfg,
            "cv_log_loss_mean": ll.mean(),
            "cv_log_loss_std": ll.std(),
            "cv_acc_mean": scores["test_acc"].mean(),
            "cv_acc_std": scores["test_acc"].std(),
            "cv_f1_mean": scores["test_f1"].mean(),
            "train_acc_mean": scores["train_acc"].mean(),
            "fit_seconds": scores["fit_time"].mean(),
        })
        print(f"[{i}/{args.n_iter}] logloss={ll.mean():.4f}  "
              f"acc={scores['test_acc'].mean():.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
    print(f"Search took {time.time() - t0:.0f}s")

    # ---- save every configuration, best (lowest log loss) first
    results = (pd.DataFrame(records).sort_values("cv_log_loss_mean")
               .reset_index(drop=True))
    os.makedirs("params", exist_ok=True)
    results.to_csv("params/catboost_search_results.csv", index=False)
    print("\nSaved all configurations to params/catboost_search_results.csv")

    print("\nTop 5 configurations (lowest validation log loss first):")
    print(results.head(5).to_string(index=False,
                                    float_format=lambda v: f"{v:.4f}"))

    # ---- refit the best configuration on all development data, test once
    best_row = results.iloc[0]
    best_cfg = {k: to_python(best_row[k]) for k in SEARCH_SPACE}
    for k in ["iterations", "depth", "min_df"]:  # whole-number settings
        best_cfg[k] = int(best_cfg[k])
    best = make_model(struct_cols, best_cfg)
    best.fit(X_dev, y_dev)

    proba = best.predict_proba(X_test)
    pred = proba.argmax(axis=1)
    labels = [LABEL_INV[i] for i in range(3)]
    test_acc = accuracy_score(y_test, pred)
    test_f1 = f1_score(y_test, pred, average="macro")
    test_ll = log_loss(y_test, proba, labels=[0, 1, 2])
    cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])

    print("\n=== BEST CONFIGURATION ON TEST SET ===")
    print(f"Settings : {best_cfg}")
    print(f"Accuracy : {test_acc:.4f}\nMacro-F1 : {test_f1:.4f}\n"
          f"Log loss : {test_ll:.4f}")
    print("Confusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(cm, index=labels, columns=labels))

    with open("params/catboost_search_best.json", "w") as f:
        json.dump({
            "model": "catboost_random_search",
            "n_iter": args.n_iter,
            "separate_text": SEPARATE_TEXT,
            "fixed_params": {k: v for k, v in CATBOOST_PARAMS.items()
                             if k not in SEARCH_SPACE},
            "best_params": best_cfg,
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
