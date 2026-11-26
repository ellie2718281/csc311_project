"""Try CatBoost with different values of one setting and compare the results.

Run from the project root, giving the setting name and the values to try:
    python sweep.py depth 3 4 5 6 7 8
    python sweep.py l2_leaf_reg 3 4 5 6 7 8
    python sweep.py learning_rate 0.01 0.03 0.1

The setting can be anything in CATBOOST_PARAMS (train_catboost.py). Every
other setting keeps its value from there, so only the one you name changes.

For every value this prints validation and test accuracy, macro-F1, log loss
and confusion matrices, then a summary table at the end.

VALIDATION vs TEST
    Validation = 5-fold grouped cross-validation on the development set.
    Pick the best value using these numbers.
    Test = the held-out students. They are printed so you can see them, but
    choosing a value because its *test* score is highest would make the test
    score over-optimistic (you'd be tuning on the test set).
"""

import argparse

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import GroupKFold, cross_val_predict

from preprocess import LABEL_INV, load_data, split_by_student
from train_catboost import (CATBOOST_PARAMS, N_FOLDS, SEED, TEST_FRAC,
                             build_pipeline, make_input)

LABELS = [LABEL_INV[i] for i in range(3)]  # ["Soccer", "Baseball", "Basketball"]


def parse_value(text):
    """'4' -> 4 (int), '0.05' -> 0.05 (float). CatBoost wants ints for depth."""
    number = float(text)
    return int(number) if number.is_integer() and "." not in text else number


def print_confusion(y_true, y_pred):
    """Confusion matrix as a labelled table (rows = true, columns = predicted)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    print(pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("param", help="setting to vary, e.g. depth or l2_leaf_reg")
    ap.add_argument("values", nargs="+", help="values to try")
    args = ap.parse_args()
    if args.param not in CATBOOST_PARAMS:
        ap.error(f"{args.param!r} is not in CATBOOST_PARAMS; "
                 f"choose from {list(CATBOOST_PARAMS)}")
    values = [parse_value(v) for v in args.values]

    fixed = {k: v for k, v in CATBOOST_PARAMS.items()
             if k not in (args.param, "verbose", "thread_count")}
    print(f"Varying {args.param} over {values}")
    print(f"Fixed settings: {fixed}")

    # ---- load data and split off the test students (same as train_catboost.py)
    df, X_struct, X_text, y, ids = load_data()
    struct_cols = list(X_struct.columns)
    X_all = make_input(X_struct, X_text)

    dev_mask, test_mask = split_by_student(ids, val_frac=TEST_FRAC, seed=SEED)
    X_dev = X_all[dev_mask].reset_index(drop=True)
    X_test = X_all[test_mask].reset_index(drop=True)
    y_dev, y_test = y[dev_mask], y[test_mask]
    groups_dev = ids[dev_mask].values

    # The folds only depend on the student ids, so every value gets exactly
    # the same 5 folds -> differences come from the setting, not the split.
    cv = GroupKFold(n_splits=N_FOLDS)

    summary = []  # one row of numbers per value, printed at the end

    for value in values:
        # Copy the base settings and override just the one being varied.
        params = {**CATBOOST_PARAMS, args.param: value}

        print("\n" + "=" * 50)
        print(f"{args.param} = {value}")
        print("=" * 50)

        # ---- validation: out-of-fold predictions from cross-validation
        # cross_val_predict trains 5 models; each predicts the fold it did not
        # see. Together that gives one honest prediction for every dev row.
        val_proba = cross_val_predict(build_pipeline(struct_cols, params),
                                      X_dev, y_dev, groups=groups_dev, cv=cv,
                                      method="predict_proba")
        val_pred = val_proba.argmax(axis=1)
        val_acc = accuracy_score(y_dev, val_pred)
        val_f1 = f1_score(y_dev, val_pred, average="macro")
        val_ll = log_loss(y_dev, val_proba, labels=[0, 1, 2])

        print(f"\nValidation (5-fold CV): accuracy={val_acc:.4f}  "
              f"macro-F1={val_f1:.4f}  log loss={val_ll:.4f}")
        print_confusion(y_dev, val_pred)

        # ---- test: train on all development data, predict the test students
        model = build_pipeline(struct_cols, params)
        model.fit(X_dev, y_dev)
        # Training accuracy: how well it fits data it has seen. A big gap
        # above validation accuracy means overfitting.
        train_acc = accuracy_score(y_dev, model.predict(X_dev).ravel())
        test_proba = model.predict_proba(X_test)
        test_pred = test_proba.argmax(axis=1)
        test_acc = accuracy_score(y_test, test_pred)
        test_f1 = f1_score(y_test, test_pred, average="macro")
        test_ll = log_loss(y_test, test_proba, labels=[0, 1, 2])

        print(f"\nTest: accuracy={test_acc:.4f}  macro-F1={test_f1:.4f}  "
              f"log loss={test_ll:.4f}")
        print_confusion(y_test, test_pred)

        summary.append({args.param: value, "train_acc": train_acc,
                        "val_acc": val_acc, "val_f1": val_f1, "val_ll": val_ll,
                        "test_acc": test_acc, "test_f1": test_f1,
                        "test_ll": test_ll})

    # ---- summary table, best validation accuracy first
    table = pd.DataFrame(summary).sort_values("val_acc", ascending=False)
    print("\n" + "=" * 50)
    print("SUMMARY (sorted by validation accuracy)")
    print("=" * 50)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nBest {args.param} by validation accuracy: "
          f"{table[args.param].iloc[0]}")
    # Lower log loss is better: the model is confident when right and
    # unsure when wrong, not just picking the right class.
    best_ll = table.loc[table["val_ll"].idxmin(), args.param]
    print(f"Best {args.param} by validation log loss: {best_ll}")


if __name__ == "__main__":
    main()
