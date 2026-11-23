import numpy as np
import pandas as pd
import scipy.sparse as sp

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.base import clone, BaseEstimator, TransformerMixin

from preprocess import load_data, split_by_student, add_interactions, LABEL_INV


def make_input(X_struct, X_text):
    df = X_struct.copy()
    df["_text_all"] = (X_text["food"] + " " + X_text["color"] + " " +
                       X_text["song"] + " " + X_text["feeling"])
    df["_food"]    = X_text["food"]
    df["_color"]   = X_text["color"]
    df["_song"]    = X_text["song"]
    df["_feeling"] = X_text["feeling"]
    return df


class NBTransformer(BaseEstimator, TransformerMixin):
    """
    Scale TF features by NB log-ratios before SVM (Wang & Manning 2012).
    Computes max |log P(w|c) / P(w|not c)| across classes as a discriminativeness
    weight per word, then multiplies the feature matrix by those weights.
    """

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        classes = np.unique(y)
        n_features = X.shape[1]
        log_ratios = np.zeros((len(classes), n_features))
        for i, c in enumerate(classes):
            mask = (y == c)
            pos = np.asarray(X[mask].sum(axis=0)).ravel()
            neg = np.asarray(X[~mask].sum(axis=0)).ravel()
            p = (pos + self.alpha) / (pos.sum() + self.alpha * n_features)
            q = (neg + self.alpha) / (neg.sum() + self.alpha * n_features)
            log_ratios[i] = np.log(p / q)
        self.weights_ = np.abs(log_ratios).max(axis=0)
        return self

    def transform(self, X):
        return X.multiply(self.weights_) if sp.issparse(X) else X * self.weights_


def eval_search(search, X, y, groups, name):
    search.fit(X, y, groups=groups)
    print(f"  {name}: cv_acc={search.best_score_:.4f}, params={search.best_params_}")
    return search.best_score_, search.best_estimator_


def main():
    print("Loading data...")
    df, X_struct, X_text, y, ids = load_data()

    struct_cols = list(X_struct.columns)
    X_all = make_input(X_struct, X_text)

    train_mask, test_mask = split_by_student(ids, val_frac=0.2, seed=42)
    X_tr, X_te = X_all[train_mask].reset_index(drop=True), X_all[test_mask].reset_index(drop=True)
    y_tr, y_te = y[train_mask], y[test_mask]
    groups_tr  = ids[train_mask].values

    cv      = GroupKFold(n_splits=5)
    results = []

    # --- LinearSVC: combined text ---
    print("\n[LinearSVC] combined text")
    pipe_comb = Pipeline([
        ("features", ColumnTransformer([
            ("struct", StandardScaler(), struct_cols),
            ("text",   TfidfVectorizer(), "_text_all"),
        ])),
        ("clf", LinearSVC(max_iter=10000, dual=True)),
    ])
    grid_comb = {
        "features__text__min_df":       [3, 5, 10],
        "features__text__ngram_range":  [(1, 1), (1, 2)],
        "features__text__stop_words":   [None, "english"],
        "features__text__sublinear_tf": [True, False],
        "clf__C": np.logspace(-2, 2, 10).tolist(),
    }
    acc, est_comb = eval_search(
        GridSearchCV(pipe_comb, grid_comb, cv=cv, scoring="accuracy", n_jobs=-1),
        X_tr, y_tr, groups_tr, "LinearSVC (combined)"
    )
    results.append(("LinearSVC (combined)", acc, est_comb, X_te))

    # LinearSVC: separate vectorizer per text column 
    print("\n[LinearSVC] separate text columns")
    pipe_sep = Pipeline([
        ("features", ColumnTransformer([
            ("struct",  StandardScaler(),  struct_cols),
            ("food",    TfidfVectorizer(), "_food"),
            ("color",   TfidfVectorizer(), "_color"),
            ("song",    TfidfVectorizer(), "_song"),
            ("feeling", TfidfVectorizer(), "_feeling"),
        ])),
        ("clf", LinearSVC(max_iter=10000, dual=True)),
    ])
    grid_sep = {
        "features__food__min_df":          [3, 5],
        "features__color__min_df":         [3, 5],
        "features__song__min_df":          [5, 10],
        "features__feeling__min_df":       [3, 5],
        "features__food__sublinear_tf":    [True, False],
        "clf__C": np.logspace(-2, 2, 8).tolist(),
    }
    acc, est_sep = eval_search(
        GridSearchCV(pipe_sep, grid_sep, cv=cv, scoring="accuracy", n_jobs=-1),
        X_tr, y_tr, groups_tr, "LinearSVC (separate)"
    )
    results.append(("LinearSVC (separate)", acc, est_sep, X_te))

    # NBSVM: NB-weighted TF features + LinearSVC 
    print("\n[NBSVM] NB log-ratio weighted TF + LinearSVC")
    pipe_nbsvm = Pipeline([
        ("features", ColumnTransformer([
            ("struct", StandardScaler(), struct_cols),
            ("text", Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english")),
                ("nb",    NBTransformer()),
            ]), "_text_all"),
        ])),
        ("clf", LinearSVC(max_iter=10000, dual=True)),
    ])
    grid_nbsvm = {
        "features__text__tfidf__min_df":       [3, 5, 10],
        "features__text__tfidf__ngram_range":   [(1, 1), (1, 2)],
        "features__text__tfidf__sublinear_tf":  [True, False],
        "features__text__nb__alpha":            [0.1, 0.5, 1.0],
        "clf__C": np.logspace(-2, 2, 8).tolist(),
    }
    acc, est_nbsvm = eval_search(
        GridSearchCV(pipe_nbsvm, grid_nbsvm, cv=cv, scoring="accuracy", n_jobs=-1),
        X_tr, y_tr, groups_tr, "NBSVM"
    )
    results.append(("NBSVM", acc, est_nbsvm, X_te))

    # results table 
    print("\n" + "=" * 55)
    print(f"{'Model':<30} {'CV Acc':>8}")
    print("=" * 55)
    for name, cv_acc, _, _ in sorted(results, key=lambda x: -x[1]):
        print(f"  {name:<28} {cv_acc:>8.4f}")
    print("=" * 55)

    best_name, best_cv, best_est, best_X_te = max(results, key=lambda x: x[1])
    print(f"\nBest: {best_name} (cv={best_cv:.4f})")

    test_preds = best_est.predict(best_X_te)
    test_acc   = accuracy_score(y_te, test_preds)
    test_f1    = f1_score(y_te, test_preds, average="macro")
    print(f"Test acc={test_acc:.4f}  macro-f1={test_f1:.4f}")

    print("\nConfusion matrix:")
    cm = confusion_matrix(y_te, test_preds)
    labels = [LABEL_INV[i] for i in range(3)]
    print(pd.DataFrame(cm, index=labels, columns=labels))


if __name__ == "__main__":
    main()
