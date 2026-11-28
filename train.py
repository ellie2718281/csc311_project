import json
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import BernoulliNB, MultinomialNB, ComplementNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, GroupKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.base import clone, BaseEstimator, TransformerMixin
from scipy.stats import uniform, randint
import scipy.sparse as sp

from preprocess import load_data, split_by_student, LABEL_INV, add_interactions


def make_input(X_struct, X_text):
    df = X_struct.copy()
    df["_text_all"] = (X_text["food"] + " " + X_text["color"] + " " +
                       X_text["song"] + " " + X_text["feeling"])
    df["_food"]    = X_text["food"]
    df["_color"]   = X_text["color"]
    df["_song"]    = X_text["song"]
    df["_feeling"] = X_text["feeling"]
    return df


def print_results(results):
    print("\n" + "=" * 55)
    print(f"{'Model':<35} {'CV Acc':>8}")
    print("=" * 55)
    for name, acc in sorted(results, key=lambda x: -x[1]):
        print(f"  {name:<33} {acc:>8.4f}")
    print("=" * 55)


def eval_search(search, X, y, groups, name):
    search.fit(X, y, groups=groups)
    print(f"  {name}: cv_acc={search.best_score_:.4f}, params={search.best_params_}")
    return search.best_score_, search.best_estimator_


def calibrate(estimator, X_tr, y_tr):
    # sigmoid calibration on X_tr only — clone so we don't reuse fitted weights
    cal = CalibratedClassifierCV(clone(estimator), cv=5, method="sigmoid")
    cal.fit(X_tr, y_tr)
    return cal


class NBTransformer(BaseEstimator, TransformerMixin):
    """
    Multiply TF features by NB log-ratios before SVM (Wang & Manning 2012).
    For each word, computes max |log P(w|c) / P(w|not c)| across classes —
    how discriminative the word is — then scales the feature matrix by those weights.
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


def _struct_transformer():
    # Impute missing price values from training fold only, then standardize.
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])


def main():
    print("Loading data...")
    df, X_struct, X_text, y, ids = load_data()

    struct_cols = list(X_struct.columns)
    bin_cols    = [c for c in struct_cols if c.startswith(("venue_", "season_", "music_"))]

    X_all = make_input(X_struct, X_text)

    # 80/20 split — CV on train handles validation, test is touched once at the end
    train_mask, test_mask = split_by_student(ids, val_frac=0.2, seed=42)
    X_tr, X_te = X_all[train_mask].reset_index(drop=True), X_all[test_mask].reset_index(drop=True)
    y_tr, y_te = y[train_mask], y[test_mask]
    groups_tr  = ids[train_mask].values

    # interaction variant has extra columns
    X_all_inter = make_input(add_interactions(X_struct), X_text)
    X_tr_inter  = X_all_inter[train_mask].reset_index(drop=True)
    X_te_inter  = X_all_inter[test_mask].reset_index(drop=True)
    struct_cols_inter = list(add_interactions(X_struct).columns)

    # LDA uses structured features only (assumes Gaussian per class)
    X_tr_struct = X_tr[struct_cols]
    X_te_struct = X_te[struct_cols]

    cv      = GroupKFold(n_splits=5)
    results = []

    # --- softmax: all text combined ---
    print("\n[Softmax] combined text")
    pipe = Pipeline([
        ("features", ColumnTransformer([
            ("struct", _struct_transformer(), struct_cols),
            ("text",   TfidfVectorizer(), "_text_all"),
        ])),
        ("clf", LogisticRegression(solver="saga", max_iter=5000)),
    ])
    grid = {
        "features__text__min_df": [3, 5, 10, 20],
        "clf__C":        np.logspace(-3, 2, 15).tolist(),
        "clf__l1_ratio": [0.0, 1.0],
    }
    acc, softmax_best = eval_search(
        GridSearchCV(pipe, grid, cv=cv, scoring="accuracy", n_jobs=-1),
        X_tr, y_tr, groups_tr, "Softmax (combined text)"
    )
    results.append(("Softmax (combined text)", acc))

    # softmax: separate vectorizer per text column 
    print("\n[Softmax] separate text columns")
    pipe_sep = Pipeline([
        ("features", ColumnTransformer([
            ("struct",  _struct_transformer(),                                    struct_cols),
            ("food",    TfidfVectorizer(),   "_food"),
            ("color",   TfidfVectorizer(),   "_color"),
            ("song",    TfidfVectorizer(),   "_song"),
            ("feeling", TfidfVectorizer(),   "_feeling"),
        ])),
        ("clf", LogisticRegression(solver="saga", max_iter=5000)),
    ])
    grid_sep = {
        "features__food__min_df":    [3, 5],
        "features__color__min_df":   [3, 5],
        "features__song__min_df":    [5, 10],
        "features__feeling__min_df": [3, 5],
        "clf__C":        np.logspace(-3, 2, 8).tolist(),
        "clf__l1_ratio": [0.0, 1.0],
    }
    acc, softmax_sep_best = eval_search(
        GridSearchCV(pipe_sep, grid_sep, cv=cv, scoring="accuracy", n_jobs=-1),
        X_tr, y_tr, groups_tr, "Softmax (separate text)"
    )
    results.append(("Softmax (separate text)", acc))

    # softmax: compress text with SVD before LR 
    print("\n[Softmax] SVD on text")
    pipe_svd = Pipeline([
        ("features", ColumnTransformer([
            ("struct", _struct_transformer(), struct_cols),
            ("text", Pipeline([
                ("tfidf", TfidfVectorizer(min_df=3)),
                ("svd",   TruncatedSVD(random_state=42)),
            ]), "_text_all"),
        ])),
        ("clf", LogisticRegression(solver="saga", max_iter=5000)),
    ])
    grid_svd = {
        "features__text__svd__n_components": [50, 100, 200],
        "clf__C":        np.logspace(-3, 2, 8).tolist(),
        "clf__l1_ratio": [0.0, 1.0],
    }
    acc, softmax_svd_best = eval_search(
        GridSearchCV(pipe_svd, grid_svd, cv=cv, scoring="accuracy", n_jobs=-1),
        X_tr, y_tr, groups_tr, "Softmax (SVD text)"
    )
    results.append(("Softmax (SVD text)", acc))

    # softmax: hand-picked domain interactions on structured features 
    print("\n[Softmax] domain interactions")
    pipe_inter = Pipeline([
        ("features", ColumnTransformer([
            ("struct", _struct_transformer(), struct_cols_inter),
            ("text",   TfidfVectorizer(), "_text_all"),
        ])),
        ("clf", LogisticRegression(solver="saga", max_iter=5000)),
    ])
    grid_inter = {
        "features__text__min_df": [3, 5, 10, 20],
        "clf__C":        np.logspace(-3, 2, 15).tolist(),
        "clf__l1_ratio": [0.0, 1.0],
    }
    acc, softmax_inter_best = eval_search(
        GridSearchCV(pipe_inter, grid_inter, cv=cv, scoring="accuracy", n_jobs=-1),
        X_tr_inter, y_tr, groups_tr, "Softmax (interactions)"
    )
    results.append(("Softmax (interactions)", acc))

    # GBDT: random search 
    print("\n[GBDT] random search, 60 trials")
    pipe_gbdt = Pipeline([
        ("features", ColumnTransformer([
            ("struct", _struct_transformer(), struct_cols),
            ("text",   TfidfVectorizer(), "_text_all"),
        ])),
        ("clf", GradientBoostingClassifier(n_estimators=200, random_state=42)),
    ])
    param_dist = {
        "features__text__min_df": [3, 5, 10],
        "clf__max_depth":     randint(3, 9),
        "clf__learning_rate": uniform(0.01, 0.19),
        "clf__max_features":  uniform(0.3, 0.7),
        "clf__subsample":     uniform(0.6, 0.4),
    }
    acc, gbdt_best = eval_search(
        RandomizedSearchCV(pipe_gbdt, param_dist, n_iter=60, cv=cv,
                           scoring="accuracy", n_jobs=-1, random_state=42),
        X_tr, y_tr, groups_tr, "GBDT"
    )
    results.append(("GBDT", acc))

    # --- LinearSVC: combined text ---
    print("\n[LinearSVC] combined text")
    pipe_svm = Pipeline([
        ("features", ColumnTransformer([
            ("struct", _struct_transformer(), struct_cols),
            ("text",   TfidfVectorizer(), "_text_all"),
        ])),
        ("clf", LinearSVC(max_iter=10000, dual=True)),
    ])
    grid_svm = {
        "features__text__min_df":      [3, 5, 10],
        "features__text__ngram_range": [(1, 1), (1, 2)],
        "features__text__stop_words":  [None, "english"],
        "features__text__sublinear_tf": [True, False],
        "clf__C": np.logspace(-2, 2, 10).tolist(),
    }
    acc_svm, svm_best = eval_search(
        GridSearchCV(pipe_svm, grid_svm, cv=cv, scoring="accuracy", n_jobs=-1),
        X_tr, y_tr, groups_tr, "LinearSVC"
    )

    # --- LinearSVC: separate vectorizer per text column ---
    print("\n[LinearSVC] separate text columns")
    pipe_svm_sep = Pipeline([
        ("features", ColumnTransformer([
            ("struct",  _struct_transformer(),  struct_cols),
            ("food",    TfidfVectorizer(), "_food"),
            ("color",   TfidfVectorizer(), "_color"),
            ("song",    TfidfVectorizer(), "_song"),
            ("feeling", TfidfVectorizer(), "_feeling"),
        ])),
        ("clf", LinearSVC(max_iter=10000, dual=True)),
    ])
    grid_svm_sep = {
        "features__food__min_df":    [3, 5],
        "features__color__min_df":   [3, 5],
        "features__song__min_df":    [5, 10],
        "features__feeling__min_df": [3, 5],
        "features__food__sublinear_tf":    [True, False],
        "clf__C": np.logspace(-2, 2, 8).tolist(),
    }
    acc_svm_sep, svm_sep_best = eval_search(
        GridSearchCV(pipe_svm_sep, grid_svm_sep, cv=cv, scoring="accuracy", n_jobs=-1),
        X_tr, y_tr, groups_tr, "LinearSVC (separate text)"
    )

    # pick the better SVM variant
    if acc_svm_sep > acc_svm:
        acc, svm_best, svm_X_te = acc_svm_sep, svm_sep_best, X_te
        print("  → separate text wins")
    else:
        acc, svm_X_te = acc_svm, X_te
        print("  → combined text wins")
    results.append(("LinearSVC", acc))

    # --- NBSVM: NB log-ratio weighted features + LinearSVC ---
    print("\n[NBSVM] NB-weighted TF features + LinearSVC")
    pipe_nbsvm = Pipeline([
        ("features", ColumnTransformer([
            ("struct", _struct_transformer(), struct_cols),
            ("text", Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english")),
                ("nb",    NBTransformer()),
            ]), "_text_all"),
        ])),
        ("clf", LinearSVC(max_iter=10000, dual=True)),
    ])
    grid_nbsvm = {
        "features__text__tfidf__min_df":      [3, 5, 10],
        "features__text__tfidf__ngram_range":  [(1, 1), (1, 2)],
        "features__text__tfidf__sublinear_tf": [True, False],
        "features__text__nb__alpha":           [0.1, 0.5, 1.0],
        "clf__C": np.logspace(-2, 2, 8).tolist(),
    }
    acc_nbsvm, nbsvm_best = eval_search(
        GridSearchCV(pipe_nbsvm, grid_nbsvm, cv=cv, scoring="accuracy", n_jobs=-1),
        X_tr, y_tr, groups_tr, "NBSVM"
    )
    results.append(("NBSVM", acc_nbsvm))

    # naive bayes: all three variants
    print("\n[Naive Bayes] grid search")
    nb_estimators = {}
    for nb_name, NBClass in [("Bernoulli", BernoulliNB), ("Multinomial", MultinomialNB), ("Complement", ComplementNB)]:
        pipe_nb = Pipeline([
            ("features", ColumnTransformer([
                ("text",   CountVectorizer(), "_text_all"),
                ("binary", "passthrough", bin_cols),
            ])),
            ("select", SelectKBest(chi2)),
            ("clf", NBClass()),
        ])
        grid_nb = {
            "features__text__min_df":   [3, 5, 10, 20],
            "features__text__ngram_range": [(1, 1), (1, 2)],
            "features__text__stop_words": [None, "english"],
            "select__k":  [50, 100, 200, "all"],
            "clf__alpha": np.logspace(-2, 1, 10).tolist(),
        }
        acc_nb, est_nb = eval_search(
            GridSearchCV(pipe_nb, grid_nb, cv=cv, scoring="accuracy", n_jobs=-1),
            X_tr, y_tr, groups_tr, f"NB ({nb_name})"
        )
        results.append((f"NB ({nb_name})", acc_nb))
        nb_estimators[nb_name] = (acc_nb, est_nb)

    best_nb_name = max(nb_estimators, key=lambda k: nb_estimators[k][0])
    best_nb_acc  = nb_estimators[best_nb_name][0]
    best_nb_est  = nb_estimators[best_nb_name][1]

    # LDA on structured features only (Gaussian assumption) 
    print("\n[LDA] structured features")
    pipe_lda = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     LinearDiscriminantAnalysis(solver="lsqr")),
    ])
    grid_lda = {
        "clf__shrinkage": [None, "auto", 0.1, 0.3, 0.5, 0.7],
    }
    acc, lda_best = eval_search(
        GridSearchCV(pipe_lda, grid_lda, cv=cv, scoring="accuracy", n_jobs=-1),
        X_tr_struct, y_tr, groups_tr, "LDA"
    )
    results.append(("LDA", acc))

    # calibrate best estimator from each family 
    print("\nCalibrating models on training data...")
    softmax_variants = {
        "Softmax (combined text)": (next(r[1] for r in results if r[0] == "Softmax (combined text)"), softmax_best,       X_tr,       X_te),
        "Softmax (separate text)": (next(r[1] for r in results if r[0] == "Softmax (separate text)"), softmax_sep_best,  X_tr,       X_te),
        "Softmax (SVD text)":      (next(r[1] for r in results if r[0] == "Softmax (SVD text)"),      softmax_svd_best,  X_tr,       X_te),
        "Softmax (interactions)":  (next(r[1] for r in results if r[0] == "Softmax (interactions)"),  softmax_inter_best, X_tr_inter, X_te_inter),
    }
    best_sm_name = max(softmax_variants, key=lambda k: softmax_variants[k][0])
    best_sm_acc, best_sm_est, best_sm_X_tr, best_sm_X_te = softmax_variants[best_sm_name]

    cal_softmax = calibrate(best_sm_est, best_sm_X_tr, y_tr)
    cal_gbdt    = calibrate(gbdt_best,   X_tr,          y_tr)
    cal_nb      = calibrate(best_nb_est, X_tr,          y_tr)
    cal_lda     = calibrate(lda_best,    X_tr_struct,   y_tr)
    cal_svm     = calibrate(svm_best,    X_tr, y_tr)
    cal_nbsvm   = calibrate(nbsvm_best,  X_tr, y_tr)
    print("  Done.")

    # weighted soft vote ensemble (weights = CV accuracy) 
    print("\n[Ensemble] weighted soft vote")
    w_sm  = best_sm_acc
    w_gb  = next(r[1] for r in results if r[0] == "GBDT")
    w_nb  = best_nb_acc
    w_lda = next(r[1] for r in results if r[0] == "LDA")
    w_svm   = next(r[1] for r in results if r[0] == "LinearSVC")
    w_nbsvm = next(r[1] for r in results if r[0] == "NBSVM")
    total   = w_sm + w_gb + w_nb + w_lda + w_svm + w_nbsvm

    avg_proba = (
        (w_sm    / total) * cal_softmax.predict_proba(best_sm_X_te) +
        (w_gb    / total) * cal_gbdt.predict_proba(X_te) +
        (w_nb    / total) * cal_nb.predict_proba(X_te) +
        (w_lda   / total) * cal_lda.predict_proba(X_te_struct) +
        (w_svm   / total) * cal_svm.predict_proba(svm_X_te) +
        (w_nbsvm / total) * cal_nbsvm.predict_proba(X_te)
    )
    ensemble_preds = avg_proba.argmax(axis=1)
    ensemble_acc   = accuracy_score(y_te, ensemble_preds)
    ensemble_f1    = f1_score(y_te, ensemble_preds, average="macro")
    print(f"  test acc={ensemble_acc:.4f}  macro-f1={ensemble_f1:.4f}")
    print(f"  weights: softmax={w_sm/total:.2f}, gbdt={w_gb/total:.2f}, nb={w_nb/total:.2f}, "
          f"lda={w_lda/total:.2f}, svm={w_svm/total:.2f}, nbsvm={w_nbsvm/total:.2f}")

    # final comparison table
    print_results(results)

    all_estimators = {
        "Softmax (combined text)": (softmax_best,       X_te),
        "Softmax (separate text)": (softmax_sep_best,   X_te),
        "Softmax (SVD text)":      (softmax_svd_best,   X_te),
        "Softmax (interactions)":  (softmax_inter_best, X_te_inter),
        "GBDT":                    (gbdt_best,           X_te),
        "LDA":                     (lda_best,            X_te_struct),
        "LinearSVC":               (svm_best,            svm_X_te),
        "NBSVM":                   (nbsvm_best,          X_te),
        **{f"NB ({k})": (v[1], X_te) for k, v in nb_estimators.items()},
    }

    # evaluate every model on the held-out test set (touched once, after all tuning)
    print("\n=== Test-set evaluation (all models) ===")
    labels = [LABEL_INV[i] for i in range(3)]
    test_rows = []
    for name, cv_acc in results:
        est, X_te_ = all_estimators[name]
        preds = est.predict(X_te_)
        t_acc = accuracy_score(y_te, preds)
        t_f1  = f1_score(y_te, preds, average="macro")
        test_rows.append({"model": name, "cv_acc": cv_acc,
                          "test_acc": t_acc, "test_f1": t_f1})
        print(f"  {name:<35} test_acc={t_acc:.4f}  macro-f1={t_f1:.4f}")

    # ensemble row
    test_rows.append({"model": "Ensemble (weighted soft vote)",
                      "cv_acc": None, "test_acc": ensemble_acc, "test_f1": ensemble_f1})
    print(f"  {'Ensemble (weighted soft vote)':<35} test_acc={ensemble_acc:.4f}  macro-f1={ensemble_f1:.4f}")

    # confusion matrix + per-class report for the best single model
    best_name, best_cv_acc = max(results, key=lambda x: x[1])
    best_est, best_X_te = all_estimators[best_name]
    test_preds = best_est.predict(best_X_te)
    print(f"\nBest single model: {best_name} (cv={best_cv_acc:.4f})")
    print("\nClassification report:")
    from sklearn.metrics import classification_report
    print(classification_report(y_te, test_preds, target_names=labels))
    print("Confusion matrix (rows=true, cols=pred):")
    cm = confusion_matrix(y_te, test_preds)
    print(pd.DataFrame(cm, index=labels, columns=labels))

    # confusion matrix for ensemble
    print("\nEnsemble confusion matrix (rows=true, cols=pred):")
    cm_ens = confusion_matrix(y_te, ensemble_preds)
    print(pd.DataFrame(cm_ens, index=labels, columns=labels))

    # save results table as CSV
    results_df = pd.DataFrame(test_rows)
    results_df.to_csv("params/results.csv", index=False)
    print("\nSaved results to params/results.csv")

    # save best NB params for pred.py
    print("Saving NB params to params/...")
    save_nb_params(best_nb_est, bin_cols)
    print("Done.")


def save_nb_params(est, bin_cols):
    vec = est.named_steps["features"].named_transformers_["text"]
    sel = est.named_steps["select"]
    clf = est.named_steps["clf"]

    log_prob = clf.feature_log_prob_
    neg_prob = np.log(1 - np.exp(log_prob))

    np.save("params/nb_log_prob.npy",      log_prob)
    np.save("params/nb_neg_prob.npy",      neg_prob)
    np.save("params/nb_class_prior.npy",   clf.class_log_prior_)
    np.save("params/nb_selector_mask.npy", sel.get_support())

    # vec.stop_words is a param string ("english") or set/None — get the actual word list
    if isinstance(vec.stop_words, str):
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        stop_words = list(ENGLISH_STOP_WORDS)
    elif isinstance(vec.stop_words, (set, frozenset)):
        stop_words = list(vec.stop_words)
    else:
        stop_words = []
    with open("params/nb_vocab.json", "w") as f:
        json.dump(vec.vocabulary_, f)
    with open("params/nb_stop_words.json", "w") as f:
        json.dump(stop_words, f)
    with open("params/nb_bin_cols.json", "w") as f:
        json.dump(list(bin_cols), f)
    with open("params/best_model.json", "w") as f:
        json.dump({"model": "nb_bernoulli"}, f)


if __name__ == "__main__":
    main()
