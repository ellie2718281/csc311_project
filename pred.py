import re
import json
import numpy as np
import pandas as pd

from preprocess import make_features, get_text_columns, LABEL_INV

_TOKEN_PATTERN = re.compile(r"(?u)\b\w\w+\b")  # 2+ char words, matches sklearn default


def _load_params():
    log_prob      = np.load("params/nb_log_prob.npy")
    neg_prob      = np.load("params/nb_neg_prob.npy")
    class_prior   = np.load("params/nb_class_prior.npy")
    selector_mask = np.load("params/nb_selector_mask.npy")

    with open("params/nb_vocab.json")     as f: vocab      = json.load(f)
    with open("params/nb_stop_words.json") as f: stop_words = set(json.load(f))
    with open("params/nb_bin_cols.json")  as f: bin_cols   = json.load(f)

    return log_prob, neg_prob, class_prior, selector_mask, vocab, stop_words, bin_cols


def _vectorize_text(texts, vocab, stop_words):
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i, text in enumerate(texts):
        for token in _TOKEN_PATTERN.findall(text.lower()):
            if token not in stop_words and token in vocab:
                X[i, vocab[token]] = 1.0
    return X


def _predict_bernoulli_nb(X, log_prob, neg_prob, class_prior):
    # BernoulliNB joint log-likelihood — the neg_prob term handles x=0 features
    jll = X @ (log_prob - neg_prob).T + class_prior + neg_prob.sum(axis=1)
    return jll.argmax(axis=1)


def predict_all(filename):
    df = pd.read_csv(filename)

    log_prob, neg_prob, class_prior, selector_mask, vocab, stop_words, bin_cols = _load_params()

    X_struct   = make_features(df)
    X_bin      = X_struct[bin_cols].values.astype(np.float32)

    X_text     = get_text_columns(df)
    text       = (X_text["food"] + " " + X_text["color"] + " " +
                  X_text["song"] + " " + X_text["feeling"])
    X_text_bin = _vectorize_text(text.tolist(), vocab, stop_words)

    X = np.hstack([X_text_bin, X_bin])[:, selector_mask]

    preds = _predict_bernoulli_nb(X, log_prob, neg_prob, class_prior)
    return [LABEL_INV[p] for p in preds]


if __name__ == "__main__":
    import sys
    print(predict_all(sys.argv[1])[:10])
