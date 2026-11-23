"""Train, cross-validate and test an MLP with a softmax output layer.

Run from the project root (next to preprocess.py and resources/):
    python train_mlp.py              # full search (40 trials x 5 folds)
    python train_mlp.py --quick      # smoke test (6 trials, short training)

LIBRARIES
    PyTorch       the MLP, optimizer, LR schedule, training loop
    scikit-learn  feature pipeline (StandardScaler + TF-IDF), GroupKFold,
                  GroupShuffleSplit, metrics
    numpy/pandas  data handling;  joblib to save the fitted preprocessor

MODEL
    Input -> [Linear -> ReLU -> Dropout] x (1 or 2 hidden layers) -> Linear(3).
    The output layer produces 3 logits. Softmax is applied inside
    nn.CrossEntropyLoss (log-softmax + NLL) for training, and explicitly via
    torch.softmax for predicted probabilities. Weights use He (Kaiming)
    initialization, biases start at zero.

TRAINING SETUP
    Optimizer       AdamW (Adam with decoupled weight decay), mini-batches.
    LR schedule     ReduceLROnPlateau: halve the learning rate after 6 epochs
                    without improvement of the early-stopping loss.
    Regularization  (1) dropout after each hidden layer, (2) weight decay,
                    (3) early stopping.
    Early stopping  Inside every training run, 15% of the training respondents
                    (grouped by ID) are held out as an "early-stopping set".
                    Training stops after 20 epochs without improvement of that
                    set's cross-entropy (max 300 epochs) and the best weights
                    are restored. The CV scoring fold is never used for this.

VALIDATION (5-fold grouped cross-validation, no fixed validation set)
    1. Hold out 15% of respondent IDs as a test set. These are the same
       students as the test set in train.py (same seed and same permutation).
       The test set is used once, at the very end.
    2. On the remaining respondents run 5-fold GroupKFold by ID, so a person's
       three rows (one per sport) are never split across train and validation.
       Every ID has all three sports, so each fold is automatically balanced.
    3. The preprocessor (scaler, TF-IDF vocabulary) is re-fitted inside each
       training fold, so nothing leaks from the validation fold.
    4. The same 5 folds and the same per-fold seeds are used for every
       hyperparameter configuration, so differences reflect the configs.
    METRIC USED TO COMPARE CONFIGS: mean cross-validated log loss (lower is
    better). It uses the predicted probabilities, so it is smoother than
    accuracy on ~700 rows. Accuracy and macro-F1 are also recorded for every
    config (CV accuracy is comparable to train.py's cv_acc).

HYPERPARAMETERS VARIED (random search; trial 0 is a fixed default config)
    hidden layers  {(64,), (128,), (256,), (128,64), (256,128)}
                   small nets only: ~870 rows cannot support wide/deep nets.
    dropout        uniform 0.1 to 0.6   (common range; high end for tiny data)
    learning rate  log-uniform 1e-4 to 1e-2   (centred on Adam's usual 1e-3)
    weight decay   log-uniform 1e-5 to 1e-1   (AdamW default is 1e-2)
    batch size     {16, 32, 64}
    TF-IDF min_df  {3, 5, 10}   (same values as train.py's grid)
    Random search is used because the space mixes continuous and discrete
    values and only a few dimensions matter much, so random sampling covers
    them better than a coarse grid for the same budget. Learning rate and
    weight decay are sampled on a log scale because they act multiplicatively.
    After the search the script warns if the best value sits near the edge of
    its range (extend the range and rerun if so).

TEST
    The best config is refitted on all non-test respondents (same early
    stopping procedure) and evaluated once on the test set: accuracy, macro-F1,
    log loss, per-class report and confusion matrix.

OUTPUTS (params/)
    mlp_cv_results.csv        every trial: mean/std of CV metrics
    mlp_test_results.json     test accuracy, macro-F1, log loss, confusion matrix
    mlp_model.pt              torch state_dict of the final model
    mlp_weights.npz           the same weights as numpy arrays (W0, b0, ...)
    mlp_preprocessor.joblib   fitted scaler + TF-IDF pipeline
    mlp_config.json           hyperparameters, feature names, class order
"""

import argparse
import copy
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, log_loss)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from preprocess import LABEL_INV, load_data, split_by_student

# ---------------------------------------------------------------- settings
SEED = 42
N_FOLDS = 5
TEST_FRAC = 0.15          # same value as train.py's test_frac
INNER_VAL_FRAC = 0.15     # early-stopping set, carved out of each training set
MAX_EPOCHS = 300
ES_PATIENCE = 20
ES_MIN_DELTA = 1e-4
LR_PATIENCE = 6
LR_FACTOR = 0.5
N_CLASSES = 3
PARAMS_DIR = "params"

HIDDEN_CHOICES = [(64,), (128,), (256,), (128, 64), (256, 128)]
BATCH_CHOICES = [16, 32, 64]
MIN_DF_CHOICES = [3, 5, 10]
# name: (low, high, sampled_on_log_scale)
RANGES = {
    "dropout": (0.1, 0.6, False),
    "lr": (1e-4, 1e-2, True),
    "weight_decay": (1e-5, 1e-1, True),
}
DEFAULT_CFG = {"hidden": (128,), "dropout": 0.3, "lr": 1e-3,
               "weight_decay": 1e-2, "batch_size": 32, "min_df": 5}


# ----------------------------------------------------------------- features
def make_input(X_struct, X_text):
    """Structured features + one combined text column (as in train.py)."""
    df = X_struct.copy()
    df["_text_all"] = (X_text["food"] + " " + X_text["color"] + " " +
                       X_text["song"] + " " + X_text["feeling"])
    return df


def build_preprocessor(min_df, struct_cols):
    """Scale structured features, TF-IDF the text; always returns dense."""
    return ColumnTransformer(
        [("struct", StandardScaler(), struct_cols),
         ("text", TfidfVectorizer(min_df=min_df), "_text_all")],
        sparse_threshold=0.0,
    )


# -------------------------------------------------------------------- model
class MLP(nn.Module):
    """Hidden layers (Linear-ReLU-Dropout) and a 3-logit output layer."""

    def __init__(self, in_dim, hidden, dropout, n_classes=N_CLASSES):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)  # logits; softmax is applied in the loss / predict


def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        logits = model(torch.as_tensor(X, dtype=torch.float32))
        return torch.softmax(logits, dim=1).numpy()


def train_one(X, y, groups, cfg, seed):
    """Train one MLP with AdamW + ReduceLROnPlateau + early stopping.

    An inner, ID-grouped split of (X, y) provides the early-stopping set.
    Returns (model with best weights restored, info dict).
    """
    torch.manual_seed(seed)
    fit_idx, es_idx = next(GroupShuffleSplit(
        n_splits=1, test_size=INNER_VAL_FRAC, random_state=seed
    ).split(X, y, groups))

    Xf = torch.as_tensor(X[fit_idx], dtype=torch.float32)
    yf = torch.as_tensor(y[fit_idx], dtype=torch.long)
    Xe = torch.as_tensor(X[es_idx], dtype=torch.float32)
    ye = torch.as_tensor(y[es_idx], dtype=torch.long)

    model = MLP(X.shape[1], cfg["hidden"], cfg["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=LR_FACTOR, patience=LR_PATIENCE)
    loss_fn = nn.CrossEntropyLoss()

    best_loss, best_state, best_epoch, bad = float("inf"), None, 0, 0
    n, bs = len(Xf), cfg["batch_size"]
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss_fn(model(Xf[idx]), yf[idx]).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            es_loss = loss_fn(model(Xe), ye).item()
        sched.step(es_loss)

        if es_loss < best_loss - ES_MIN_DELTA:
            best_loss, best_epoch, bad = es_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= ES_PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "es_loss": best_loss}


# ------------------------------------------------------- cross-validation
def cross_validate(X_df, y, groups, folds, cfg, struct_cols, seed):
    """5-fold grouped CV for one config. Returns mean/std of the metrics."""
    rows = []
    for k, (tr, va) in enumerate(folds):
        pre = build_preprocessor(cfg["min_df"], struct_cols)
        Xtr = pre.fit_transform(X_df.iloc[tr]).astype(np.float32)
        Xva = pre.transform(X_df.iloc[va]).astype(np.float32)
        model, info = train_one(Xtr, y[tr], groups[tr], cfg, seed=seed + k)

        p_va = predict_proba(model, Xva)
        p_tr = predict_proba(model, Xtr)
        rows.append({
            "log_loss": log_loss(y[va], p_va, labels=list(range(N_CLASSES))),
            "acc": accuracy_score(y[va], p_va.argmax(1)),
            "f1": f1_score(y[va], p_va.argmax(1), average="macro"),
            "train_acc": accuracy_score(y[tr], p_tr.argmax(1)),
            "best_epoch": info["best_epoch"],
        })
    r = pd.DataFrame(rows)
    out = {f"cv_{c}_mean": r[c].mean() for c in r.columns}
    out.update({f"cv_{c}_std": r[c].std() for c in ["log_loss", "acc", "f1"]})
    return out


def _draw(rng, name):
    lo, hi, is_log = RANGES[name]
    if is_log:
        return float(10 ** rng.uniform(np.log10(lo), np.log10(hi)))
    return float(rng.uniform(lo, hi))


def sample_config(rng):
    return {
        "hidden": HIDDEN_CHOICES[int(rng.integers(len(HIDDEN_CHOICES)))],
        "dropout": _draw(rng, "dropout"),
        "lr": _draw(rng, "lr"),
        "weight_decay": _draw(rng, "weight_decay"),
        "batch_size": int(rng.choice(BATCH_CHOICES)),
        "min_df": int(rng.choice(MIN_DF_CHOICES)),
    }


def fmt_cfg(c):
    return (f"hidden={'x'.join(map(str, c['hidden']))} drop={c['dropout']:.2f} "
            f"lr={c['lr']:.1e} wd={c['weight_decay']:.1e} "
            f"bs={c['batch_size']} min_df={c['min_df']}")


def boundary_warnings(cfg):
    """Flag continuous hyperparameters in the outer 10% of their range."""
    for name, (lo, hi, is_log) in RANGES.items():
        v = cfg[name]
        pos = ((np.log10(v) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
               if is_log else (v - lo) / (hi - lo))
        if pos < 0.1 or pos > 0.9:
            print(f"  WARNING: best {name}={v:.3g} is near the edge of its "
                  f"range [{lo:g}, {hi:g}]; consider widening it.")


# ------------------------------------------------------------------ export
def numpy_forward(X, layers):
    """Inference without torch (dropout is off at test time)."""
    h = X
    for i, (W, b) in enumerate(layers):
        h = h @ W.T + b
        if i < len(layers) - 1:
            h = np.maximum(h, 0)
    e = np.exp(h - h.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def export_model(model, pre, cfg, struct_cols, X_test_feats, p_test):
    os.makedirs(PARAMS_DIR, exist_ok=True)
    torch.save(model.state_dict(), f"{PARAMS_DIR}/mlp_model.pt")
    joblib.dump(pre, f"{PARAMS_DIR}/mlp_preprocessor.joblib")

    layers = [(m.weight.detach().numpy(), m.bias.detach().numpy())
              for m in model.net if isinstance(m, nn.Linear)]
    np.savez(f"{PARAMS_DIR}/mlp_weights.npz",
             **{f"{k}{i}": a for i, (W, b) in enumerate(layers)
                for k, a in (("W", W), ("b", b))})

    # the numpy forward pass must reproduce the torch probabilities
    np.testing.assert_allclose(numpy_forward(X_test_feats, layers), p_test,
                               atol=1e-4)

    tfidf = pre.named_transformers_["text"]
    scaler = pre.named_transformers_["struct"]
    with open(f"{PARAMS_DIR}/mlp_config.json", "w") as f:
        json.dump({
            "hyperparameters": cfg,
            "struct_cols": struct_cols,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "tfidf_vocab": {k: int(v) for k, v in tfidf.vocabulary_.items()},
            "tfidf_idf": tfidf.idf_.tolist(),
            "classes": LABEL_INV,
        }, f)


# -------------------------------------------------------------------- main
def main():
    global MAX_EPOCHS
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40,
                    help="random-search trials (excludes the default config)")
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 6 trials, max 100 epochs")
    args = ap.parse_args()
    n_trials = 6 if args.quick else args.trials
    if args.quick:
        MAX_EPOCHS = 100

    print("Loading data...")
    df, X_struct, X_text, y, ids = load_data()
    struct_cols = list(X_struct.columns)
    X_all = make_input(X_struct, X_text)

    # Same held-out students as train.py's test set (same seed/permutation).
    dev_mask, test_mask = split_by_student(ids, val_frac=TEST_FRAC, seed=SEED)
    dev_mask, test_mask = dev_mask.values, test_mask.values
    X_dev = X_all[dev_mask].reset_index(drop=True)
    X_test = X_all[test_mask].reset_index(drop=True)
    y_dev, y_test = y[dev_mask], y[test_mask]
    g_dev = ids[dev_mask].values
    print(f"Development: {len(X_dev)} rows ({len(set(g_dev))} students)   "
          f"Test: {len(X_test)} rows")

    folds = list(GroupKFold(n_splits=N_FOLDS).split(X_dev, y_dev, g_dev))

    # ---- random search with grouped cross-validation
    rng = np.random.default_rng(SEED)
    configs = [("default", DEFAULT_CFG)] + [
        (f"trial_{i + 1}", sample_config(rng)) for i in range(n_trials)]
    records = []
    t0 = time.time()
    for i, (name, cfg) in enumerate(configs):
        res = cross_validate(X_dev, y_dev, g_dev, folds, cfg,
                             struct_cols, SEED)
        records.append({"name": name, **cfg,
                        "hidden": "x".join(map(str, cfg["hidden"])), **res})
        print(f"[{i + 1}/{len(configs)}] {name:<9} "
              f"logloss={res['cv_log_loss_mean']:.4f}  "
              f"acc={res['cv_acc_mean']:.4f}  f1={res['cv_f1_mean']:.4f}  "
              f"train_acc={res['cv_train_acc_mean']:.3f}  | {fmt_cfg(cfg)}  "
              f"({time.time() - t0:.0f}s)")

    results = pd.DataFrame(records).sort_values("cv_log_loss_mean")
    os.makedirs(PARAMS_DIR, exist_ok=True)
    results.to_csv(f"{PARAMS_DIR}/mlp_cv_results.csv", index=False)

    best_idx = results.index[0]
    best_name, best_cfg = configs[best_idx]
    default_row = results[results["name"] == "default"].iloc[0]
    best_row = results.iloc[0]
    print("\nTop 5 configurations by mean CV log loss:")
    print(results[["name", "cv_log_loss_mean", "cv_log_loss_std",
                   "cv_acc_mean", "cv_f1_mean", "cv_train_acc_mean"]]
          .head(5).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nBest: {best_name}  {fmt_cfg(best_cfg)}")
    print(f"Default config CV log loss {default_row['cv_log_loss_mean']:.4f} "
          f"-> best {best_row['cv_log_loss_mean']:.4f}")
    boundary_warnings(best_cfg)

    # ---- final fit on all development data, single test evaluation
    print("\nTraining final model on all development data...")
    pre = build_preprocessor(best_cfg["min_df"], struct_cols)
    Xd = pre.fit_transform(X_dev).astype(np.float32)
    Xt = pre.transform(X_test).astype(np.float32)
    model, info = train_one(Xd, y_dev, g_dev, best_cfg, seed=SEED)
    print(f"  stopped at best epoch {info['best_epoch']}")

    p_test = predict_proba(model, Xt)
    pred = p_test.argmax(1)
    labels = [LABEL_INV[i] for i in range(N_CLASSES)]
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, average="macro")
    ll = log_loss(y_test, p_test, labels=list(range(N_CLASSES)))
    cm = confusion_matrix(y_test, pred, labels=list(range(N_CLASSES)))

    print("\n=== TEST SET ===")
    print(f"Accuracy : {acc:.4f}\nMacro-F1 : {f1:.4f}\nLog loss : {ll:.4f}")
    print("\nPer-class report:")
    print(classification_report(y_test, pred, target_names=labels, digits=3))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(cm, index=labels, columns=labels))

    with open(f"{PARAMS_DIR}/mlp_test_results.json", "w") as f:
        json.dump({"model": "mlp_softmax", "hyperparameters": best_cfg,
                   "test_accuracy": acc, "test_macro_f1": f1,
                   "test_log_loss": ll, "labels": labels,
                   "confusion_matrix": cm.tolist(),
                   "cv_log_loss": float(best_row["cv_log_loss_mean"]),
                   "cv_acc": float(best_row["cv_acc_mean"])}, f, indent=2)

    export_model(model, pre, best_cfg, struct_cols, Xt, p_test)
    print(f"\nSaved model, preprocessor and results to {PARAMS_DIR}/")


if __name__ == "__main__":
    main()