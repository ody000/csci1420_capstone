'''
The file that contains definitions of hyperparameters and other constants used.
Also serves as the main entry point for the program.

For each model
    1. load the data, particularly features for AD vs HC (get_data)
    2. outer LOOCV loop for evaluation (nested_cv)
    3. inside each outer training fold:
         - fit the scaler on the training fold only (fit_scaler / apply_scaler)
         - choose hyperparameters with stratified k-fold CV (tune)
         - refit the chosen model on the whole training fold
    4. pool the held-out predictions and compute balanced accuracy,
       sensitivity, specificity and ROC-AUC (evaluate)
    5. print results, save figures (main)
'''

import itertools
import os
import random
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from models import (
    KernelSVM,
    MajorityBaseline,
    RegularizedLogisticRegression,
    TwoLayerNN,
    relu,
    relu_derivative,
)


# Constants and hyperparameters
# ---------------------------------------------------------------------------------

SEED = 1420 # random seed

# Stage 1: baseline (all 304 features). 
# Stage 2: per-subject normalization + channel pooling, on top of stage 1
# plus an elastic-net logistic regression, and dropout / early stopping for the NN.
STAGE = 2

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "stage{}".format(STAGE))
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# AD (label 1) vs healthy controls (label 0). 
DATASET = "ADvsHCFourier.csv" # alternative: "CASEVsHCFourier.csv" for (AD + MCI) vs HC.
POSITIVE_CLASSES = {"AD", "CASE"}

# Feature layout
N_CHANNELS = 19
N_COEFFICIENTS = 16

# Preprocessing
# standard z-score, fit on the training fold only.

INNER_FOLDS = 5          # stratified folds used to choose hyperparameters
SELECTION_METRIC = "balanced_accuracy"

# Hyperparameter grids. Each entry is a list of keyword-argument dicts for the model constructor.
def _grid(**axes) -> list[dict]:
    keys = list(axes)
    return [dict(zip(keys, values)) for values in itertools.product(*axes.values())]

GRIDS = {
    "Majority baseline": [{}],
    "LogReg L2": _grid(penalty=["l2"], lmbda=[1.0, 0.1, 0.01, 0.001]),
    "LogReg L1": _grid(penalty=["l1"], lmbda=[0.1, 0.03, 0.01, 0.001]),
    "SVM linear": _grid(kernel=["linear"], C=[0.001, 0.01, 0.1, 1.0]),
    "SVM RBF": _grid(kernel=["rbf"], C=[0.1, 1.0, 10.0, 100.0], gamma=["scale", 0.001, 0.0001]),
    "Two-layer NN": _grid(hidden_size=[4, 8, 16], learning_rate=[0.01, 0.003], lmbda=[0.01, 0.001, 0.0001]),
}
 
# Fixed (not tuned) settings
LOGREG_FIXED = dict(learning_rate=0.05, num_epochs=500, batch_size=16)
NN_FIXED = dict(epochs=100, batch_size=8, activation=relu, activation_derivative=relu_derivative)

# Stage 2 adds elastic net, and an NN with dropout + early stopping
if STAGE == 2:
    GRIDS["LogReg Elastic"] = _grid(penalty=["elastic"], lmbda=[0.1, 0.03, 0.01, 0.001], l1_ratio=[0.25, 0.5, 0.75])
    GRIDS["Two-layer NN"] = _grid(hidden_size=[4, 8, 16], lmbda=[0.1, 0.01, 0.001], dropout=[0.0, 0.25, 0.5])
    NN_FIXED = dict(learning_rate=0.01, epochs=300, batch_size=8, activation=relu, activation_derivative=relu_derivative,
                    early_stopping=True, patience=20, val_fraction=0.2)

MODEL_ORDER = ["Majority baseline", "LogReg L2", "LogReg L1", "LogReg Elastic", "SVM linear", "SVM RBF", "Two-layer NN"]
MODELS_TO_RUN = [m for m in MODEL_ORDER if m in GRIDS]





# Data
# ----------------------------------------------------------------------------------------

def get_data(filename: str = DATASET) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reads one of the Fiscon et al. (2014) CSV files.

    Parameters
    ----------
    filename : str
        Name of the CSV file in the data directory.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        - X: (n_subjects, 304) FFT features (16 coefficients x 19 channels)
        - y: 1D labels, 1 = AD (or AD+MCI), 0 = healthy control
        - ids: subject identifiers
    """
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        print("The file {} does not exist. See README for download instructions.".format(path))
        exit()

    data = pd.read_csv(path)
    labels = data["class"].astype(str).str.strip().str.upper()
    y = labels.isin(POSITIVE_CLASSES).astype(int).values
    X = data.filter(like="Four_").values.astype(float)
    ids = data["experiment"].values
    return X, y, ids


def normalize_subjects(X: np.ndarray) -> np.ndarray:
    """
    Per-subject normalization (stage 2): divides each subject's features by that subject's mean
    absolute value, removing overall amplitude differences between recordings. Uses only the
    subject's own data, so it cannot leak information across folds.
    """
    return X / np.mean(np.abs(X), axis=1, keepdims=True)


def pool_channels(X: np.ndarray) -> np.ndarray:
    """
    Channel pooling (stage 2): for each of the 16 coefficients, the mean and standard deviation
    over the 19 channels, giving 32 features that do not depend on channel order.

    Returns
    -------
    np.ndarray
        (n_subjects, 2 * N_COEFFICIENTS) array: [means of coefficients 1..16, stds of 1..16].
    """
    blocks = X.reshape(len(X), N_COEFFICIENTS, N_CHANNELS)  # frequency-major layout
    return np.concatenate([blocks.mean(axis=2), blocks.std(axis=2)], axis=1)


def fit_scaler(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Learns per-feature mean and standard deviation from training data only.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (center, scale) vectors of length n_features.
    """
    center = np.mean(X_train, axis=0)
    scale = np.std(X_train, axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    return center, scale


def apply_scaler(X: np.ndarray, center: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """
    Applies the z-score scaler.
    """
    return (X - center) / scale


def add_bias(X: np.ndarray) -> np.ndarray:
    """
    Pads X with a column of ones for the bias, as in hw04.
    """
    return np.append(X, np.ones((len(X), 1)), axis=1)




# Models
# ------------------------------------------------------------------------------------

def make_model(name: str, params: dict):
    """
    Builds an untrained model from its name and hyperparameters.
    """
    if name == "Majority baseline":
        return MajorityBaseline()
    if name.startswith("LogReg"):
        return RegularizedLogisticRegression(**params, **LOGREG_FIXED)
    if name.startswith("SVM"):
        return KernelSVM(**params)
    if name == "Two-layer NN":
        return TwoLayerNN(**params, **NN_FIXED)
    raise ValueError("Unknown model {}".format(name))


def needs_bias(name: str) -> bool:
    """
    Logistic regression takes a bias column in X (hw04 convention); the other models do not.
    """
    return name.startswith("LogReg")


def fit_and_score(name: str, params: dict, X_train, y_train, X_test):
    """
    Scales with training-fold statistics, trains, and returns test predictions and scores
    together with training predictions and scores.
    """
    center, scale = fit_scaler(X_train)
    Z_train = apply_scaler(X_train, center, scale)
    Z_test = apply_scaler(X_test, center, scale)
    if needs_bias(name):
        Z_train, Z_test = add_bias(Z_train), add_bias(Z_test)

    model = make_model(name, params)
    model.train(Z_train, y_train)
    return (
        model.predict(Z_test),
        model.predict_score(Z_test),
        model.predict(Z_train),
        model.predict_score(Z_train),
    )







# Metrics
# -----------------------------------------------------------------

def roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """
    ROC-AUC as the probability that a random AD subject is scored higher than a random
    healthy control (ties count 1/2). Computed directly from all AD/HC pairs.
    """
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def evaluate(y: np.ndarray, preds: np.ndarray, scores: np.ndarray) -> dict:
    """
    Sensitivity = hits / (hits + misses), specificity = correct rejections /
    (correct rejections + false alarms), balanced accuracy = their mean, plus accuracy and ROC-AUC.
    """
    tp = np.sum((preds == 1) & (y == 1))
    fn = np.sum((preds == 0) & (y == 1))
    tn = np.sum((preds == 0) & (y == 0))
    fp = np.sum((preds == 1) & (y == 0))
    sensitivity = tp / (tp + fn) if tp + fn > 0 else float("nan")
    specificity = tn / (tn + fp) if tn + fp > 0 else float("nan")
    return {
        "accuracy": float(np.mean(preds == y)),
        "balanced_accuracy": float((sensitivity + specificity) / 2),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "roc_auc": roc_auc(y, scores),
        "confusion": np.array([[tn, fp], [fn, tp]]),
    }





# Cross-validation
# ----------------------------------------------------------------------------------------

def stratified_kfold_indices(y: np.ndarray, k: int) -> list[np.ndarray]:
    """
    Splits indices into k folds so that each fold keeps roughly the AD/HC proportions of y.
    (Stratified version of hw04's _kFoldSplitIndices; uses every example.)

    Returns
    -------
    list[np.ndarray]
        k arrays of indices.
    """
    folds = [[] for _ in range(k)]
    for label in np.unique(y):
        idx = np.random.permutation(np.where(y == label)[0])
        for j, i in enumerate(idx):
            folds[j % k].append(i)
    return [np.array(sorted(f)) for f in folds]


def cv_score(name: str, params: dict, X: np.ndarray, y: np.ndarray, k: int = INNER_FOLDS) -> float:
    """
    Stratified k-fold estimate of the selection metric for one hyperparameter setting.
    Predictions from all folds are pooled before computing the metric.
    """
    folds = stratified_kfold_indices(y, k)
    preds = np.zeros(len(y), dtype=int)
    scores = np.zeros(len(y))
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        p, s, _, _ = fit_and_score(name, params, X[train_idx], y[train_idx], X[val_idx])
        preds[val_idx], scores[val_idx] = p, s
    return evaluate(y, preds, scores)[SELECTION_METRIC]



def tune(name: str, X: np.ndarray, y: np.ndarray) -> tuple[dict, list[float]]:
    """
    Picks the hyperparameters with the best inner-CV score (first one wins ties).

    Returns
    -------
    tuple[dict, list[float]]
        (best parameters, inner-CV score for every grid entry)
    """
    grid = GRIDS[name]
    if len(grid) == 1:
        return grid[0], [float("nan")]
    cv_scores = [cv_score(name, params, X, y) for params in grid]
    return grid[int(np.argmax(cv_scores))], cv_scores



def nested_cv(name: str, X: np.ndarray, y: np.ndarray, verbose: bool = True) -> dict:
    """
    Outer leave-one-out CV with hyperparameters tuned inside each outer training fold.

    Returns
    -------
    dict
        Pooled held-out metrics ("test"), mean training-fold metrics ("train"), the chosen
        hyperparameters for each outer fold, and the pooled held-out predictions and scores.
    """
    n = len(y)
    test_preds = np.zeros(n, dtype=int)
    test_scores = np.zeros(n)
    train_metrics, chosen = [], []
    start = time.time()

    for i in range(n):
        train_idx = np.delete(np.arange(n), i)
        params, _ = tune(name, X[train_idx], y[train_idx])
        p, s, p_tr, s_tr = fit_and_score(name, params, X[train_idx], y[train_idx], X[[i]])
        test_preds[i], test_scores[i] = p[0], s[0]
        train_metrics.append(evaluate(y[train_idx], p_tr, s_tr))
        chosen.append(params)
        if verbose and (i + 1) % 12 == 0:
            print("  {}: outer fold {}/{} ({:.0f}s)".format(name, i + 1, n, time.time() - start))

    train_mean = {
        key: float(np.mean([m[key] for m in train_metrics]))
        for key in ["accuracy", "balanced_accuracy", "sensitivity", "specificity", "roc_auc"]
    }
    return {
        "test": evaluate(y, test_preds, test_scores),
        "train": train_mean,
        "chosen": chosen,
        "preds": test_preds,
        "scores": test_scores,
    }


def validation_curve(name: str, X: np.ndarray, y: np.ndarray) -> tuple[list[dict], list[float], list[float]]:
    """
    Training and stratified-CV balanced accuracy for every grid entry on the full dataset
    (exploration only, like hw04's plotError; not used for the reported test numbers).
    """
    train_scores, val_scores = [], []
    for params in GRIDS[name]:
        _, _, p_tr, s_tr = fit_and_score(name, params, X, y, X[:1])
        train_scores.append(evaluate(y, p_tr, s_tr)["balanced_accuracy"])
        val_scores.append(cv_score(name, params, X, y))
    return GRIDS[name], train_scores, val_scores



# Plots
# ---------------------------------------------------------------------------------------

def plot_comparison(results: dict) -> None:
    """
    Bar chart of mean training-fold vs held-out balanced accuracy and ROC-AUC for every model.
    """
    names = list(results)
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, metric, title in zip(axes, ["balanced_accuracy", "roc_auc"], ["Balanced accuracy", "ROC-AUC"]):
        ax.bar(x - 0.2, [results[m]["train"][metric] for m in names], 0.4, label="train (mean over folds)", color="blue")
        ax.bar(x + 0.2, [results[m]["test"][metric] for m in names], 0.4, label="held out (LOOCV)", color="orange")
        ax.axhline(0.5, linestyle="--", linewidth=1, color="red", label="chance")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_title(title)
        ax.set_ylim(0, 1.05)
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "model_comparison.png"), dpi=200)
    plt.close(fig)


def plot_confusions(results: dict) -> None:
    """
    Held-out confusion matrices (rows: true HC, AD; columns: predicted HC, AD).
    """
    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names), 2.8))
    for ax, name in zip(np.atleast_1d(axes), names):
        cm = results[name]["test"]["confusion"]
        ax.imshow(cm, cmap="viridis")
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, str(v), ha="center", va="center", color="white" if v < cm.max() / 2 else "black")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["HC", "AD"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["HC", "AD"])
        ax.set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "confusion_matrices.png"), dpi=200)
    plt.close(fig)


def plot_validation_curve(name: str, X: np.ndarray, y: np.ndarray, param: str) -> None:
    """
    Training vs CV balanced accuracy against one hyperparameter (log x-axis), in the spirit of
    hw04's plotError.
    """
    grid, train_scores, val_scores = validation_curve(name, X, y)
    values = [g[param] for g in grid]
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.semilogx(values, train_scores, marker="o", label="training", color="blue")
    ax.semilogx(values, val_scores, marker="o", label="5-fold CV", color="orange")
    ax.axhline(0.5, linestyle="--", linewidth=1, color="red", label="chance")
    ax.set_xlabel(param)
    ax.set_ylabel("balanced accuracy")
    ax.set_title(name)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "validation_curve_{}.png".format(name.replace(" ", "_"))), dpi=200)
    plt.close(fig)



def plot_pca(X: np.ndarray, y: np.ndarray) -> None:
    """
    Projects the scaled data onto its first two principal components (eigenvectors of the
    centered scatter matrix A = sum (x - mu)(x - mu)^T) and colors subjects by class.
    """
    center, scale = fit_scaler(X)
    Z = apply_scaler(X, center, scale)
    Z = Z - Z.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(Z.T @ Z)
    order = np.argsort(eigvals)[::-1]
    U = eigvecs[:, order[:2]]
    P = Z @ U
    explained = eigvals[order[:2]] / eigvals.sum()

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.scatter(P[y == 0, 0], P[y == 0, 1], label="HC", color="blue", s=25)
    ax.scatter(P[y == 1, 0], P[y == 1, 1], label="AD", color="orange", s=25)
    ax.set_xlabel("PC1 ({:.0%} of variance)".format(explained[0]))
    ax.set_ylabel("PC2 ({:.0%} of variance)".format(explained[1]))
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "pca_scatter.png"), dpi=200)
    plt.close(fig)








# Main
# ----------------------------------------------------------------------------------------

def describe_params(chosen: list[dict]) -> str:
    """
    The most frequently chosen hyperparameter setting across outer folds, with its count.
    """
    if not chosen or not chosen[0]:
        return "-"
    counts = Counter(tuple(sorted((k, str(v)) for k, v in c.items())) for c in chosen)
    best, count = counts.most_common(1)[0]
    return "{} ({}/{})".format(", ".join("{}={}".format(k, v) for k, v in best), count, len(chosen))




def main():
    """
    Main driving function: runs nested LOOCV for every model, prints a results table,
    saves it to results/, and writes the figures to figures/.
    """
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    X, y, _ = get_data(DATASET)
    if STAGE == 2:
        X = pool_channels(normalize_subjects(X))
    print("Stage {} | dataset {}: {} subjects ({} AD, {} HC), {} features".format(
        STAGE, DATASET, len(y), int(np.sum(y)), int(np.sum(1 - y)), X.shape[1]))

    results = {}
    for name in MODELS_TO_RUN:
        print("Running {} ...".format(name))
        results[name] = nested_cv(name, X, y)

    rows = []
    for name, r in results.items():
        rows.append({
            "model": name,
            "train BA": r["train"]["balanced_accuracy"],
            "test BA": r["test"]["balanced_accuracy"],
            "test sens": r["test"]["sensitivity"],
            "test spec": r["test"]["specificity"],
            "train AUC": r["train"]["roc_auc"],
            "test AUC": r["test"]["roc_auc"],
            "most chosen hyperparameters": describe_params(r["chosen"]),
        })
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False, float_format="%.3f"))
    table.to_csv(os.path.join(RESULTS_DIR, "nested_loocv_results_stage{}.csv".format(STAGE)), index=False)

    plot_comparison(results)
    plot_confusions(results)
    plot_validation_curve("LogReg L2", X, y, "lmbda")
    plot_pca(X, y)
    print("Figures saved to {}".format(FIG_DIR))


if __name__ == "__main__":
    random.seed(SEED)
    np.random.seed(SEED)
    main()
