"""
Multilayer perceptron from scratch for the Iris dataset.

NumPy implements the network. scikit-learn is used only to load Iris,
split the data, compute metrics, fit a 2D PCA view, and train MLPClassifier.
"""

import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    log_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42
EPOCHS = 1000
BATCH_SIZE = 16
LEARNING_RATE = 0.01
PATIENCE = 150
N_FEATURES = 4
N_CLASSES = 3
REQUIRED_HIDDEN = (8, 6)
CLASS_COLORS = ("#4C78A8", "#F58518", "#54A24B")

ROOT = Path(__file__).resolve().parent
FIGURE_DIR = ROOT / "figures"
CSV_PATH = ROOT / "comparison_results.csv"


def sigmoid(Z):
    """Numerically stable logistic sigmoid."""
    out = np.empty_like(Z, dtype=float)
    positive = Z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-Z[positive]))
    negative = ~positive
    exp_z = np.exp(Z[negative])
    out[negative] = exp_z / (1.0 + exp_z)
    return out


def sigmoid_derivative(Z):
    """Derivative of sigmoid with respect to its input."""
    activated = sigmoid(Z)
    return activated * (1.0 - activated)


def relu(Z):
    """Rectified linear unit."""
    return np.maximum(0.0, Z)


def relu_derivative(Z):
    """Subgradient of ReLU. The value at zero is taken to be zero."""
    return (Z > 0).astype(float)


def tanh(Z):
    """Hyperbolic tangent activation."""
    return np.tanh(Z)


def tanh_derivative(Z):
    """Derivative of tanh with respect to its input."""
    activated = np.tanh(Z)
    return 1.0 - activated ** 2


def softmax(Z):
    """Stable softmax over classes. Columns are samples."""
    shifted = Z - np.max(Z, axis=0, keepdims=True)
    exp_shifted = np.exp(shifted)
    return exp_shifted / np.sum(exp_shifted, axis=0, keepdims=True)


def initialize_parameters(layer_dims, activation="sigmoid", seed=SEED):
    """Scaled Gaussian weights and zero biases.

    layer_dims includes the input and output sizes, for example [4, 8, 6, 3].
    ReLU hidden layers use He initialization. Sigmoid, tanh, and the linear
    softmax output layer use Glorot initialization.
    """
    rng = np.random.default_rng(seed)
    parameters = {}
    output_layer = len(layer_dims) - 1
    for layer in range(1, len(layer_dims)):
        fan_in = layer_dims[layer - 1]
        fan_out = layer_dims[layer]
        if activation == "relu" and layer != output_layer:
            scale = np.sqrt(2.0 / fan_in)
        else:
            scale = np.sqrt(2.0 / (fan_in + fan_out))
        parameters[f"W{layer}"] = rng.normal(0.0, scale, size=(fan_out, fan_in))
        parameters[f"b{layer}"] = np.zeros((fan_out, 1))
    return parameters


def _activation_map():
    return {"sigmoid": sigmoid, "relu": relu, "tanh": tanh}


def _derivative_map():
    return {
        "sigmoid": sigmoid_derivative,
        "relu": relu_derivative,
        "tanh": tanh_derivative,
    }


def forward_propagation(X, parameters, activation="sigmoid"):
    """Compute class probabilities and cache every pre-activation.

    X has shape (n_features, m). Hidden layers share one activation.
    The output layer is always softmax, so the result has shape (n_classes, m).
    """
    hidden = _activation_map()[activation]
    caches = []
    activated = X
    n_layers = len(parameters) // 2
    for layer in range(1, n_layers):
        weights = parameters[f"W{layer}"]
        bias = parameters[f"b{layer}"]
        pre_activation = weights @ activated + bias
        caches.append((activated, pre_activation, weights, bias))
        activated = hidden(pre_activation)
    weights = parameters[f"W{n_layers}"]
    bias = parameters[f"b{n_layers}"]
    pre_activation = weights @ activated + bias
    caches.append((activated, pre_activation, weights, bias))
    return softmax(pre_activation), caches


def compute_loss(Y_hat, Y, parameters=None, l2_lambda=0.0):
    """Mean cross-entropy, with an optional L2 penalty on weights only.

    The penalty is lambda / (2m) times the sum of squared weights.
    """
    m = Y.shape[1]
    loss = -np.sum(Y * np.log(np.maximum(Y_hat, 1e-12))) / m
    if l2_lambda and parameters is not None:
        penalty = 0.0
        n_layers = len(parameters) // 2
        for layer in range(1, n_layers + 1):
            penalty += np.sum(parameters[f"W{layer}"] ** 2)
        loss += (l2_lambda / (2.0 * m)) * penalty
    return float(loss)


def backward_propagation(Y_hat, Y, caches, activation="sigmoid", l2_lambda=0.0):
    """Chain-rule gradients of the mean cross-entropy loss.

    Softmax and cross-entropy combine into dZ = Y_hat - Y at the output.
    Hidden layers multiply the incoming gradient by g'(Z). The L2 term adds
    (lambda / m) * W to each weight gradient. Biases are not regularized.
    """
    grads = {}
    m = Y.shape[1]
    derivative = _derivative_map()[activation]
    n_layers = len(caches)

    activated_prev, _, weights, _ = caches[-1]
    dZ = Y_hat - Y
    grads[f"dW{n_layers}"] = (dZ @ activated_prev.T) / m + (l2_lambda / m) * weights
    grads[f"db{n_layers}"] = np.sum(dZ, axis=1, keepdims=True) / m
    dA = weights.T @ dZ

    for layer in range(n_layers - 1, 0, -1):
        activated_prev, pre_activation, weights, _ = caches[layer - 1]
        dZ = dA * derivative(pre_activation)
        grads[f"dW{layer}"] = (dZ @ activated_prev.T) / m + (l2_lambda / m) * weights
        grads[f"db{layer}"] = np.sum(dZ, axis=1, keepdims=True) / m
        if layer > 1:
            dA = weights.T @ dZ
    return grads


def update_parameters(parameters, grads, learning_rate, velocity=None, momentum=0.0):
    """Mini-batch step. momentum=0 is plain gradient descent.

    Polyak momentum stores v = momentum * v + gradient, then moves
    each parameter by -learning_rate * v.
    """
    if velocity is None:
        velocity = {key: np.zeros_like(value) for key, value in parameters.items()}
    n_layers = len(parameters) // 2
    for layer in range(1, n_layers + 1):
        for kind in ("W", "b"):
            key = f"{kind}{layer}"
            velocity[key] = momentum * velocity[key] + grads[f"d{key}"]
            parameters[key] = parameters[key] - learning_rate * velocity[key]
    return parameters, velocity


def predict(X, parameters, activation="sigmoid"):
    """Return integer class predictions. X is (n_features, m)."""
    probabilities, _ = forward_propagation(X, parameters, activation)
    return np.argmax(probabilities, axis=0)


def evaluate(X, y, parameters, activation="sigmoid", class_names=None):
    """Accuracy, classification report, confusion matrix, and predictions."""
    predictions = predict(X, parameters, activation)
    accuracy = float(accuracy_score(y, predictions))
    names = class_names or [str(i) for i in range(N_CLASSES)]
    report = classification_report(
        y,
        predictions,
        labels=list(range(len(names))),
        target_names=names,
        digits=3,
        zero_division=0,
    )
    matrix = confusion_matrix(y, predictions, labels=list(range(len(names))))
    return accuracy, report, matrix, predictions


def gradient_check(
    X,
    Y,
    layer_dims,
    activation="sigmoid",
    l2_lambda=0.0,
    epsilon=1e-5,
    seed=SEED,
):
    """Max and median relative error between analytic and central differences."""
    parameters = initialize_parameters(layer_dims, activation=activation, seed=seed)
    probabilities, caches = forward_propagation(X, parameters, activation)
    grads = backward_propagation(probabilities, Y, caches, activation, l2_lambda)
    errors = []
    for key, value in parameters.items():
        analytical = grads["d" + key]
        if analytical.shape != value.shape:
            raise ValueError(f"Gradient shape mismatch for {key}.")
        for index in np.ndindex(value.shape):
            original = value[index]
            value[index] = original + epsilon
            plus, _ = forward_propagation(X, parameters, activation)
            loss_plus = compute_loss(plus, Y, parameters, l2_lambda)
            value[index] = original - epsilon
            minus, _ = forward_propagation(X, parameters, activation)
            loss_minus = compute_loss(minus, Y, parameters, l2_lambda)
            value[index] = original
            numerical = (loss_plus - loss_minus) / (2.0 * epsilon)
            denom = abs(numerical) + abs(float(analytical[index])) + 1e-12
            errors.append(abs(numerical - float(analytical[index])) / denom)
    errors = np.asarray(errors)
    return float(np.max(errors)), float(np.median(errors))


def train(
    X,
    Y,
    X_val,
    Y_val,
    layer_dims,
    activation="sigmoid",
    learning_rate=LEARNING_RATE,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    l2_lambda=0.0,
    momentum=0.0,
    patience=PATIENCE,
    seed=SEED,
    verbose=False,
):
    """Mini-batch gradient descent with validation early stopping.

    The checkpoint is the best validation accuracy. On this small validation
    set, accuracy moves in coarse steps, so a tied accuracy with a lower
    validation loss also counts as improvement. Patience is the number of
    epochs allowed without either kind of improvement. X is (n_features, m)
    and Y is one-hot with shape (n_classes, m).
    """
    if X.shape[0] != layer_dims[0] or Y.shape[0] != layer_dims[-1]:
        raise ValueError("layer_dims do not match the data shapes.")
    rng = np.random.default_rng(seed)
    parameters = initialize_parameters(layer_dims, activation=activation, seed=seed)
    velocity = None
    m = X.shape[1]
    y_train = np.argmax(Y, axis=0)
    y_val = np.argmax(Y_val, axis=0)
    history = {"epoch": [], "loss": [], "train_acc": [], "val_acc": []}
    best_val = -1.0
    best_val_loss = np.inf
    best_epoch = 0
    best_params = None
    wait = 0
    stopped_epoch = 0
    diverged = False

    for epoch in range(1, epochs + 1):
        order = rng.permutation(m)
        for start in range(0, m, batch_size):
            batch = order[start : start + batch_size]
            probabilities, caches = forward_propagation(X[:, batch], parameters, activation)
            grads = backward_propagation(
                probabilities, Y[:, batch], caches, activation, l2_lambda
            )
            parameters, velocity = update_parameters(
                parameters, grads, learning_rate, velocity, momentum
            )

        probabilities, _ = forward_propagation(X, parameters, activation)
        loss = compute_loss(probabilities, Y)
        if not np.isfinite(loss) or not _parameters_finite(parameters):
            diverged = True
            break

        train_acc = float(np.mean(np.argmax(probabilities, axis=0) == y_train))
        val_probabilities, _ = forward_propagation(X_val, parameters, activation)
        val_loss = compute_loss(val_probabilities, Y_val)
        val_acc = float(np.mean(np.argmax(val_probabilities, axis=0) == y_val))
        history["epoch"].append(epoch)
        history["loss"].append(loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        stopped_epoch = epoch

        improved = False
        if val_acc > best_val:
            best_val = val_acc
            best_val_loss = val_loss
            improved = True
        elif val_acc >= best_val and val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            improved = True
        if improved:
            best_epoch = epoch
            best_params = {key: value.copy() for key, value in parameters.items()}
            wait = 0
        else:
            wait += 1

        if verbose and (epoch == 1 or epoch % 50 == 0):
            print(
                f"Epoch {epoch:4d} | loss {loss:.4f} | "
                f"train acc {train_acc:.3f} | val acc {val_acc:.3f}",
                flush=True,
            )
        if wait >= patience:
            if verbose:
                print(
                    f"Early stopping at epoch {epoch}. "
                    f"Best validation accuracy {best_val:.3f} at epoch {best_epoch}.",
                    flush=True,
                )
            break

    if best_params is None:
        best_params = {key: value.copy() for key, value in parameters.items()}
        best_val = float("nan")
    return {
        "parameters": best_params,
        "history": history,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_val,
        "stopped_epoch": stopped_epoch,
        "diverged": diverged,
    }


def _parameters_finite(parameters):
    return all(np.isfinite(value).all() for value in parameters.values())


def _save_figure(fig, name):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_eda_plots(frame, feature_names, class_names):
    """Save histograms, a pair plot, and the feature-correlation heatmap."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    palette = dict(zip(class_names, CLASS_COLORS))

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.2))
    for ax, feature in zip(axes.ravel(), feature_names):
        for name in class_names:
            subset = frame.loc[frame["species"] == name, feature]
            ax.hist(subset, bins=12, alpha=0.55, label=name, color=palette[name])
        ax.set_xlabel(feature)
        ax.set_ylabel("Count")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Iris feature histograms by species")
    fig.tight_layout()
    _save_figure(fig, "feature_histograms.png")

    pair_frame = frame.copy()
    grid = sns.pairplot(
        pair_frame,
        hue="species",
        palette=palette,
        diag_kind="hist",
        height=1.7,
        plot_kws={"alpha": 0.75, "s": 18, "edgecolor": "none"},
    )
    grid.fig.suptitle("Iris feature pair plot", y=1.02)
    grid.savefig(FIGURE_DIR / "pair_plot.png", dpi=150, bbox_inches="tight")
    plt.close(grid.fig)

    correlation = frame[feature_names].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title("Feature correlation heatmap")
    fig.tight_layout()
    _save_figure(fig, "correlation_heatmap.png")
    return correlation


def plot_results(
    history,
    best_epoch,
    matrix,
    class_names,
    X_train,
    y_train,
    X_test,
    y_test,
    parameters,
    activation,
):
    """Save loss, accuracy, confusion-matrix, and PCA decision-boundary plots.

    Feature matrices are (n_features, m). The decision boundary is drawn in
    the training PCA plane and inverse-transformed before prediction.
    """
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(history["epoch"], history["loss"], color="#4C78A8", label="Training loss")
    ax.axvline(best_epoch, color="#666666", linestyle="--", linewidth=1, label="Best epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Training loss")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    _save_figure(fig, "loss_curve.png")

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.plot(history["epoch"], history["train_acc"], label="Training accuracy")
    ax.plot(history["epoch"], history["val_acc"], label="Validation accuracy")
    ax.axvline(best_epoch, color="#666666", linestyle="--", linewidth=1, label="Best epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Training and validation accuracy")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    _save_figure(fig, "accuracy_curves.png")

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Test confusion matrix")
    fig.tight_layout()
    _save_figure(fig, "confusion_matrix.png")

    explained = _plot_decision_boundary(
        X_train, y_train, X_test, y_test, parameters, activation, class_names
    )
    return explained


def _plot_decision_boundary(
    X_train, y_train, X_test, y_test, parameters, activation, class_names
):
    pca = PCA(n_components=2, random_state=SEED)
    train_2d = pca.fit_transform(X_train.T)
    test_2d = pca.transform(X_test.T)
    stacked = np.vstack([train_2d, test_2d])
    margin = 0.6
    x_min, x_max = stacked[:, 0].min() - margin, stacked[:, 0].max() + margin
    y_min, y_max = stacked[:, 1].min() - margin, stacked[:, 1].max() + margin
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    restored = pca.inverse_transform(grid)
    regions = predict(restored.T, parameters, activation).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.contourf(
        xx,
        yy,
        regions,
        levels=[-0.5, 0.5, 1.5, 2.5],
        colors=["#D6E3F0", "#F8DFC4", "#D7EEDB"],
        alpha=0.95,
    )
    for class_id, name in enumerate(class_names):
        train_mask = y_train == class_id
        test_mask = y_test == class_id
        ax.scatter(
            train_2d[train_mask, 0],
            train_2d[train_mask, 1],
            s=26,
            color=CLASS_COLORS[class_id],
            label=name,
            alpha=0.9,
        )
        ax.scatter(
            test_2d[test_mask, 0],
            test_2d[test_mask, 1],
            s=42,
            color=CLASS_COLORS[class_id],
            edgecolors="black",
            linewidths=0.6,
        )
    variance = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({variance[0] * 100:.1f}% of variance)")
    ax.set_ylabel(f"PC2 ({variance[1] * 100:.1f}% of variance)")
    ax.set_title("PCA decision boundary (black edge = test)")
    ax.legend(frameon=False, title="True class")
    fig.tight_layout()
    _save_figure(fig, "decision_boundary.png")
    return variance


def _architecture(hidden):
    return "-".join(str(size) for size in (N_FEATURES, *hidden, N_CLASSES))


def _observation(config, val_acc, test_acc, best_epoch, stopped_epoch, diverged):
    """One-sentence note for the comparison table."""
    if config["role"] == "sklearn":
        return (
            "Same split, scaling, 4-8-6-3 architecture, SGD, and batch size. "
            "sklearn uses Glorot uniform initialization and its own shuffle."
        )
    if diverged and not np.isfinite(test_acc):
        return (
            f"Learning rate {config['learning_rate']:g} with {config['activation']} "
            "made the loss non-finite before a usable checkpoint."
        )

    role = config["role"]
    activation_name = {"sigmoid": "sigmoid", "relu": "ReLU", "tanh": "tanh"}[
        config["activation"]
    ]
    if role == "baseline":
        lead = "Required sigmoid network at learning rate 0.01"
    elif role == "l2":
        lead = "Required network with L2 penalty 0.01"
    elif role == "momentum":
        lead = "Required network with momentum 0.9"
    elif role == "small":
        lead = f"Single hidden layer of 4 {activation_name} units"
    elif role == "large":
        lead = f"Hidden layers 16-12-8 with {activation_name}"
    else:
        pretty = activation_name[0].upper() + activation_name[1:]
        lead = f"{pretty} units at learning rate {config['learning_rate']:g}"

    if not np.isfinite(test_acc):
        quality = "no finite test accuracy"
    elif test_acc >= 0.999:
        quality = "every test sample was classified correctly"
    elif test_acc >= 0.90:
        quality = f"test accuracy {test_acc * 100:.1f}%"
    else:
        quality = f"test accuracy {test_acc * 100:.1f}%, below the 90% target"

    if diverged:
        ending = "a later update was unstable, so the saved checkpoint is earlier"
    elif stopped_epoch < EPOCHS:
        ending = (
            f"best validation epoch {int(best_epoch)}, "
            f"early stop at epoch {int(stopped_epoch)}"
        )
    else:
        ending = "validation was still improving at epoch 1000"
    text = f"{lead}: {quality}; {ending}."
    return text[0].upper() + text[1:]


def _result_row(config, val_acc, test_acc, best_epoch, stopped_epoch, diverged):
    return {
        "configuration": config["configuration"],
        "learning rate": config["learning_rate"],
        "activation": config["activation"],
        "architecture": config["architecture"],
        "best validation accuracy": val_acc,
        "test accuracy": test_acc,
        "epochs to converge": best_epoch,
        "observations": _observation(
            config, val_acc, test_acc, best_epoch, stopped_epoch, diverged
        ),
    }


def _experiment_configs():
    hidden_options = (
        ("required", REQUIRED_HIDDEN),
        ("small", (4,)),
        ("large", (16, 12, 8)),
    )
    configs = []
    for role, hidden in hidden_options:
        for activation in ("sigmoid", "relu", "tanh"):
            for learning_rate in (0.001, 0.01, 0.1):
                is_baseline = (
                    role == "required"
                    and activation == "sigmoid"
                    and learning_rate == LEARNING_RATE
                )
                name = f"{activation}_lr{learning_rate:g}_{_architecture(hidden)}"
                configs.append(
                    {
                        "configuration": f"baseline_{name}" if is_baseline else name,
                        "learning_rate": learning_rate,
                        "activation": activation,
                        "architecture": _architecture(hidden),
                        "layer_dims": [N_FEATURES, *hidden, N_CLASSES],
                        "l2_lambda": 0.0,
                        "momentum": 0.0,
                        "verbose": is_baseline,
                        "role": "baseline" if is_baseline else role,
                    }
                )
    base = {
        "learning_rate": LEARNING_RATE,
        "activation": "sigmoid",
        "architecture": _architecture(REQUIRED_HIDDEN),
        "layer_dims": [N_FEATURES, *REQUIRED_HIDDEN, N_CLASSES],
        "verbose": False,
    }
    configs.append(
        {
            **base,
            "configuration": "bonus_l2_0.01_sigmoid_lr0.01_4-8-6-3",
            "l2_lambda": 0.01,
            "momentum": 0.0,
            "role": "l2",
        }
    )
    configs.append(
        {
            **base,
            "configuration": "bonus_momentum_0.9_sigmoid_lr0.01_4-8-6-3",
            "l2_lambda": 0.0,
            "momentum": 0.9,
            "role": "momentum",
        }
    )
    baseline = [cfg for cfg in configs if cfg["role"] == "baseline"]
    others = [cfg for cfg in configs if cfg["role"] != "baseline"]
    return baseline + others


def _train_sklearn(X_train, y_train, X_val, y_val, X_test, y_test):
    """MLPClassifier with the shared split and the baseline hyperparameters."""
    model = MLPClassifier(
        hidden_layer_sizes=REQUIRED_HIDDEN,
        activation="logistic",
        solver="sgd",
        alpha=0.0,
        batch_size=BATCH_SIZE,
        learning_rate="constant",
        learning_rate_init=LEARNING_RATE,
        momentum=0.0,
        nesterovs_momentum=False,
        max_iter=1,
        shuffle=True,
        random_state=np.random.RandomState(SEED),
        tol=0.0,
        n_iter_no_change=10**9,
        early_stopping=False,
    )
    best_val = -1.0
    best_val_loss = np.inf
    best_epoch = 0
    best_coefs = None
    best_intercepts = None
    wait = 0
    stopped_epoch = 0
    classes = np.array([0, 1, 2])
    try:
        for epoch in range(1, EPOCHS + 1):
            if epoch == 1:
                model.partial_fit(X_train, y_train, classes=classes)
            else:
                model.partial_fit(X_train, y_train)
            val_acc = float(accuracy_score(y_val, model.predict(X_val)))
            val_loss = float(log_loss(y_val, model.predict_proba(X_val), labels=classes))
            stopped_epoch = epoch
            improved = False
            if val_acc > best_val:
                best_val = val_acc
                best_val_loss = val_loss
                improved = True
            elif val_acc >= best_val and val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                improved = True
            if improved:
                best_epoch = epoch
                best_coefs = [coef.copy() for coef in model.coefs_]
                best_intercepts = [bias.copy() for bias in model.intercepts_]
                wait = 0
            else:
                wait += 1
            if wait >= PATIENCE:
                break
        model.coefs_ = best_coefs
        model.intercepts_ = best_intercepts
        test_acc = float(accuracy_score(y_test, model.predict(X_test)))
        diverged = False
    except ValueError:
        best_val = float("nan")
        test_acc = float("nan")
        best_epoch = 0
        diverged = True
    return best_val, test_acc, best_epoch, stopped_epoch, diverged


def run_experiments(X_train, Y_train, y_train, X_val, Y_val, y_val, X_test, y_test):
    """Train the comparison grid and write comparison_results.csv.

    Arrays passed here use the network layout: features by samples.
    y_* are integer labels. Returns the results table and the required model.
    """
    rows = []
    baseline = None
    configs = _experiment_configs()
    total = len(configs) + 1
    for index, config in enumerate(configs, start=1):
        print(f"[{index}/{total}] {config['configuration']}", flush=True)
        trained = train(
            X_train,
            Y_train,
            X_val,
            Y_val,
            config["layer_dims"],
            activation=config["activation"],
            learning_rate=config["learning_rate"],
            l2_lambda=config["l2_lambda"],
            momentum=config["momentum"],
            verbose=config["verbose"],
        )
        usable = _parameters_finite(trained["parameters"]) and not np.isnan(
            trained["best_val_accuracy"]
        )
        if usable:
            val_acc = float(trained["best_val_accuracy"])
            test_acc = float(
                accuracy_score(
                    y_test,
                    predict(X_test, trained["parameters"], config["activation"]),
                )
            )
        else:
            val_acc = float("nan")
            test_acc = float("nan")
        print(
            f"    val={val_acc:.4f} test={test_acc:.4f} "
            f"best_epoch={trained['best_epoch']} stopped={trained['stopped_epoch']}",
            flush=True,
        )
        rows.append(
            _result_row(
                config,
                val_acc,
                test_acc,
                trained["best_epoch"],
                trained["stopped_epoch"],
                trained["diverged"],
            )
        )
        if config["role"] == "baseline":
            baseline = trained
            baseline["activation"] = config["activation"]

    print(f"[{total}/{total}] sklearn_MLPClassifier_4-8-6-3", flush=True)
    sk_val, sk_test, sk_best, sk_stopped, sk_diverged = _train_sklearn(
        X_train.T, y_train, X_val.T, y_val, X_test.T, y_test
    )
    print(
        f"    val={sk_val:.4f} test={sk_test:.4f} "
        f"best_epoch={sk_best} stopped={sk_stopped}",
        flush=True,
    )
    rows.append(
        _result_row(
            {
                "configuration": "sklearn_MLPClassifier_4-8-6-3",
                "learning_rate": LEARNING_RATE,
                "activation": "sigmoid",
                "architecture": _architecture(REQUIRED_HIDDEN),
                "role": "sklearn",
            },
            sk_val,
            sk_test,
            sk_best,
            sk_stopped,
            sk_diverged,
        )
    )
    results = pd.DataFrame(rows)
    results.to_csv(CSV_PATH, index=False, float_format="%.4f")
    return results, baseline


def _one_hot(y, n_classes):
    encoded = np.zeros((n_classes, y.shape[0]))
    encoded[y, np.arange(y.shape[0])] = 1.0
    return encoded


def _fit_standardizer(X):
    """Train-set mean and population standard deviation. X is (m, n_features)."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean, std


def _check_gradients(X_train, Y_train):
    sample = slice(0, 8)
    layer_dims = [N_FEATURES, *REQUIRED_HIDDEN, N_CLASSES]
    print("Gradient check on 8 training samples:")
    for activation in ("sigmoid", "tanh", "relu"):
        for l2_lambda in (0.0, 0.1):
            if activation == "relu" and l2_lambda != 0.0:
                continue
            max_error, median_error = gradient_check(
                X_train[:, sample],
                Y_train[:, sample],
                layer_dims,
                activation=activation,
                l2_lambda=l2_lambda,
            )
            status = "pass" if max_error < 1e-4 else "check"
            print(
                f"  {activation:7s}  L2={l2_lambda:<4}  "
                f"max={max_error:.3e}  median={median_error:.3e}  {status}"
            )
            # ReLU is not differentiable at zero, so a kink can inflate one finite difference.
            if activation != "relu" and max_error > 1e-4:
                raise RuntimeError(
                    f"Gradient check failed for {activation} (max relative error {max_error:.3e})."
                )


def _print_summary(results, test_accuracy):
    ranked = results.dropna(subset=["test accuracy"]).sort_values(
        ["best validation accuracy", "test accuracy", "epochs to converge"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    best = ranked.iloc[0]
    print("\n" + "=" * 64)
    print(f"TEST ACCURACY (required NumPy MLP): {test_accuracy * 100:.2f}%")
    print(f"Best configuration: {best['configuration']}")
    print(f"  validation accuracy: {best['best validation accuracy']:.4f}")
    print(f"  test accuracy:       {best['test accuracy']:.4f}")
    print("Generated files:")
    for path in sorted(FIGURE_DIR.glob("*.png")):
        print(f"  figures/{path.name}")
    print("  comparison_results.csv")
    print("=" * 64)


def main():
    sns.set_theme(style="whitegrid", context="notebook")
    started = time.perf_counter()
    iris = load_iris()
    X = np.asarray(iris.data, dtype=float)
    y = np.asarray(iris.target, dtype=int)
    feature_names = list(iris.feature_names)
    class_names = [str(name) for name in iris.target_names]
    if X.shape != (150, 4) or len(np.unique(y)) != 3:
        raise RuntimeError("Unexpected Iris dataset shape.")

    print("Iris dataset: 150 samples, 4 features, 3 classes")
    print("Classes:", ", ".join(class_names))
    frame = pd.DataFrame(X, columns=feature_names)
    frame["species"] = pd.Categorical.from_codes(y, class_names)
    correlation = save_eda_plots(frame, feature_names, class_names)
    print("\nFeature correlation (Pearson):")
    print(correlation.round(3).to_string())

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )
    print(
        f"\nSplit sizes: train {len(y_train)}, validation {len(y_val)}, test {len(y_test)}"
    )
    print(
        "Class counts [setosa, versicolor, virginica]: "
        f"train {np.bincount(y_train).tolist()}, "
        f"val {np.bincount(y_val).tolist()}, "
        f"test {np.bincount(y_test).tolist()}"
    )

    # Fit the scaler on training rows only, then reuse those statistics.
    mean, std = _fit_standardizer(X_train)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    X_test = (X_test - mean) / std
    print(f"Train means after scaling: {np.round(X_train.mean(axis=0), 6)}")
    print(f"Train stds after scaling:  {np.round(X_train.std(axis=0), 6)}")

    X_train_col = X_train.T
    X_val_col = X_val.T
    X_test_col = X_test.T
    Y_train = _one_hot(y_train, N_CLASSES)
    Y_val = _one_hot(y_val, N_CLASSES)

    print()
    _check_gradients(X_train_col, Y_train)

    print("\nExperiments")
    results, baseline = run_experiments(
        X_train_col,
        Y_train,
        y_train,
        X_val_col,
        Y_val,
        y_val,
        X_test_col,
        y_test,
    )

    test_accuracy, report, matrix, _ = evaluate(
        X_test_col,
        y_test,
        baseline["parameters"],
        activation=baseline["activation"],
        class_names=class_names,
    )
    explained = plot_results(
        baseline["history"],
        baseline["best_epoch"],
        matrix,
        class_names,
        X_train_col,
        y_train,
        X_test_col,
        y_test,
        baseline["parameters"],
        baseline["activation"],
    )
    print(
        "\nPCA variance explained by the decision-boundary plane: "
        f"{explained[0] * 100:.1f}% + {explained[1] * 100:.1f}% "
        f"= {(explained.sum()) * 100:.1f}%"
    )
    print("\nClassification report (required model, test set):")
    print(report)
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")

    pd.set_option("display.max_colwidth", 88)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_rows", 40)
    print("\nComparison table:")
    print(results.to_string(index=False))
    _print_summary(results, test_accuracy)
    print(f"Runtime: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
