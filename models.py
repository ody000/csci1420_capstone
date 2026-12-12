'''
The file that contains all models used in evaluating the project.
Each model is defined as a separate class.
Chose to implement models in the same file for simplicity and ease of access.

Every model shares the interface used in the homeworks, including train(X, Y), predict(X), predict_score(X), and accuracy(X, Y).
'''

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from sklearn import svm


# Helper functions
# ----------------------------------------------------------------------------------------

def sigmoid(a: np.ndarray) -> np.ndarray:
    """
    Numerically stable sigmoid, sigma(a) = 1 / (1 + exp(-a))

    Parameters
    ----------
    a : np.ndarray
        A Numpy array.

    Returns
    -------
    np.ndarray
        Sigmoid function evaluation on a.
    """
    return np.where(a > 0, 1 / (1 + np.exp(-np.abs(a))), np.exp(-np.abs(a)) / (1 + np.exp(-np.abs(a))))


def sigmoid_derivative(a: np.ndarray) -> np.ndarray:
    """
    First derivative of the sigmoid function with respect to a (hw09)
    """
    s = sigmoid(a)
    return s * (1 - s)


def relu(a: np.ndarray) -> np.ndarray:
    """
    ReLU applied component-wise.
    """
    return np.maximum(0, a)


def relu_derivative(a: np.ndarray) -> np.ndarray:
    """
    Derivative of ReLU (taken to be 0 at a = 0).
    """
    return (a > 0).astype(float)


def balanced_sample_weights(Y: np.ndarray) -> np.ndarray:
    """
    Per-example weights that give each class the same total weight, so the minority class
    (healthy controls) is not ignored. Weights average to 1 over the dataset.

    Parameters
    ----------
    Y : np.ndarray
        1D array of labels in {0, 1}.

    Returns
    -------
    np.ndarray
        1D array of weights, w_i = n / (2 * n_{class of i}).
    """
    n = len(Y)
    n_pos = max(np.sum(Y == 1), 1)
    n_neg = max(np.sum(Y == 0), 1)
    return np.where(Y == 1, n / (2 * n_pos), n / (2 * n_neg))


def log_loss(probs: np.ndarray, Y: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    """
    (Weighted) mean binary cross-entropy between predicted probabilities and labels in {0, 1}.
    """
    probs = np.clip(probs, 1e-12, 1 - 1e-12)
    losses = -(Y * np.log(probs) + (1 - Y) * np.log(1 - probs))
    if weights is None:
        return float(np.mean(losses))
    return float(np.sum(weights * losses) / np.sum(weights))



# Model 1: trivial baseline
# -----------------------------------------------------------------

class MajorityBaseline:
    """
    Always predicts the majority class of the training set. Its
    ROC-AUC is 0.5 and its balanced accuracy is 0.5 by construction.
    """

    def __init__(self) -> None:
        self.majority = None

    def train(self, X: np.ndarray, Y: np.ndarray) -> None:
        self.majority = int(np.mean(Y) >= 0.5)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], self.majority, dtype=int)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        return np.full(X.shape[0], float(self.majority))

    def accuracy(self, X: np.ndarray, Y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == Y))





# Model 2: regularized logistic regression
# Much code draws from hw04
# ---------------------------------------------------------------------------

class RegularizedLogisticRegression:
    r"""
    Minimizes the class-weighted log loss plus a penalty on the weights

    What's new here:
      - optional L1 penalty, applied with a proximal (soft-thresholding) step after each update
      - class weights for balancing the AD / HC imbalance
      - vectorized mini-batch gradient, larger learning rate (features are standardized)
      - the bias is excluded from the penalty
    """

    def __init__(
        self,
        lmbda: float = 0.01,
        penalty: str = "l2",
        l1_ratio: float = 0.5,
        learning_rate: float = 0.05,
        num_epochs: int = 500,
        batch_size: int = 16,
        balanced: bool = True,
    ) -> None:
        """
        Attributes
        ----------
        lmbda : float
            Regularization constant.
        penalty : str
            "l2" (Tikhonov, as in hw04), "l1" (lasso), or "elastic" (both).
        l1_ratio : float
            For "elastic" only: penalty = lmbda * (l1_ratio * ||w||_1 + (1 - l1_ratio) * ||w||_2^2).
        learning_rate : float
            Learning rate (alpha).
        num_epochs : int
            Maximum number of epochs to train for.
        batch_size : int
            Batch size in training.
        balanced : bool
            Whether to weight examples so both classes count equally.
        weights : np.ndarray
            The weights of the model (last entry is the bias).
        """
        self.lmbda = lmbda
        self.penalty = penalty
        self.l1_ratio = l1_ratio
        self.learningRate = learning_rate
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.balanced = balanced
        self.weights = None

    def train(self, X: np.ndarray, Y: np.ndarray) -> None:
        """
        Train the model with mini-batch stochastic gradient descent, as in hw04.

        Parameters
        ----------
        X : np.ndarray
            A 2D Numpy array where each row contains an example, padded by 1 column for the bias.
        Y : np.ndarray
            A 1D Numpy array containing the corresponding labels (0 or 1) for each example.
        """
        n, d = X.shape
        self.weights = np.zeros(d)
        sample_w = balanced_sample_weights(Y) if self.balanced else np.ones(n)
        reg_mask = np.ones(d)
        reg_mask[-1] = 0  # do not regularize the bias column

        CONV_THRESHOLD = 1e-6
        L_0 = np.inf
        for _ in range(self.num_epochs):
            indices = np.random.permutation(n)  # shuffling
            for i in range(0, n, self.batch_size):
                batch = indices[i : i + self.batch_size]
                X_b, Y_b, w_b = X[batch], Y[batch], sample_w[batch]

                # gradient of the weighted log loss on the batch
                residual = sigmoid(X_b @ self.weights) - Y_b
                grad = X_b.T @ (w_b * residual) / len(batch)

                if self.penalty == "l2":
                    grad = grad + 2 * self.lmbda * reg_mask * self.weights
                    self.weights -= self.learningRate * grad
                else:
                    # elastic net: the L2 part goes into the gradient (zero for pure L1)
                    l1_weight = 1.0 if self.penalty == "l1" else self.l1_ratio
                    grad = grad + 2 * self.lmbda * (1 - l1_weight) * reg_mask * self.weights
                    # proximal step for L1: gradient step, then soft-threshold the non-bias weights
                    self.weights -= self.learningRate * grad
                    shrink = self.learningRate * self.lmbda * l1_weight * reg_mask
                    self.weights = np.sign(self.weights) * np.maximum(np.abs(self.weights) - shrink, 0)

            L_1 = self.loss(X, Y)
            if abs(L_1 - L_0) < CONV_THRESHOLD:
                break
            L_0 = L_1

    def loss(self, X: np.ndarray, Y: np.ndarray) -> float:
        """
        Compute the regularized logistic loss for the current weights (unweighted log loss).
        """
        data_loss = log_loss(sigmoid(X @ self.weights), Y)
        w = self.weights[:-1]
        if self.penalty == "l2":
            return data_loss + self.lmbda * np.sum(w ** 2)
        if self.penalty == "elastic":
            return data_loss + self.lmbda * (self.l1_ratio * np.sum(np.abs(w)) + (1 - self.l1_ratio) * np.sum(w ** 2))
        return data_loss + self.lmbda * np.sum(np.abs(w))

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """
        Predicted probability P(y = 1 | x).
        """
        return sigmoid(X @ self.weights)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Compute predictions based on the learned parameters and examples X.
        """
        return (self.predict_score(X) >= 0.5).astype(int)

    def accuracy(self, X: np.ndarray, Y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == Y))




# Model 3: SVM from hw8
# ----------------------------------------------------------------------------------------

class KernelSVM:
    """
    Soft-margin SVM. Here we use the sklearn SVC implementation for simplicity...
    """

    def __init__(self, C: float = 1.0, kernel: str = "linear", gamma: str | float = "scale", balanced: bool = True) -> None:
        """
        Attributes
        ----------
        C : float
            Slack penalty (inverse regularization strength).
        kernel : str
            "linear" or "rbf".
        gamma : str or float
            RBF bandwidth parameter, gamma = 1 / (2 sigma^2). Ignored for the linear kernel.
        balanced : bool
            Whether to reweight the classes so both count equally.
        """
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.balanced = balanced
        self.SVM = None

    def train(self, X: np.ndarray, Y: np.ndarray) -> None:
        self.SVM = svm.SVC(
            C=self.C,
            kernel=self.kernel,
            gamma=self.gamma,
            class_weight="balanced" if self.balanced else None,
        )
        self.SVM.fit(X, Y)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """
        Signed distance-like score <w, psi(x)> + b from the decision function.
        """
        return self.SVM.decision_function(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.SVM.predict(X).astype(int)

    def accuracy(self, X: np.ndarray, Y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == Y))




# Model 4: two-layer NN 
# straight from nw9, but with some changes for classifier, and a regularizer
# ----------------------------------------------------------------------------------------

class TwoLayerNN:
    """
      - sigmoid output and (class-weighted) binary cross-entropy loss instead of a linear
        output with squared loss, since the task is classification
      - L2 weight decay (lmbda * ||W||^2 on both weight matrices, not on biases)
      - mini-batches (batch_size = 1 recovers the hw09 per-example SGD)
    """

    def __init__(
        self,
        hidden_size: int,
        learning_rate: float = 0.01,
        lmbda: float = 0.001,
        epochs: int = 100,
        batch_size: int = 8,
        activation: Callable = sigmoid,
        activation_derivative: Callable = sigmoid_derivative,
        balanced: bool = True,
        dropout: float = 0.0,
        early_stopping: bool = False,
        patience: int = 20,
        val_fraction: float = 0.2,
    ):
        """
        Constructor for a two layer neural network.

        Parameters
        ----------
        hidden_size : int
            The hidden size of the network.
        learning_rate : float
            The learning rate to use for SGD.
        lmbda : float
            L2 weight-decay constant.
        epochs : int
            The number of times to pass through the dataset.
        batch_size : int
            Mini-batch size.
        activation : Callable, default=sigmoid
            The activation function applied after the first layer.
        activation_derivative : Callable, default=sigmoid_derivative
            The derivative of the activation function. Used for training.
        balanced : bool
            Whether to weight examples so both classes count equally.
        dropout : float
            Probability of dropping each hidden unit during training (0 = no dropout).
        early_stopping : bool
            If True, hold out val_fraction of the training data (stratified), stop once the
            validation loss has not improved for `patience` epochs, and keep the best weights.
        patience : int
            Epochs without improvement before stopping.
        val_fraction : float
            Fraction of each class held out for early stopping.
        """
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.lmbda = lmbda
        self.epochs = epochs
        self.batch_size = batch_size
        self.activation = activation
        self.activation_derivative = activation_derivative
        self.balanced = balanced
        self.dropout = dropout
        self.early_stopping = early_stopping
        self.patience = patience
        self.val_fraction = val_fraction
        self.mask = None  # dropout mask of the most recent batch

        # initialized in train()
        self.W01 = None
        self.b1 = None
        self.W12 = None
        self.b2 = None

        # outputs of each layer (for the most recent batch)
        self.a1 = None
        self.o1 = None
        self.a2 = None
        self.o2 = None

    def train(self, X: np.ndarray, Y: np.ndarray, print_loss: bool = False) -> None:
        """
        Trains the TwoLayerNN with mini-batch SGD using backpropagation.

        Parameters
        ----------
        X : np.ndarray
            2D Numpy array, each row representing one example.
        Y : np.ndarray
            1D Numpy array of labels in {0, 1}.
        print_loss : bool
            If True, print the loss after each epoch.
        """
        n, input_size = X.shape
        # Scale by 1/sqrt(fan-in) so activations start unsaturated (as in hw09)
        self.W01 = np.random.uniform(-1, 1, size=(self.hidden_size, input_size)) / np.sqrt(input_size)
        self.b1 = np.zeros(self.hidden_size)
        self.W12 = np.random.uniform(-1, 1, size=(1, self.hidden_size)) / np.sqrt(self.hidden_size)
        self.b2 = np.zeros(1)
        sample_w = balanced_sample_weights(Y) if self.balanced else np.ones(n)

        train_idx, val_idx = np.arange(n), None
        if self.early_stopping:
            # hold out a stratified fraction of the training data to decide when to stop
            val_idx = np.concatenate([
                np.random.permutation(np.where(Y == c)[0])[: max(1, int(round(self.val_fraction * np.sum(Y == c))))]
                for c in (0, 1)
            ])
            train_idx = np.setdiff1d(np.arange(n), val_idx)
        best_loss, best_params, wait = np.inf, None, 0

        for epoch in range(self.epochs):
            indices = np.random.permutation(train_idx)
            for i in range(0, len(indices), self.batch_size):
                batch = indices[i : i + self.batch_size]
                self.forward_pass(X[batch])
                self.backward_pass(X[batch], Y[batch], sample_w[batch])

            if print_loss:
                print("Epoch: {} | Loss: {}".format(epoch, self.loss(X, Y)))

            if self.early_stopping:
                val_loss = log_loss(self.predict_score(X[val_idx]), Y[val_idx], sample_w[val_idx])
                if val_loss < best_loss - 1e-6:
                    best_loss, wait = val_loss, 0
                    best_params = (self.W01.copy(), self.b1.copy(), self.W12.copy(), self.b2.copy())
                else:
                    wait += 1
                    if wait >= self.patience:
                        break

        if best_params is not None:
            self.W01, self.b1, self.W12, self.b2 = best_params

    def forward_pass(self, X: np.ndarray) -> None:
        """
        Computes the outputs of the network for a batch X (one example per row) and stores the
        pre-activations in self.a* and the post-activations in self.o*.
        """
        self.a1 = X @ self.W01.T + self.b1          # (batch, hidden)
        self.o1 = self.activation(self.a1)
        if self.dropout > 0:
            # inverted dropout on the hidden layer (forward_pass is only used during training)
            self.mask = (np.random.rand(*self.o1.shape) >= self.dropout) / (1 - self.dropout)
            self.o1 = self.o1 * self.mask
        self.a2 = self.o1 @ self.W12.T + self.b2    # (batch, 1)
        self.o2 = sigmoid(self.a2)

    def backprop(
        self, X: np.ndarray, Y: np.ndarray, w: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Gradients of the weighted batch cross-entropy plus weight decay with respect to each
        layer, using values saved by forward_pass.

        Returns
        -------
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
            (W12_grad, b2_grad, W01_grad, b1_grad)
        """
        m = X.shape[0]
        # for sigmoid output + cross-entropy, dL/da2 = o2 - y
        delta2 = (self.o2[:, 0] - Y) * w / m                                  # (batch,)
        W12_grad = delta2[np.newaxis, :] @ self.o1 + 2 * self.lmbda * self.W12  # (1, hidden)
        b2_grad = np.array([np.sum(delta2)])                                   # (1,)
        delta1 = np.outer(delta2, self.W12[0]) * self.activation_derivative(self.a1)  # (batch, hidden)
        if self.dropout > 0:
            delta1 = delta1 * self.mask  # dropped units pass no gradient
        W01_grad = delta1.T @ X + 2 * self.lmbda * self.W01                    # (hidden, input)
        b1_grad = np.sum(delta1, axis=0)                                       # (hidden,)
        return W12_grad, b2_grad, W01_grad, b1_grad

    def backward_pass(self, X: np.ndarray, Y: np.ndarray, w: np.ndarray) -> None:
        """
        Computes the gradients with self.backprop and takes one gradient step.
        Should only be called after self.forward_pass.
        """
        W12_grad, b2_grad, W01_grad, b1_grad = self.backprop(X, Y, w)
        self.W12 -= self.learning_rate * W12_grad
        self.b2 -= self.learning_rate * b2_grad
        self.W01 -= self.learning_rate * W01_grad
        self.b1 -= self.learning_rate * b1_grad

    def loss(self, X: np.ndarray, Y: np.ndarray) -> float:
        """
        Mean binary cross-entropy on (X, Y) plus the weight-decay penalty.
        """
        return log_loss(self.predict_score(X), Y) + self.lmbda * (np.sum(self.W01 ** 2) + np.sum(self.W12 ** 2))

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """
        Predicted probability P(y = 1 | x).
        """
        a1 = X @ self.W01.T + self.b1
        return sigmoid(self.activation(a1) @ self.W12.T + self.b2)[:, 0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_score(X) >= 0.5).astype(int)

    def accuracy(self, X: np.ndarray, Y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == Y))
