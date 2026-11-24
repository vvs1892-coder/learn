import numpy as np
import matplotlib.pyplot as plt


class MLP:
    def __init__(self, layer_sizes, activation="tanh", *, xavier_init=False):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.W, self.b = [], []
        self.Z_list, self.A_list = [], []
        self.dW_list, self.db_list = [], []
        self.eps = 1e-8
        self.GW, self.Gb = [], []

        for in_dim, out_dim in zip(layer_sizes[:-1], layer_sizes[1:]):
            scale = np.sqrt(2 / (in_dim + out_dim)) if xavier_init else 0.1
            self.W.append(np.random.randn(in_dim, out_dim) * scale)
            self.b.append(np.zeros((1, out_dim)))
            self.GW.append(np.zeros_like(self.W[-1]))
            self.Gb.append(np.zeros_like(self.b[-1]))

    def _sigmoid(self, Z):
        return 1 / (1 + np.exp(-Z))

    def _activate(self, Z):
        if self.activation == "sigmoid":
            return self._sigmoid(Z)
        if self.activation == "relu":
            return np.maximum(0, Z)
        if self.activation == "tanh":
            return np.tanh(Z)
        raise ValueError(self.activation)

    def _dactivate(self, Z):
        if self.activation == "sigmoid":
            s = self._sigmoid(Z)
            return s * (1 - s)
        if self.activation == "relu":
            return (Z > 0).astype(float)
        if self.activation == "tanh":
            return 1 - np.tanh(Z) ** 2
        raise ValueError(self.activation)

    def forward(self, X):
        A = X
        self.Z_list, self.A_list = [], [A]

        for i, (weights, bias) in enumerate(zip(self.W, self.b)):
            Z = A @ weights + bias
            self.Z_list.append(Z)
            A = self._activate(Z) if i < len(self.W) - 1 else Z
            self.A_list.append(A)

        return A

    def mse(self, y_pred, y_true):
        return np.mean((y_pred - y_true) ** 2)

    def backward(self, y_true):
        y_pred = self.A_list[-1]
        if y_true.shape != y_pred.shape:
            raise ValueError("Формы y_true и предсказания должны совпадать")

        delta = 2 * (y_pred - y_true) / y_pred.size
        self.dW_list, self.db_list = [], []

        for layer in range(len(self.W) - 1, -1, -1):
            if layer < len(self.W) - 1:
                delta = (delta @ self.W[layer + 1].T) * self._dactivate(
                    self.Z_list[layer]
                )

            dW = self.A_list[layer].T @ delta
            db = np.sum(delta, axis=0, keepdims=True)
            self.dW_list.insert(0, dW)
            self.db_list.insert(0, db)

    def update_params(self, lr):
        for i in range(len(self.W)):
            self.W[i] -= lr * self.dW_list[i]
            self.b[i] -= lr * self.db_list[i]

    def update_adagrad(self, lr):
        for i in range(len(self.W)):
            dW, db = self.dW_list[i], self.db_list[i]

            self.GW[i] += dW ** 2
            self.Gb[i] += db ** 2

            adjusted_lr_w = lr / (np.sqrt(self.GW[i]) + self.eps)
            adjusted_lr_b = lr / (np.sqrt(self.Gb[i]) + self.eps)
            self.W[i] -= adjusted_lr_w * dW
            self.b[i] -= adjusted_lr_b * db


def train_step_decay(model, X, y):
    lr = 0.01
    for epoch in range(1, 5001):
        model.forward(X)
        model.backward(y)
        model.update_params(lr)

        if epoch % 500 == 0:
            lr *= 0.5


def train_reduce_on_plateau(model, update, X_train, y_train, X_val, y_val, epochs):
    lr = 0.01
    patience = 20
    best_val_loss = np.inf
    wait = 0
    train_history, val_history = [], []

    for _ in range(epochs):
        preds_train = model.forward(X_train)
        train_history.append(model.mse(preds_train, y_train))

        model.backward(y_train)
        update(lr)

        val_loss = model.mse(model.forward(X_val), y_val)
        val_history.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                lr *= 0.5
                wait = 0

    return train_history, val_history


def main():
    # Те же данные, разбиение и настройки, что в упражнениях.
    np.random.seed(0)
    X = np.linspace(-2 * np.pi, 2 * np.pi, 300)[:, None]
    y_clean = np.sin(X)
    y = y_clean + 0.1 * np.random.randn(*X.shape)

    step_model = MLP([1, 50, 1], activation="tanh")
    train_step_decay(step_model, X, y)

    np.random.seed(0)
    perm = np.random.permutation(len(X))
    split = int(0.8 * len(X))
    train_idxs, val_idxs = perm[:split], perm[split:]
    X_train, y_train = X[train_idxs], y[train_idxs]
    X_val, y_val = X[val_idxs], y[val_idxs]

    plateau_model = MLP([1, 50, 1], activation="tanh")
    train_reduce_on_plateau(
        plateau_model, plateau_model.update_params, X_train, y_train, X_val, y_val,
        epochs=5000,
    )

    np.random.seed(0)
    adagrad_model = MLP([1, 50, 1], activation="tanh", xavier_init=True)
    train_history, val_history = train_reduce_on_plateau(
        adagrad_model, adagrad_model.update_adagrad, X_train, y_train, X_val, y_val,
        epochs=2500,
    )

    fig, (ax_loss, ax_fit) = plt.subplots(1, 2, figsize=(13, 4.5))
    epochs = range(1, len(train_history) + 1)
    ax_loss.plot(epochs, train_history, label="Обучение")
    ax_loss.plot(epochs, val_history, label="Валидация")
    ax_loss.set(title="MSE при обучении AdaGrad", xlabel="Эпоха", ylabel="MSE")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    x = X.ravel()
    ax_fit.scatter(x, y.ravel(), s=8, alpha=0.3, color="gray", label="Данные с шумом")
    ax_fit.plot(x, y_clean.ravel(), "k--", label="Чистый синус")

    print("MSE относительно чистого синуса")
    for label, model in [
        ("Step decay", step_model),
        ("Reduce on Plateau", plateau_model),
        ("AdaGrad + Reduce on Plateau", adagrad_model),
    ]:
        preds = model.forward(X)
        print(f"{label}: {model.mse(preds, y_clean):.6f}")
        ax_fit.plot(x, preds.ravel(), label=label)

    print(f"Валидационная MSE AdaGrad: {val_history[-1]:.6f}")
    ax_fit.set(title="Сравнение аппроксимаций", xlabel="x", ylabel="y")
    ax_fit.legend(fontsize=8, ncol=2, loc="upper center")
    ax_fit.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
