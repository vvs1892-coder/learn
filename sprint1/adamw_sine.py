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
        self.weight_decay = 1e-4
        self.iterations = 0
        self.beta1, self.beta2 = 0.9, 0.999
        self.mW, self.vW, self.mb, self.vb = [], [], [], []

        for in_dim, out_dim in zip(layer_sizes[:-1], layer_sizes[1:]):
            scale = np.sqrt(2 / (in_dim + out_dim)) if xavier_init else 0.1
            self.W.append(np.random.randn(in_dim, out_dim) * scale)
            self.b.append(np.zeros((1, out_dim)))
            self.mW.append(np.zeros_like(self.W[-1]))
            self.vW.append(np.zeros_like(self.W[-1]))
            self.mb.append(np.zeros_like(self.b[-1]))
            self.vb.append(np.zeros_like(self.b[-1]))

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

    def mse(self, y_pred, y_true):
        return np.mean((y_pred - y_true) ** 2)

    def forward(self, X):
        A = X
        self.Z_list, self.A_list = [], [A]

        for i in range(len(self.W)):
            Z = A.dot(self.W[i]) + self.b[i]
            self.Z_list.append(Z)
            A = self._activate(Z) if i < len(self.W) - 1 else Z
            self.A_list.append(A)

        return A

    def backward(self, y_true):
        aL = self.A_list[-1]
        if y_true.shape != aL.shape:
            raise ValueError("Формы y_true и предсказания должны совпадать")

        m = y_true.shape[0]
        delta = 2 * (aL - y_true) / m
        # np.mean усредняет ошибку и по выходам, если их несколько.
        delta /= aL.shape[1]

        a_prev = self.A_list[-2]
        dW = a_prev.T.dot(delta)
        db = np.sum(delta, axis=0, keepdims=True)
        self.dW_list, self.db_list = [dW], [db]

        for l in range(len(self.layer_sizes) - 2, 0, -1):
            z = self.Z_list[l - 1]
            a_prev = self.A_list[l - 1]
            W_next = self.W[l]

            delta = delta.dot(W_next.T) * self._dactivate(z)
            dW = a_prev.T.dot(delta)
            db = np.sum(delta, axis=0, keepdims=True)

            self.dW_list.insert(0, dW)
            self.db_list.insert(0, db)

    def update_adamw(self, lr):
        self.iterations += 1
        correction1 = 1 - self.beta1 ** self.iterations
        correction2 = 1 - self.beta2 ** self.iterations

        for i in range(len(self.W)):
            dW, db = self.dW_list[i], self.db_list[i]

            # Отдельное затухание весов.
            self.W[i] *= 1 - lr * self.weight_decay

            self.mW[i] = self.beta1 * self.mW[i] + (1 - self.beta1) * dW
            self.vW[i] = self.beta2 * self.vW[i] + (1 - self.beta2) * dW ** 2
            self.mb[i] = self.beta1 * self.mb[i] + (1 - self.beta1) * db
            self.vb[i] = self.beta2 * self.vb[i] + (1 - self.beta2) * db ** 2

            mW_hat, vW_hat = self.mW[i] / correction1, self.vW[i] / correction2
            mb_hat, vb_hat = self.mb[i] / correction1, self.vb[i] / correction2
            self.W[i] -= lr * mW_hat / (np.sqrt(vW_hat) + self.eps)
            self.b[i] -= lr * mb_hat / (np.sqrt(vb_hat) + self.eps)


# Generate the noisy sinusoid.
np.random.seed(0)
X_sin = np.linspace(-2 * np.pi, 2 * np.pi, 300)[:, None]
y_sin = np.sin(X_sin) + 0.1 * np.random.randn(*X_sin.shape)

# Split into training and validation sets.
np.random.seed(0)
perm = np.random.permutation(len(X_sin))
split = int(0.8 * len(X_sin))
train_idxs, val_idxs = perm[:split], perm[split:]
X_train_sin, y_train_sin = X_sin[train_idxs], y_sin[train_idxs]
X_val_sin, y_val_sin = X_sin[val_idxs], y_sin[val_idxs]

adamw_model = MLP([1, 50, 1], activation="tanh", xavier_init=True)

initial_lr = 0.01
lr = initial_lr
patience = 20
best_val_loss = np.inf
wait = 0
epochs = 500

adamw_train_loss_history = []
adamw_val_loss_history = []

for epoch in range(1, epochs + 1):
    preds_train = adamw_model.forward(X_train_sin)
    train_loss = adamw_model.mse(preds_train, y_train_sin)
    adamw_train_loss_history.append(train_loss)

    adamw_model.backward(y_train_sin)
    adamw_model.update_adamw(lr)

    preds_val = adamw_model.forward(X_val_sin)
    val_loss = adamw_model.mse(preds_val, y_val_sin)
    adamw_val_loss_history.append(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            lr *= 0.5
            wait = 0
            print(f"Epoch {epoch}: plateau, new lr={lr:.6g}")

    if epoch % 200 == 0 or epoch == epochs:
        print(f"Epoch {epoch}: train_loss={train_loss:.4f}, "
              f"val_loss={val_loss:.4f}, lr={lr:.6g}")

preds_all = adamw_model.forward(X_sin)
y_clean = np.sin(X_sin)
print(f"MSE относительно чистого синуса: {adamw_model.mse(preds_all, y_clean):.6f}")

x_order = np.argsort(X_sin.ravel())
x_sorted = X_sin.ravel()[x_order]
fig_adamw, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(X_sin.ravel(), y_sin.ravel(), s=10, alpha=0.4, label="Данные с шумом")
ax.plot(x_sorted, y_clean.ravel()[x_order], "k--", label="sin(x)")
ax.plot(x_sorted, preds_all.ravel()[x_order], color="red", linewidth=2, label="MLP с AdamW")
ax.set(title="Аппроксимация синуса с AdamW", xlabel="x", ylabel="y")
ax.legend()
ax.grid(True)
fig_adamw.tight_layout()
plt.show()
