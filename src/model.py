import numpy as np
import gzip, struct, os
from dataclasses import dataclass, replace


@dataclass
class Config:
    layer_sizes: tuple = (784, 356, 128, 10)
    init: str = "he"
    seed: int = 0
    lr: float = 0.1
    batch_size: int = 128
    epochs: int = 10
    optimizer: str = "sgd"
    l2: float = 0.0
    dropout: float = 0.0


base = Config()
xavier_run = replace(base, init="xavier")


def read_idx(path):
    """
    Reading an IDX file
    """
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        ndim = magic & 0xFF
        shape = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(shape)


def load_data(folder):
    folder = os.path.expanduser(folder)

    def find(stem):
        for name in os.listdir(folder):
            if name.startswith(stem) and "Zone.Identifier" not in name:
                return os.path.join(folder, name)
        raise FileNotFoundError(stem)

    X_train = read_idx(find("train-images")).reshape(-1, 784).astype(np.float32) / 255.0
    y_train = read_idx(find("train-labels")).astype(np.int64)
    X_test = read_idx(find("t10k-images")).reshape(-1, 784).astype(np.float32) / 255.0
    y_test = read_idx(find("t10k-labels")).astype(np.int64)

    return X_train, y_train, X_test, y_test


def init_params(layer_sizes, method="he", seed=0):
    """
    layer_sizes: e.g. (784, 256, 128, 10)
    method: "zeros", "xavier" or "he
    returns: {"W1": (784, 256), "b1": (256,), "W2": ..., ...}
    """

    # dict mapping init method to lambda func computing std dev from input and output sizes
    std_fns = {
        "zeros": lambda fan_in, fan_out: 0.0,
        "xavier": lambda fan_in, fan_out: np.sqrt(2.0 / (fan_in + fan_out)), # formula for xavier initialisation
        "he": lambda fan_in, fan_out: np.sqrt(2.0 / fan_in) # formula for he initialisation 
    }
    if method not in std_fns:
        raise ValueError(f"Unknown initialisation method '{method}'. Choose from {list(std_fns)}")

    rng = np.random.default_rng(seed)
    params = {}

    # looping over each layer, obtaining previous layer size as input features and current layer size as output neurons, calling the std dev func to initialse bias to zeros and weights using random sampling from a gaussian distribution and scaling it by the std dev 
    for i in range(1, len(layer_sizes)):
        fan_in, fan_out = layer_sizes[i-1], layer_sizes[i]
        std = std_fns[method](fan_in, fan_out)
        params[f"W{i}"] = rng.standard_normal((fan_in, fan_out)).astype(np.float64) * std
        params[f"b{i}"] = np.zeros(fan_out, dtype=np.float64)

    return params


def relu(z):
    return np.maximum(0.0, z)


def forward(X, params, p_drop=0.0, rng=None):
    W1, b1 = params["W1"], params["b1"]
    W2, b2 = params["W2"], params["b2"]
    W3, b3 = params["W3"], params["b3"]

    z1 = X @ W1 + b1
    a1 = relu(z1)
    m1 = None
    if p_drop > 0:                                   # training only
        m1 = (rng.random(a1.shape) >= p_drop) / (1.0 - p_drop)
        a1 = a1 * m1

    z2 = a1 @ W2 + b2
    a2 = relu(z2)
    m2 = None
    if p_drop > 0:
        m2 = (rng.random(a2.shape) >= p_drop) / (1.0 - p_drop)
        a2 = a2 * m2

    logits = a2 @ W3 + b3
    cache = {"X": X, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "m1": m1, "m2": m2}
    return logits, cache


def softmax_cross_entropy(logits, y):
    """
    logits: (N, 10), y: (N,) integer labels
    returns: scalar mean loss, dlogits (N, 10)
    """
    N = logits.shape[0]

    # Stable log-softmax: subtract the row max before exponentiating
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))

    loss = -log_probs[np.arange(N), y].mean()

    # Gradient: (p - one_hot) / N
    dlogits = np.exp(log_probs)          # this is the softmax output p
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N

    return loss, dlogits


def backward(dlogits, params, cache):
    X, z1, a1, z2, a2 = cache["X"], cache["z1"], cache["a1"], cache["z2"], cache["a2"]
    m1, m2 = cache["m1"], cache["m2"]
    W2, W3 = params["W2"], params["W3"]

    dW3 = a2.T @ dlogits
    db3 = dlogits.sum(axis=0)

    da2 = dlogits @ W3.T
    if m2 is not None:
        da2 = da2 * m2                               # dropout mask
    dz2 = da2 * (z2 > 0)
    dW2 = a1.T @ dz2
    db2 = dz2.sum(axis=0)

    da1 = dz2 @ W2.T
    if m1 is not None:
        da1 = da1 * m1
    dz1 = da1 * (z1 > 0)
    dW1 = X.T @ dz1
    db1 = dz1.sum(axis=0)

    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}


def grad_check(params, X, y, n_checks=5, eps=1e-5, seed=0):
    """
    Compares analytic gradients with centered finite differences.
    Returns {param_name: max relative error over n_checks random entries}.
    """
    rng = np.random.default_rng(seed)
    X = X.astype(np.float64)

    # Analytic gradients, computed once
    logits, cache = forward(X, params)
    _, dlogits = softmax_cross_entropy(logits, y)
    grads = backward(dlogits, params, cache)

    def loss_fn():
        return softmax_cross_entropy(forward(X, params)[0], y)[0]

    results = {}
    for k in params:
        errs = []
        for _ in range(n_checks):
            idx = np.unravel_index(rng.integers(params[k].size), params[k].shape)
            orig = params[k][idx]

            params[k][idx] = orig + eps
            loss_plus = loss_fn()
            params[k][idx] = orig - eps
            loss_minus = loss_fn()
            params[k][idx] = orig                      # restore

            numeric = (loss_plus - loss_minus) / (2 * eps)
            analytic = grads[k][idx]
            err = abs(analytic - numeric) / max(abs(analytic) + abs(numeric), 1e-12)
            errs.append(err)
            print(f"{k}{idx}: analytic={analytic:.3e} numeric={numeric:.3e} rel_err={err:.2e}")
        results[k] = max(errs)
    return results


def sgd_step(params, grads, lr):
    for k in params:
        params[k] -= lr * grads[k]


class Adam:
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def update(self, params, grads):
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - self.b1 ** self.t)      # bias correction
            v_hat = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def evaluate(params, X, y, l2=0.0, chunk=5000):
    """Returns (loss, accuracy) with dropout off."""
    total_loss, correct = 0.0, 0
    for s in range(0, len(X), chunk):
        logits, _ = forward(X[s:s+chunk], params)
        total_loss += softmax_cross_entropy(logits, y[s:s+chunk])[0] * len(logits)
        correct += (logits.argmax(axis=1) == y[s:s+chunk]).sum()
    loss = total_loss / len(X)
    if l2 > 0:                                       # report the same objective we train on
        loss += 0.5 * l2 * sum((params[k] ** 2).sum() for k in params if k.startswith("W"))
    return loss, correct / len(X)


def train(cfg, X_tr, y_tr, X_val, y_val, verbose=True):
    params = init_params(cfg.layer_sizes, cfg.init, cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    opt = Adam(params, lr=cfg.lr) if cfg.optimizer == "adam" else None
    hist = {"train_loss": [], "val_loss": [], "val_acc": []}
    N = len(X_tr)

    for epoch in range(cfg.epochs):
        perm = rng.permutation(N)
        batch_losses = []
        for s in range(0, N, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            logits, cache = forward(X_tr[idx], params, cfg.dropout, rng)
            loss, dlogits = softmax_cross_entropy(logits, y_tr[idx])
            grads = backward(dlogits, params, cache)

            if cfg.l2 > 0:                           # L2 on weights only, not biases
                for k in params:
                    if k.startswith("W"):
                        grads[k] += cfg.l2 * params[k]

            if opt: opt.update(params, grads)
            else:   sgd_step(params, grads, cfg.lr)
            batch_losses.append(loss)

        vl, va = evaluate(params, X_val, y_val, cfg.l2)
        hist["train_loss"].append(float(np.mean(batch_losses)))
        hist["val_loss"].append(vl)
        hist["val_acc"].append(va)
        if verbose:
            print(f"epoch {epoch+1:2d} | train {hist['train_loss'][-1]:.4f} | val {vl:.4f} | acc {va:.4f}")

    return params, hist


if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_data("../dataset/")
    print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)
    print(X_train.min(), X_train.max(), np.bincount(y_train))

    cfg = Config()
    p = init_params(cfg.layer_sizes, cfg.init, cfg.seed)
    print({k: v.shape for k, v in p.items()})
    print(p["W1"].std(), np.sqrt(2 / cfg.layer_sizes[0]))

    logits, cache = forward(X_train[:5], p)
    print(logits.shape)
    print(logits[0])
    print((cache["a1"] == 0).mean())

    loss, dlogits = softmax_cross_entropy(logits, y_train[:5])
    print(loss)                      # He init: somewhere around 2-3
    print(dlogits.sum(axis=1))       # every row should be ~0

    # Zeros init: the loss should be exactly ln(10)
    pz = init_params(cfg.layer_sizes, "zeros", 0)
    lz, _ = softmax_cross_entropy(forward(X_train[:5], pz)[0], y_train[:5])
    print(lz, np.log(10))            # both 2.302585...

    # Overflow test: the naive softmax would give nan here
    print(softmax_cross_entropy(np.array([[1000., 0., 0.]]), np.array([0]))[0])  # ~0, not nan

    grads = backward(dlogits, p, cache)
    print(all(grads[k].shape == p[k].shape for k in p))   # True

    p = init_params(cfg.layer_sizes, "he", seed=1)
    res = grad_check(p, X_train[:10], y_train[:10], n_checks=5)
    print("\nMax relative error per parameter:")
    for k, v in res.items():
        print(f"  {k}: {v:.2e}")
    print("Overall max:", max(res.values()))

    X_train = X_train.astype(np.float64)
    X_test = X_test.astype(np.float64)

    # 50k train / 10k validation split
    perm = np.random.default_rng(0).permutation(len(X_train))
    val_idx, tr_idx = perm[:10000], perm[10000:]
    X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]

    cfg = Config(layer_sizes=(784, 256, 128, 10))
    params, hist = train(cfg, X_tr, y_tr, X_val, y_val)