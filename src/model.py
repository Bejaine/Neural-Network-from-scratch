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


def forward(X, params):
    """
    X: (N, 784)
    returns: logits (N, 10) and cache with everything backprop would need
    """
    W1, b1 = params["W1"], params["b1"]
    W2, b2 = params["W2"], params["b2"]
    W3, b3 = params["W3"], params["b3"]

    z1 = X @ W1 + b1
    a1 = relu(z1)
    z2 = a1 @ W2 + b2
    a2 = relu(z2)
    logits = a2 @ W3 + b3

    cache = {"X": X, "z1": z1, "a1": a1, "z2": z2, "a2": a2}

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
