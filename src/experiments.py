import time, pickle, os
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace
from model import *

os.makedirs("../results", exist_ok=True)


def get_data():
    X, y, X_test, y_test = load_data("../dataset/")
    X, X_test = X.astype(np.float64), X_test.astype(np.float64)
    perm = np.random.default_rng(0).permutation(len(X))
    val, tr = perm[:10000], perm[10000:]
    return (X[tr], y[tr], X[val], y[val]), (X_test, y_test)


def run_experiment(name, configs, data):
    """configs: {label: Config}. Returns {label: (params, hist)}."""
    results = {}
    for label, cfg in configs.items():
        t0 = time.time()
        params, hist = train(cfg, *data, verbose=False)
        hist["time"] = time.time() - t0
        results[label] = (params, hist)
        print(f"[{name}] {label:>14} | final val loss {hist['val_loss'][-1]:.4f} "
              f"| val acc {hist['val_acc'][-1]:.4f} | best acc {max(hist['val_acc']):.4f} "
              f"| {hist['time']:.0f}s")
    with open(f"../results/{name}.pkl", "wb") as f:     # histories only, not params
        pickle.dump({k: v[1] for k, v in results.items()}, f)
    return results


def plot_experiment(name, results):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for label, (_, h) in results.items():
        ep = range(1, len(h["val_loss"]) + 1)
        ax[0].plot(ep, h["train_loss"], label=label)
        ax[1].plot(ep, h["val_loss"], label=label)
        ax[2].plot(ep, h["val_acc"], label=label)
    for a, t in zip(ax, ["train loss", "val loss", "val accuracy"]):
        a.set_title(f"{name}: {t}"); a.set_xlabel("epoch"); a.legend(); a.grid(alpha=0.3)
    ax[0].set_yscale("log"); ax[1].set_yscale("log")
    plt.tight_layout()
    plt.savefig(f"../results/{name}.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    data, test = get_data()
    base = Config(layer_sizes=(784, 256, 128, 10), epochs=10)   # fix one architecture

    experiments = {
        # Requirement 4: SGD vs Adam
        "optimizers": {
            "sgd lr=0.1":    replace(base, optimizer="sgd", lr=0.1),
            "adam lr=1e-3":  replace(base, optimizer="adam", lr=1e-3),
        },
        # Exp 1: learning-rate sweep (SGD)
        "lr_sweep": {f"lr={lr}": replace(base, lr=lr) for lr in [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]},
        # Exp 2: initialisation
        "init": {m: replace(base, init=m) for m in ["zeros", "xavier", "he"]},
        # Exp 3: regularisation
        "regularisation": {
            "none":        base,
            "l2=1e-4":     replace(base, l2=1e-4),
            "l2=1e-3":     replace(base, l2=1e-3),
            "dropout=0.2": replace(base, dropout=0.2),
            "dropout=0.5": replace(base, dropout=0.5),
        },
        # Exp 4: batch size (more epochs would be needed for a fully fair comparison)
        "batch_size": {f"bs={b}": replace(base, batch_size=b) for b in [32, 128, 512, 2048]},
    }

    all_results = {}
    for name, configs in experiments.items():
        all_results[name] = run_experiment(name, configs, data)
        plot_experiment(name, all_results[name])