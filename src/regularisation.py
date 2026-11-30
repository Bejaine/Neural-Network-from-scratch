import numpy as np
from dataclasses import replace
from model import *
from experiments import get_data

if __name__ == "__main__":
    data, _ = get_data()
    base = Config(layer_sizes=(784, 256, 128, 10), epochs=10)
    variants = {"none": base, "l2=1e-4": replace(base, l2=1e-4),
                "dropout=0.2": replace(base, dropout=0.2)}
    for label, cfg in variants.items():
        accs = [train(replace(cfg, seed=s), *data, verbose=False)[1]["val_acc"][-1]
                for s in range(3)]
        print(f"{label:>12} | val acc {np.mean(accs):.4f} ± {np.std(accs):.4f}")