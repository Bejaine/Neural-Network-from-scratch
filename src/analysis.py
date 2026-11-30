import numpy as np
import matplotlib.pyplot as plt
from dataclasses import replace
from model import *
from experiments import get_data


def confusion_matrix(y_true, y_pred, k=10):
    cm = np.zeros((k, k), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)       # cm[true, pred] += 1
    return cm


if __name__ == "__main__":
    data, (X_test, y_test) = get_data()
    X_tr, y_tr, X_val, y_val = data
    base = Config(layer_sizes=(784, 256, 128, 10), epochs=20)

    candidates = {
        "sgd lr=0.5":               replace(base, lr=0.5),
        "adam 1e-3":                replace(base, optimizer="adam", lr=1e-3),
        "adam 1e-3 + dropout 0.2":  replace(base, optimizer="adam", lr=1e-3, dropout=0.2),
    }
    best_label, best_params, best_acc = None, None, -1
    for label, cfg in candidates.items():
        params, hist = train(cfg, *data, verbose=False)
        acc = hist["val_acc"][-1]
        print(f"{label:>26} | val acc {acc:.4f}")
        if acc > best_acc:
            best_label, best_params, best_acc = label, params, acc

    # Test set: used once, with the model chosen on validation
    test_loss, test_acc = evaluate(best_params, X_test, y_test)
    print(f"\nChosen: {best_label} | TEST loss {test_loss:.4f} | TEST acc {test_acc:.4f}")

    # Error analysis
    pred = forward(X_test, best_params)[0].argmax(axis=1)
    cm = confusion_matrix(y_test, pred)
    print("\nPer-class accuracy:")
    for c in range(10):
        print(f"  {c}: {cm[c, c] / cm[c].sum():.4f}")

    off = cm.copy(); np.fill_diagonal(off, 0)
    print("\nTop confusions (true -> predicted : count)")
    for flat in np.argsort(off, axis=None)[::-1][:8]:
        t, p = np.unravel_index(flat, off.shape)
        print(f"  {t} -> {p} : {off[t, p]}")

    # Confusion matrix plot
    plt.figure(figsize=(6, 5))
    plt.imshow(np.log1p(cm), cmap="Blues")
    for i in range(10):
        for j in range(10):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7)
    plt.xlabel("predicted"); plt.ylabel("true"); plt.xticks(range(10)); plt.yticks(range(10))
    plt.title("Confusion matrix (colour = log count)")
    plt.tight_layout(); plt.savefig("../results/confusion.png", dpi=150); plt.close()

    # Some misclassified examples
    wrong = np.where(pred != y_test)[0][:12]
    fig, ax = plt.subplots(2, 6, figsize=(10, 4))
    for a, i in zip(ax.ravel(), wrong):
        a.imshow(X_test[i].reshape(28, 28), cmap="gray")
        a.set_title(f"true {y_test[i]}, pred {pred[i]}", fontsize=9); a.axis("off")
    plt.tight_layout(); plt.savefig("../results/misclassified.png", dpi=150); plt.close()