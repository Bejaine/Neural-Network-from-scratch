import pickle
import matplotlib.pyplot as plt


def first_epoch_reaching(val_acc, target):
    return next((i for i, a in enumerate(val_acc, 1) if a >= target), None)


if __name__ == "__main__":
    for exp in ["optimizers", "lr_sweep"]:
        hists = pickle.load(open(f"../results/{exp}.pkl", "rb"))
        print(f"\n{exp}")
        for label, h in hists.items():
            e95 = first_epoch_reaching(h["val_acc"], 0.95)
            e97 = first_epoch_reaching(h["val_acc"], 0.97)
            print(f"  {label:>14} | epoch to 95%: {e95} | epoch to 97%: {e97} "
                  f"| final {h['val_acc'][-1]:.4f}")

    # SGD vs Adam: val loss against epoch
    hists = pickle.load(open("../results/optimizers.pkl", "rb"))
    plt.figure(figsize=(5, 4))
    for label, h in hists.items():
        plt.plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], label=label)
    plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("val loss")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig("../results/convergence.png", dpi=150)