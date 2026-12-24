from matplotlib.figure import Figure


def training_curves(history, path):
    fig = Figure(figsize=(10, 4), layout="constrained")
    for ax, key, title in zip(fig.subplots(1, 2), ["loss", "acc"], ["Loss", "Accuracy"]):
        for split in ("train", "val"):
            values = history[f"{split}_{key}"]
            ax.plot(range(1, len(values)+1), values, label=split)
        ax.set(xlabel="Epoch", ylabel=title)
        ax.legend()
    fig.savefig(path, dpi=150)


def confusion_single(cm, labels, title, path):
    fig = Figure(layout="constrained")
    ax = fig.subplots()
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set(title=title, xlabel="Predicted", ylabel="Actual")
    for i, row in enumerate(cm):
        for j, n in enumerate(row):
            ax.text(j, i, str(n), ha="center", va="center",
                    color="white" if n > cm.max() / 2 else "black")
    fig.savefig(path, dpi=150)


def roc_curves(curves, title, path):
    fig = Figure(layout="constrained")
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], "--", color="gray")
    for label, (x, y, area) in curves.items():
        ax.plot(x, y, label=f"{label} (AUC {area:.3f})")
    ax.set(title=title, xlabel="False positive rate", ylabel="True positive rate")
    ax.legend()
    fig.savefig(path, dpi=150)
