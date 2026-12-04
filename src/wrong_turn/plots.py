import json
from pathlib import Path


def correction(source, destination):
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads(Path(source).read_text())
    if not rows or any(row.get("preliminary", True) for row in rows):
        raise ValueError("A formal plot requires complete 1000-question summaries")
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(rows))
    for offset, metric, label in (
        (-0.18, "token_accuracy", "Token accuracy"),
        (0.18, "question_accuracy", "Question accuracy"),
    ):
        y = np.array([r[metric] for r in rows]) * 100
        low = np.array([r[metric + "_ci95_low"] for r in rows]) * 100
        high = np.array([r[metric + "_ci95_high"] for r in rows]) * 100
        ax.bar(x + offset, y, 0.36, label=label)
        ax.vlines(x + offset, low, high, color="black", linewidth=0.8)
    ax.set_xticks(x, [r["method"] for r in rows], rotation=25, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False)
    fig.tight_layout()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png", ".svg"):
        fig.savefig(destination.with_suffix(suffix), dpi=300)
    plt.close(fig)
