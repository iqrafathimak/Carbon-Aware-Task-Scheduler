from __future__ import annotations

from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_tradeoff(results: Iterable[dict], save_path: str | None = None):
    """Plot total carbon vs cost for multiple strategies."""
    rows = list(results)
    labels = []
    carbon = []
    cost = []
    for row in rows:
        labels.append(row.get("label", "strategy"))
        carbon.append(float(row.get("total_carbon", 0.0)))
        cost.append(float(row.get("total_cost", 0.0)))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(carbon, cost)
    for label, x, y in zip(labels, carbon, cost):
        ax.annotate(label, (x, y), fontsize=8)
    ax.set_xlabel("Total carbon")
    ax.set_ylabel("Total cost")
    ax.set_title("Carbon-cost tradeoff")

    if save_path is not None:
        fig.tight_layout()
        fig.savefig(save_path)
    return fig, ax
