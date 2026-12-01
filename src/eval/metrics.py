from __future__ import annotations

from typing import Iterable

import numpy as np


def compute_metrics(run_history: Iterable[dict]):
    """Compute summary metrics from a run history."""
    history = list(run_history)
    if not history:
        return {"total_carbon": 0.0, "total_cost": 0.0, "average_carbon": 0.0, "average_cost": 0.0, "completion_rate": 0.0}

    carbon_values = [float(item.get("total_carbon", 0.0)) for item in history]
    cost_values = [float(item.get("total_cost", 0.0)) for item in history]
    final_step = history[-1]

    metrics = {
        "total_carbon": float(carbon_values[-1]) if carbon_values else 0.0,
        "total_cost": float(cost_values[-1]) if cost_values else 0.0,
        "average_carbon": float(np.mean(carbon_values)) if carbon_values else 0.0,
        "average_cost": float(np.mean(cost_values)) if cost_values else 0.0,
        "completion_rate": float(final_step.get("jobs_completed", 0.0)) / max(1, final_step.get("time", 0) + 1),
    }
    return metrics


def summarize_metrics(run_history):
    return compute_metrics(run_history)
