from pathlib import Path

import numpy as np
import pandas as pd


TASK_COLUMNS = ("arrival_time", "cpu_req", "duration", "deadline")


def load_task_trace(path):
    trace_path = Path(path)
    tasks = pd.read_csv(trace_path)
    missing_columns = set(TASK_COLUMNS).difference(tasks.columns)
    if missing_columns:
        raise ValueError(
            f"{trace_path} is missing required task columns: "
            f"{sorted(missing_columns)}"
        )
    if tasks.empty:
        raise ValueError(f"{trace_path} contains no task records.")

    tasks = tasks.copy()
    for column in TASK_COLUMNS:
        tasks[column] = pd.to_numeric(tasks[column], errors="coerce")
    if not np.isfinite(tasks.loc[:, list(TASK_COLUMNS)].to_numpy(dtype=float)).all():
        raise ValueError(f"{trace_path} contains missing or non-numeric task values.")
    if (tasks["cpu_req"] <= 0).any() or (tasks["duration"] <= 0).any():
        raise ValueError(f"{trace_path} cpu_req and duration values must be positive.")
    if "task_id" not in tasks:
        tasks.insert(0, "task_id", range(len(tasks)))
    else:
        task_ids = pd.to_numeric(tasks["task_id"], errors="coerce")
        if (
            not np.isfinite(task_ids.to_numpy(dtype=float)).all()
            or (task_ids % 1 != 0).any()
        ):
            raise ValueError(f"{trace_path} task_id values must be finite integers.")
        tasks["task_id"] = task_ids.astype("int64")
    return tasks.reset_index(drop=True)


def load_google_trace(path):
    """Load a Google ClusterData CSV using the normalized task-column schema."""
    return load_task_trace(path)


def load_alibaba_trace(path):
    """Load an Alibaba GPU trace CSV using the normalized task-column schema."""
    return load_task_trace(path)


def generate_synthetic_tasks(num_tasks=1000, seed=42):
    """
    Generates a synthetic workload of cloud tasks.
    """
    rng = np.random.default_rng(seed)
    
    print(f"Generating {num_tasks} synthetic tasks...")
    
    # Arrival times: spread over the first 168 hours (7 days)
    arrival_times = np.sort(rng.uniform(0, 168, num_tasks))
    
    # CPU requirements: mostly small, some large (1 to 16 vCPUs)
    cpu_req = rng.choice([1, 2, 4, 8, 16], size=num_tasks, p=[0.4, 0.3, 0.2, 0.08, 0.02])
    
    # Execution time (hours): most finish in 1-4 hours, some take up to 12
    duration = rng.uniform(1, 12, num_tasks)
    
    # Deadlines: Arrival + duration + buffer (between 2 to 24 hours of slack)
    slack = rng.uniform(2, 24, num_tasks)
    deadline = arrival_times + duration + slack
    
    tasks = pd.DataFrame({
        'task_id': range(num_tasks),
        'arrival_time': arrival_times,
        'cpu_req': cpu_req,
        'duration': duration,
        'deadline': deadline
    })
    
    print("Tasks generated successfully!")
    return tasks

if __name__ == "__main__":
    tasks_df = generate_synthetic_tasks(1000)
    print("\nFirst 5 tasks:")
    print(tasks_df.head())
    print(f"\nTotal CPU hours needed: {(tasks_df['cpu_req'] * tasks_df['duration']).sum():.2f}")