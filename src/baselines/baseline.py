from src.env.simulator import REGIONS


def run_cost_only_baseline(tasks, carbon):
    region_id = min(
        REGIONS,
        key=lambda candidate: REGIONS[candidate]["cost_per_cpu_hr"],
    )
    region = REGIONS[region_id]
    task_results = []
    total_carbon = 0.0
    total_cost = 0.0
    sla_violations = 0

    for task_index, task in enumerate(tasks.itertuples(index=False)):
        task_id = getattr(task, "task_id", task_index)
        time_index = int(task.arrival_time) % len(carbon)
        carbon_intensity = float(carbon.iloc[time_index][region["zone"]])
        energy_kwh = float(task.cpu_req * task.duration * 0.05 * 1.2)
        emissions = energy_kwh * carbon_intensity
        cost = float(task.cpu_req * task.duration * region["cost_per_cpu_hr"])
        completion_time = (
            task.arrival_time
            + task.duration
            + region["latency_ms"] / 3_600_000.0
        )
        sla_violation = completion_time > task.deadline + 1e-9

        total_carbon += emissions
        total_cost += cost
        sla_violations += int(sla_violation)
        task_results.append(
            {
                "task_id": int(task_id),
                "region": region["name"],
                "delay_hours": 0,
                "carbon_intensity": carbon_intensity,
                "emissions": emissions,
                "cost": cost,
                "sla_violation": sla_violation,
            }
        )

    region_counts = {candidate: 0 for candidate in REGIONS}
    region_counts[region_id] = len(tasks)
    return {
        "carbon": total_carbon,
        "cost": total_cost,
        "sla_violations": sla_violations,
        "num_tasks": len(tasks),
        "average_delay_hours": 0.0,
        "regions": region_counts,
        "tasks": task_results,
    }
