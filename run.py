import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from src.baselines.baseline import run_cost_only_baseline
from src.baselines.carbon_only import CarbonOnlyPolicy
from src.data.load_carbon import load_regional_carbon_data
from src.data.load_trace import (
    generate_synthetic_tasks,
    load_alibaba_trace,
    load_google_trace,
)
from src.env.carbon_env import CarbonAwareEnv
from src.env.simulator import REGIONS


PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
EXPERIMENTS = {
    "cost_focused": {"carbon_weight": 1.0, "cost_weight": 5.0},
    "balanced": {"carbon_weight": 5.0, "cost_weight": 2.0},
    "carbon_focused": {"carbon_weight": 10.0, "cost_weight": 1.0},
}
LATENCY_WEIGHT = 0.01
SLA_PENALTY = 1.0
PPO_GAMMA = 0.99
TRAIN_TASK_SEED = 42
EVALUATION_TASK_SEED = 43
NUM_TASKS = 1000
WORKLOAD_SCENARIOS = {"low": 500, "medium": 1000, "high": 2000}


def calculate_target_metrics(results):
    baseline_carbon = results["cost_only"]["carbon"]
    model_name = min(
        EXPERIMENTS,
        key=lambda candidate: results[candidate]["carbon"],
    )
    model_results = results[model_name]
    carbon_saved_percent = (
        100.0 * (baseline_carbon - model_results["carbon"]) / baseline_carbon
        if baseline_carbon
        else 0.0
    )
    sla_compliance = 100.0 * (
        1.0
        - model_results["sla_violations"]
        / model_results.get("num_tasks", len(model_results.get("tasks", [])))
    )
    return {
        "best_model": model_name,
        "carbon_saved_percent": carbon_saved_percent,
        "sla_compliance_percent": sla_compliance,
        "carbon_target_met": carbon_saved_percent >= 10.0,
        "sla_target_met": sla_compliance >= 95.0,
    }


def _evaluate_actions(tasks_df, carbon_df, action_selector, reward_weights):
    env = CarbonAwareEnv(
        tasks_df,
        carbon_df,
        **reward_weights,
        latency_weight=LATENCY_WEIGHT,
        sla_penalty=SLA_PENALTY,
    )
    observation, _ = env.reset()
    terminated = False
    truncated = False
    total_carbon = 0.0
    total_cost = 0.0
    total_delay = 0
    sla_violations = 0
    region_counts = {region_id: 0 for region_id in REGIONS}
    task_results = []

    while not (terminated or truncated):
        action = action_selector(observation)
        observation, _, terminated, truncated, info = env.step(action)
        total_carbon += info["emissions"]
        total_cost += info["cost"]
        total_delay += info["delay_hours"]
        sla_violations += int(info["sla_violation"])
        region_counts[info["region_index"]] += 1
        task_results.append(
            {
                "task_id": info["task_id"],
                "region": info["region"],
                "delay_hours": info["delay_hours"],
                "carbon_intensity": info["carbon_intensity"],
                "emissions": info["emissions"],
                "cost": info["cost"],
                "sla_violation": bool(info["sla_violation"]),
            }
        )

    return {
        "carbon": total_carbon,
        "cost": total_cost,
        "sla_violations": sla_violations,
        "num_tasks": len(tasks_df),
        "average_delay_hours": total_delay / len(tasks_df),
        "regions": region_counts,
        "tasks": task_results,
    }


def _evaluate_model(model, tasks_df, carbon_df, reward_weights):
    return _evaluate_actions(
        tasks_df,
        carbon_df,
        lambda observation: model.predict(observation, deterministic=True)[0],
        reward_weights,
    )


def _evaluate_carbon_only(tasks_df, carbon_df):
    policy = CarbonOnlyPolicy()
    return _evaluate_actions(
        tasks_df,
        carbon_df,
        policy.act,
        {"carbon_weight": 1.0, "cost_weight": 1.0},
    )


def _load_workloads(num_tasks, workload_source, trace_path):
    if workload_source == "synthetic":
        return (
            generate_synthetic_tasks(num_tasks, seed=TRAIN_TASK_SEED),
            generate_synthetic_tasks(
                max(WORKLOAD_SCENARIOS.values()),
                seed=EVALUATION_TASK_SEED,
            ),
        )

    loaders = {
        "google": load_google_trace,
        "alibaba": load_alibaba_trace,
    }
    if workload_source not in loaders:
        raise ValueError("workload_source must be 'synthetic', 'google', or 'alibaba'.")
    if trace_path is None:
        raise ValueError(f"A CSV trace_path is required for the {workload_source} source.")

    trace = loaders[workload_source](trace_path)
    required_rows = num_tasks + max(WORKLOAD_SCENARIOS.values())
    if len(trace) < required_rows:
        raise ValueError(
            f"{workload_source.title()} trace must contain at least {required_rows} "
            f"rows to keep training and evaluation workloads separate; found {len(trace)}."
        )
    training_tasks = trace.iloc[:num_tasks].reset_index(drop=True)
    evaluation_tasks = trace.iloc[num_tasks:required_rows].reset_index(drop=True)
    return training_tasks, evaluation_tasks


def _save_plots(results):
    labels = list(results)
    positions = np.arange(len(labels))
    width = 0.36
    fig, carbon_axis = plt.subplots(figsize=(10, 6))
    cost_axis = carbon_axis.twinx()

    carbon_bars = carbon_axis.bar(
        positions - width / 2,
        [results[label]["carbon"] for label in labels],
        width,
        label="Carbon (gCO2)",
        color="#2ca02c",
    )
    cost_bars = cost_axis.bar(
        positions + width / 2,
        [results[label]["cost"] for label in labels],
        width,
        label="Cost ($)",
        color="#1f77b4",
    )
    carbon_axis.set_ylabel("Carbon emissions (gCO2)", color="#2ca02c")
    cost_axis.set_ylabel("Cost ($)", color="#1f77b4")
    carbon_axis.tick_params(axis="y", labelcolor="#2ca02c")
    cost_axis.tick_params(axis="y", labelcolor="#1f77b4")
    carbon_axis.set_xticks(positions)
    carbon_axis.set_xticklabels([label.replace("_", " ").title() for label in labels])
    carbon_axis.set_title("Carbon and Cost Comparison")
    carbon_axis.legend(
        [carbon_bars, cost_bars],
        ["Carbon (gCO2)", "Cost ($)"],
        loc="upper right",
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "tradeoff_analysis.png", dpi=300)
    plt.close(fig)

    model_name = "balanced" if "balanced" in results else next(
        name for name in EXPERIMENTS if name in results
    )
    model_results = results[model_name]
    region_ids = list(REGIONS)
    counts = [model_results["regions"][region_id] for region_id in region_ids]
    fig, axis = plt.subplots(figsize=(8, 8))
    axis.pie(
        counts,
        labels=[REGIONS[region_id]["name"] for region_id in region_ids],
        autopct="%1.1f%%",
        colors=plt.cm.Paired.colors[: len(region_ids)],
    )
    axis.set_title(
        f"Region Distribution ({model_name.replace('_', ' ').title()} Model)"
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "region_distribution.png", dpi=300)
    plt.close(fig)


def train_and_evaluate(
    total_timesteps=150_000,
    num_tasks=NUM_TASKS,
    workload_source="synthetic",
    trace_path=None,
):
    if total_timesteps <= 0:
        raise ValueError("total_timesteps must be greater than zero.")
    if num_tasks < NUM_TASKS:
        raise ValueError(f"num_tasks must be at least {NUM_TASKS}.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading regional carbon data and workloads...")
    carbon_df = load_regional_carbon_data(PROJECT_ROOT / "data" / "raw")
    train_tasks, evaluation_tasks = _load_workloads(
        num_tasks,
        workload_source,
        trace_path,
    )

    trained_models = {}
    for seed_offset, (model_name, weights) in enumerate(EXPERIMENTS.items()):
        print(f"\n--- Training {model_name.replace('_', ' ').title()} PPO ---")
        env = CarbonAwareEnv(
            train_tasks,
            carbon_df,
            **weights,
            latency_weight=LATENCY_WEIGHT,
            sla_penalty=SLA_PENALTY,
        )
        check_env(env, warn=False)
        model = PPO(
            "MlpPolicy",
            env,
            verbose=0,
            learning_rate=0.0003,
            n_steps=2048,
            batch_size=64,
            gamma=PPO_GAMMA,
            seed=TRAIN_TASK_SEED + seed_offset,
            policy_kwargs={"net_arch": [128, 128]},
        )
        model.learn(total_timesteps=total_timesteps)
        model_path = MODELS_DIR / f"ppo_{model_name}"
        model.save(str(model_path))
        print(f"Saved model: {model_path.with_suffix('.zip')}")

        trained_models[model_name] = (model, weights)

    scenario_results = {}
    for scenario_name, scenario_size in WORKLOAD_SCENARIOS.items():
        print(f"\n--- Evaluating {scenario_name} workload ({scenario_size} tasks) ---")
        if workload_source == "synthetic":
            scenario_tasks = generate_synthetic_tasks(
                scenario_size,
                seed=EVALUATION_TASK_SEED + scenario_size,
            )
        else:
            scenario_tasks = evaluation_tasks.iloc[:scenario_size].reset_index(drop=True)

        results = {
            "cost_only": run_cost_only_baseline(scenario_tasks, carbon_df),
            "carbon_only": _evaluate_carbon_only(scenario_tasks, carbon_df),
        }
        baseline_carbon = results["cost_only"]["carbon"]
        for model_name, (model, weights) in trained_models.items():
            model_results = _evaluate_model(
                model,
                scenario_tasks,
                carbon_df,
                weights,
            )
            results[model_name] = model_results
            saved_percent = (
                100.0 * (baseline_carbon - model_results["carbon"]) / baseline_carbon
                if baseline_carbon
                else 0.0
            )
            sla_compliance = 100.0 * (
                1.0 - model_results["sla_violations"] / scenario_size
            )
            print(
                f"{model_name.replace('_', ' ').title()}: "
                f"carbon saved {saved_percent:.2f}% | "
                f"cost ${model_results['cost']:.2f} | "
                f"SLA compliance {sla_compliance:.2f}%"
            )
        scenario_results[scenario_name] = results

    results_path = RESULTS_DIR / "comparison_results.json"
    with results_path.open("w", encoding="utf-8") as output:
        json.dump(
            {
                "workload_source": workload_source,
                "workload_scenarios": scenario_results,
            },
            output,
            indent=2,
        )
    _save_plots(scenario_results["medium"])

    print("\nFinished training and evaluation.")
    print(f"Comparison data: {results_path}")
    print(f"Trade-off chart: {RESULTS_DIR / 'tradeoff_analysis.png'}")
    print(f"Region chart: {RESULTS_DIR / 'region_distribution.png'}")
    return {
        "workload_source": workload_source,
        "workload_scenarios": scenario_results,
    }


if __name__ == "__main__":
    train_and_evaluate()
