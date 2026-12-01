import numpy as np
import pandas as pd

from run import (
    PPO_GAMMA,
    WORKLOAD_SCENARIOS,
    _evaluate_actions,
    calculate_target_metrics,
)
from src.baselines.baseline import run_cost_only_baseline
from src.baselines.carbon_only import CarbonOnlyPolicy
from src.baselines.cost_only import CostOnlyPolicy
from src.data.load_carbon import load_regional_carbon_data
from src.data.load_trace import (
    generate_synthetic_tasks,
    load_alibaba_trace,
    load_google_trace,
)
from src.env.carbon_env import (
    DELAY_CHOICES,
    DELAY_COUNT,
    MAX_DELAY_HOURS,
    OBSERVATION_SIZE,
    REGION_IDS,
    REGION_ZONES,
    SLA_VIOLATION_PENALTY,
    CarbonAwareEnv,
)
from src.env.simulator import REGIONS


def sample_carbon_data(hours=25):
    values = {
        zone: np.full(hours, 500.0, dtype=float)
        for zone in REGION_ZONES
    }
    values["IN-NO"][:] = 800.0
    values["IN-NO"][6] = 100.0
    values["IN-NE"][:] = 400.0
    values["IN-NE"][5] = 200.0
    return pd.DataFrame(values)


def one_task(deadline=10.0):
    return pd.DataFrame(
        [{"task_id": 0, "arrival_time": 0.0, "cpu_req": 2, "duration": 1.0, "deadline": deadline}]
    )


def test_regional_carbon_data_loads_all_zones():
    carbon = load_regional_carbon_data()

    assert len(carbon) > 0
    assert carbon.index.is_monotonic_increasing
    assert set(carbon.columns) == set(REGION_ZONES)
    assert np.isfinite(carbon.to_numpy()).all()


def test_environment_observes_candidate_region_time_intensities():
    env = CarbonAwareEnv(one_task(), sample_carbon_data())
    observation, info = env.reset(seed=42)

    assert observation.shape == (OBSERVATION_SIZE,)
    assert env.observation_space.contains(observation)
    assert info == {}
    assert observation[0] == 0.8
    assert observation[1] == 0.1
    assert observation[25] == REGIONS[0]["cost_per_cpu_hr"] / 0.06
    assert observation[30] == REGIONS[0]["latency_ms"] / 100.0
    assert observation[37] == 0.0
    assert observation[38] == 9.0 / MAX_DELAY_HOURS


def test_environment_can_defer_to_lower_carbon_hour():
    tasks = one_task(deadline=10.0)
    env = CarbonAwareEnv(tasks, sample_carbon_data())
    env.reset()

    action = [REGION_IDS.index(0), DELAY_CHOICES.index(6)]
    observation, reward, terminated, truncated, info = env.step(action)

    assert observation.shape == (OBSERVATION_SIZE,)
    assert reward < 0
    assert terminated
    assert not truncated
    assert info["region"] == REGIONS[0]["name"]
    assert info["delay_hours"] == 6
    assert info["carbon_intensity"] == 100.0
    assert info["emissions"] == 12.0
    assert not info["sla_violation"]


def test_environment_applies_configured_objective_weights():
    env = CarbonAwareEnv(
        one_task(),
        sample_carbon_data(),
        carbon_weight=2.0,
        cost_weight=3.0,
        latency_weight=0.5,
        sla_penalty=7.0,
    )
    env.reset()

    _, reward, _, _, info = env.step([0, 0])
    expected_reward = -(
        2.0 * info["emissions"] / 1000.0
        + 3.0 * info["cost"]
        + 0.5 * REGIONS[0]["latency_ms"] / 100.0
    )
    assert reward == expected_reward


def test_baseline_policies_return_valid_actions():
    env = CarbonAwareEnv(one_task(), sample_carbon_data())
    observation, _ = env.reset()
    carbon_action = CarbonOnlyPolicy(env.action_space).act(observation)
    cost_action = CostOnlyPolicy(env.action_space).act(observation)

    assert env.action_space.contains(carbon_action)
    assert env.action_space.contains(cost_action)
    assert list(carbon_action) == [0, DELAY_CHOICES.index(6)]
    assert list(cost_action) == [4, 0]


def test_environment_allows_delay_beyond_deadline_and_penalizes_violation():
    carbon_data = sample_carbon_data()
    action = [REGION_IDS.index(0), DELAY_COUNT - 1]
    violating_env = CarbonAwareEnv(one_task(deadline=3.0), carbon_data)
    violating_env.reset()
    _, violating_reward, terminated, _, violating_info = violating_env.step(action)

    compliant_env = CarbonAwareEnv(one_task(deadline=30.0), carbon_data)
    compliant_env.reset()
    _, compliant_reward, _, _, compliant_info = compliant_env.step(action)

    assert terminated
    assert violating_info["delay_hours"] == 24
    assert violating_info["sla_violation"]
    assert not compliant_info["sla_violation"]
    assert violating_reward == compliant_reward - SLA_VIOLATION_PENALTY


def test_environment_exposes_carbon_at_requested_delays():
    env = CarbonAwareEnv(one_task(deadline=3.0), sample_carbon_data())
    observation, _ = env.reset()

    assert observation[DELAY_COUNT - 1] == 0.8


def test_environment_returns_original_task_id():
    tasks = one_task().assign(task_id=27)
    env = CarbonAwareEnv(tasks, sample_carbon_data())
    env.reset()

    _, _, _, _, info = env.step([0, 0])

    assert info["task_id"] == 27


def test_environment_episode_terminates_after_all_tasks():
    tasks = generate_synthetic_tasks(num_tasks=3, seed=7)
    env = CarbonAwareEnv(tasks, sample_carbon_data())
    env.reset()

    for _ in range(len(tasks) - 1):
        _, _, terminated, truncated, _ = env.step([0, 0])
        assert not terminated
        assert not truncated

    observation, _, terminated, truncated, _ = env.step([0, 0])
    assert terminated
    assert not truncated
    assert np.array_equal(observation, np.zeros(OBSERVATION_SIZE, dtype=np.float32))


def test_environment_rejects_invalid_actions():
    env = CarbonAwareEnv(one_task(), sample_carbon_data())
    env.reset()

    try:
        env.step([0, DELAY_COUNT])
    except ValueError as error:
        assert "region_index, delay_choice_index" in str(error)
    else:
        raise AssertionError("Out-of-range action should be rejected")


def test_baseline_runs_for_every_task():
    tasks = generate_synthetic_tasks(num_tasks=3, seed=10)
    result = run_cost_only_baseline(tasks, sample_carbon_data())

    assert result["carbon"] > 0
    assert result["cost"] > 0
    assert result["sla_violations"] == 0
    assert result["num_tasks"] == len(tasks)


def test_cost_only_baseline_counts_deadline_violations():
    tasks = one_task(deadline=0.5)
    carbon_data = sample_carbon_data()
    result = run_cost_only_baseline(tasks, carbon_data)

    assert result["sla_violations"] == 1
    assert result["tasks"][0]["sla_violation"]


def test_cost_only_baseline_matches_cost_only_environment_policy():
    tasks = one_task(deadline=0.5).assign(task_id=27)
    carbon_data = sample_carbon_data()
    baseline = run_cost_only_baseline(tasks, carbon_data)
    policy_result = _evaluate_actions(
        tasks,
        carbon_data,
        CostOnlyPolicy().act,
        {"carbon_weight": 1.0, "cost_weight": 1.0},
    )

    assert policy_result["carbon"] == baseline["carbon"]
    assert policy_result["cost"] == baseline["cost"]
    assert policy_result["sla_violations"] == baseline["sla_violations"]
    assert policy_result["tasks"][0]["task_id"] == 27


def test_trace_adapters_load_normalized_task_schema(tmp_path):
    trace_file = tmp_path / "trace.csv"
    pd.DataFrame(
        [
            {
                "task_id": 12,
                "arrival_time": 1.5,
                "cpu_req": 2,
                "duration": 3.0,
                "deadline": 8.0,
            }
        ]
    ).to_csv(trace_file, index=False)

    assert load_google_trace(trace_file).iloc[0]["task_id"] == 12
    assert load_alibaba_trace(trace_file).iloc[0]["duration"] == 3.0


def test_target_metrics_report_carbon_and_sla_thresholds():
    results = {
        "cost_only": {"carbon": 100.0},
        "cost_focused": {
            "carbon": 85.0,
            "sla_violations": 5,
            "num_tasks": 100,
        },
        "balanced": {
            "carbon": 80.0,
            "sla_violations": 4,
            "num_tasks": 100,
        },
        "carbon_focused": {
            "carbon": 75.0,
            "sla_violations": 6,
            "num_tasks": 100,
        },
    }

    targets = calculate_target_metrics(results)

    assert targets["best_model"] == "carbon_focused"
    assert targets["carbon_saved_percent"] == 25.0
    assert targets["sla_compliance_percent"] == 94.0
    assert targets["carbon_target_met"]
    assert not targets["sla_target_met"]


def test_experiment_scenarios_and_discount_factor_match_targets():
    assert WORKLOAD_SCENARIOS == {"low": 500, "medium": 1000, "high": 2000}
    assert PPO_GAMMA == 0.99
