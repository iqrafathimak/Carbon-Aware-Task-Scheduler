import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from src.env.simulator import REGIONS


DELAY_CHOICES = (0, 6, 12, 18, 24)
MAX_DELAY_HOURS = DELAY_CHOICES[-1]
SLA_VIOLATION_PENALTY = 1.0
DEFAULT_REWARD_WEIGHTS = {
    "carbon_weight": 0.5,
    "cost_weight": 2.0,
    "latency_weight": 0.01,
    "sla_penalty": SLA_VIOLATION_PENALTY,
}
REGION_IDS = tuple(sorted(REGIONS))
REGION_ZONES = tuple(REGIONS[index]["zone"] for index in REGION_IDS)
REGION_COUNT = len(REGION_IDS)
DELAY_COUNT = len(DELAY_CHOICES)
OBSERVATION_SIZE = REGION_COUNT * DELAY_COUNT + 2 * REGION_COUNT + 4


class CarbonAwareEnv(gym.Env):
    """Choose a cloud region and delay execution, with SLA misses penalized."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        tasks_df,
        carbon_df,
        carbon_weight=DEFAULT_REWARD_WEIGHTS["carbon_weight"],
        cost_weight=DEFAULT_REWARD_WEIGHTS["cost_weight"],
        latency_weight=DEFAULT_REWARD_WEIGHTS["latency_weight"],
        sla_penalty=DEFAULT_REWARD_WEIGHTS["sla_penalty"],
    ):
        super().__init__()
        reward_weights = (carbon_weight, cost_weight, latency_weight, sla_penalty)
        if any(not np.isfinite(weight) or weight < 0 for weight in reward_weights):
            raise ValueError("Reward weights must be non-negative.")
        self.carbon_weight = carbon_weight
        self.cost_weight = cost_weight
        self.latency_weight = latency_weight
        self.sla_penalty = sla_penalty
        self.tasks = tasks_df.reset_index(drop=True).copy()
        self.carbon_data = carbon_df.copy()

        required_task_columns = {"arrival_time", "cpu_req", "duration", "deadline"}
        missing_task_columns = required_task_columns.difference(self.tasks.columns)
        if missing_task_columns:
            raise ValueError(
                f"Tasks are missing required columns: {sorted(missing_task_columns)}"
            )
        missing_region_columns = set(REGION_ZONES).difference(self.carbon_data.columns)
        if missing_region_columns:
            raise ValueError(
                f"Carbon data is missing required regions: {sorted(missing_region_columns)}"
            )
        if self.tasks.empty:
            raise ValueError("At least one task is required.")
        if self.carbon_data.empty:
            raise ValueError("At least one hour of carbon data is required.")

        self.num_tasks = len(self.tasks)
        self._arrival_times = self.tasks["arrival_time"].to_numpy(dtype=float)
        self._cpu_requirements = self.tasks["cpu_req"].to_numpy(dtype=float)
        self._durations = self.tasks["duration"].to_numpy(dtype=float)
        self._deadlines = self.tasks["deadline"].to_numpy(dtype=float)
        self._carbon_values = self.carbon_data.loc[:, REGION_ZONES].to_numpy(dtype=float)
        self._delay_offsets = np.asarray(DELAY_CHOICES)
        self._region_cost_features = np.asarray(
            [REGIONS[region_id]["cost_per_cpu_hr"] / 0.06 for region_id in REGION_IDS]
        )
        self._region_latency_features = np.asarray(
            [REGIONS[region_id]["latency_ms"] / 100.0 for region_id in REGION_IDS]
        )
        self.current_task_idx = 0
        self.action_space = spaces.MultiDiscrete(
            [REGION_COUNT, DELAY_COUNT]
        )
        self.observation_space = spaces.Box(
            low=0.0,
            high=2.0,
            shape=(OBSERVATION_SIZE,),
            dtype=np.float32,
        )

    def _get_obs(self):
        task_idx = self.current_task_idx
        arrival_index = int(self._arrival_times[task_idx])
        time_indices = (arrival_index + self._delay_offsets) % len(self._carbon_values)
        carbon_features = (self._carbon_values[time_indices] / 1000.0).T.reshape(-1)
        carbon_features = np.clip(carbon_features, 0.0, 2.0)
        slack = max(
            0.0,
            self._deadlines[task_idx]
            - self._arrival_times[task_idx]
            - self._durations[task_idx],
        )
        task_features = [
            min(self._cpu_requirements[task_idx] / 16.0, 2.0),
            min(self._durations[task_idx] / 12.0, 2.0),
            (self._arrival_times[task_idx] % 24.0) / 24.0,
            min(slack, MAX_DELAY_HOURS) / float(MAX_DELAY_HOURS),
        ]
        return np.concatenate(
            (
                carbon_features,
                self._region_cost_features,
                self._region_latency_features,
                task_features,
            )
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_task_idx = 0
        return self._get_obs(), {}

    def step(self, action):
        if self.current_task_idx >= self.num_tasks:
            raise RuntimeError("Episode is complete; call reset() before stepping again.")

        action_values = np.asarray(action, dtype=np.int64).reshape(-1)
        if action_values.size != 2 or not self.action_space.contains(action_values):
            raise ValueError(
                "Action must contain a valid [region_index, delay_choice_index] pair."
            )
        region_position, delay_choice = map(int, action_values)
        region_id = REGION_IDS[region_position]
        task_idx = self.current_task_idx
        requested_delay = DELAY_CHOICES[delay_choice]
        delay = requested_delay

        region = REGIONS[region_id]
        time_index = (
            int(self._arrival_times[task_idx]) + delay
        ) % len(self._carbon_values)
        carbon_intensity = float(
            self._carbon_values[time_index, REGION_ZONES.index(region["zone"])]
        )
        energy_kwh = float(
            self._cpu_requirements[task_idx] * self._durations[task_idx] * 0.05 * 1.2
        )
        emissions = energy_kwh * carbon_intensity
        cost = float(
            self._cpu_requirements[task_idx]
            * self._durations[task_idx]
            * region["cost_per_cpu_hr"]
        )
        completion_time = float(
            self._arrival_times[task_idx]
            + delay
            + self._durations[task_idx]
            + region["latency_ms"] / 3_600_000.0
        )
        sla_violation = completion_time > self._deadlines[task_idx] + 1e-9

        reward = -(
            self.carbon_weight * emissions / 1000.0
            + self.cost_weight * cost
            + self.latency_weight * region["latency_ms"] / 100.0
        )
        if sla_violation:
            reward -= self.sla_penalty

        self.current_task_idx += 1
        terminated = self.current_task_idx >= self.num_tasks
        observation = (
            self._get_obs()
            if not terminated
            else np.zeros(OBSERVATION_SIZE, dtype=np.float32)
        )
        info = {
            "task_id": int(self.tasks.iloc[task_idx].get("task_id", task_idx)),
            "emissions": emissions,
            "cost": cost,
            "region": region["name"],
            "region_index": region_position,
            "delay_hours": delay,
            "carbon_intensity": carbon_intensity,
            "sla_violation": sla_violation,
        }
        return observation, float(reward), terminated, False, info
