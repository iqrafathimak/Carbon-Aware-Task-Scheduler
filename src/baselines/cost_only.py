import numpy as np

from src.env.simulator import REGIONS


class CostOnlyPolicy:
    """Choose the cheapest region and execute immediately."""

    def __init__(self, action_space=None):
        self.action_space = action_space
        self._cheapest_region = min(
            REGIONS,
            key=lambda region_id: REGIONS[region_id]["cost_per_cpu_hr"],
        )

    def act(self, observation, *args, **kwargs):
        del observation, args, kwargs
        return np.asarray([self._cheapest_region, 0], dtype=np.int64)

    def __call__(self, observation, *args, **kwargs):
        return self.act(observation, *args, **kwargs)


def cost_only_policy(env, observation=None):
    if observation is None:
        raise ValueError("An environment observation is required.")
    return CostOnlyPolicy(getattr(env, "action_space", None)).act(observation)
