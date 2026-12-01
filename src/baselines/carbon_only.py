import numpy as np

from src.env.carbon_env import DELAY_COUNT, OBSERVATION_SIZE, REGION_COUNT


class CarbonOnlyPolicy:
    """Choose the region and available delay with the lowest carbon intensity."""

    def __init__(self, action_space=None):
        self.action_space = action_space

    def act(self, observation, *args, **kwargs):
        values = np.asarray(observation, dtype=np.float32)
        candidate_count = REGION_COUNT * DELAY_COUNT
        if values.shape != (OBSERVATION_SIZE,):
            raise ValueError(
                f"Expected an observation of shape ({OBSERVATION_SIZE},), "
                f"got {values.shape}."
            )
        region_index, delay_choice = divmod(
            int(np.argmin(values[:candidate_count])), DELAY_COUNT
        )
        return np.asarray([region_index, delay_choice], dtype=np.int64)

    def __call__(self, observation, *args, **kwargs):
        return self.act(observation, *args, **kwargs)


def carbon_only_policy(env, observation=None):
    if observation is None:
        raise ValueError("An environment observation is required.")
    return CarbonOnlyPolicy(getattr(env, "action_space", None)).act(observation)
