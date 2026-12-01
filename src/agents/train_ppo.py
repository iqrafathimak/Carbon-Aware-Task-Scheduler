from run import train_and_evaluate


def train(total_timesteps=100_000, num_tasks=1000):
    """Compatibility entry point for the canonical experiment pipeline."""
    return train_and_evaluate(
        total_timesteps=total_timesteps,
        num_tasks=num_tasks,
    )


if __name__ == "__main__":
    train()
