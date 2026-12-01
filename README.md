# Carbon-Aware Scheduler

This project compares cost-only and carbon-only baselines with three PPO
scheduling policies (cost-focused, balanced, and carbon-focused). Each learned
policy chooses a cloud region and defers a task by 0, 6, 12, 18, or 24 hours.
A selected delay can exceed a task's deadline slack; the environment records
the resulting SLA violation and penalizes it in the reward. Reward terms use
explicit carbon, cost, latency, and SLA weights.

The observation includes carbon intensity for each region/delay choice,
normalized regional cost and latency, CPU demand, execution duration, arrival
time-of-day, and normalized deadline slack.

## Run

Install dependencies, then run the commands from the project directory:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The dashboard includes interactive policy comparisons, region distributions,
individual task schedules, regional carbon-intensity charts, and a model card
for the ≥10% carbon reduction and ≥95% SLA compliance targets. It evaluates
the trained policies on low (500), medium (1,000), and high (2,000) task
scenarios. Use the sidebar to set training timesteps, training workload size,
and workload source, then select **Train and evaluate all models**. Training
runs on this machine, in sequence, and may take several minutes.

The synthetic workload is the default. Google ClusterData and Alibaba GPU CSV
adapters are available as input formats; provide a CSV with `arrival_time`,
`cpu_req`, `duration`, and `deadline` columns (an optional `task_id` column is
preserved). These are schema adapters and do not include or redistribute the
underlying trace datasets. A supplied trace must have enough records for the
selected training size plus the 2,000-task evaluation workload.

When training finishes, the model checkpoints are saved under `models/`, with
comparison data and charts under `results/`:

- `models/ppo_cost_focused.zip`
- `models/ppo_balanced.zip`
- `models/ppo_carbon_focused.zip`
- `results/comparison_results.json`
- `results/tradeoff_analysis.png`
- `results/region_distribution.png`

The dashboard loads saved comparisons automatically on future visits. The
experiment uses regional CSV files in `data/raw/`, deterministic training and
evaluation workloads, and a shared deadline-aware cost-only baseline.
Candidate carbon intensities reflect the requested delays, while available
deadline slack is provided to the policy as an observation feature. The legacy
`src.agents.train_ppo` and `src.eval.evaluate` commands delegate to the same
canonical training and evaluation pipeline in `run.py`.
