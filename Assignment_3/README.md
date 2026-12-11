# Assignment 3: DQN / DDQN + Experiment Tracking

CMPS458 Reinforcement Learning, Fall 2026.

DQN and DDQN (PyTorch) trained on CartPole-v1, Acrobot-v1 and MountainCar-v0, with experiments tracked in **MLflow**

[Report.md](Report.md) has the outcome summary and the answers to the assignment questions.

## Files

| File / folder | What it is |
|---|---|
| `dqn.py` | The DQN/DDQN agent: Q-network, replay memory, learning step |
| `run.py` | Gymnasium run script: train → test 100 episodes → record a video → log to MLflow |
| `sweep.py` | Hyperparameter study: changes one hyperparameter at a time (lower / default / higher) |
| `plots.py` | Makes the report charts (PNG) from the runs logged in MLflow |
| `charts/` | `baseline/`, `sweep/`, `best/` (from `plots.py`) and `mlflow/` (screenshots of the MLflow UI) |
| `videos/` | One recorded episode per baseline run (`<env>_<algo>`), per best-setup run (`<env>_<algo>_<setting>`)

## How to Run

**Setup:**

```
cd Assignment_3
uv sync
```

**Run everything:**

```
# baseline: train + test (100 episodes) + video, 3 envs x DQN/DDQN
uv run run.py

# hyperparameter study (one hyperparameter at a time)
uv run sweep.py

# best setups
uv run run.py --envs CartPole-v1 --batch-size 256 --group best
uv run run.py --envs Acrobot-v1 --eps-decay 0.999 --group best
uv run run.py --envs MountainCar-v0 --algos ddqn --gamma 0.999 --group best
uv run run.py --envs MountainCar-v0 --algos dqn --gamma 0.999 --train-max-steps 200 --group best
```

**See the results:**

```
uv run mlflow ui                   # open the printed link to see all runs and charts
uv run plots.py                    # save the report charts (PNG) into charts/
```

`run.py` and `sweep.py` accept `--envs` and `--algos` to run only part of the work, e.g.
`uv run run.py --envs CartPole-v1 --algos ddqn`. `run.py` also accepts `--episodes`, `--gamma`, `--eps-decay`,
`--lr`, `--memory-size`, `--batch-size` and `--train-max-steps` to override the defaults.

**Running several terminals in parallel:** start ONE run first and wait a few seconds until it is training.
The very first run creates the MLflow database (`mlflow.db`); if several runs start at the same moment
on a missing database, they all try to create it and crash.

All runs are in the MLflow experiment `rl-assignment-3-dqn`. The MLflow data (`mlflow.db`, `mlruns/`) stays local and is not in the repo,
so after cloning, `mlflow ui` shows only the runs you train yourself. Results from our runs are in the report and in `charts/`.
