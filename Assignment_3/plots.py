"""Make the report charts from the runs logged in MLflow.

For every group of runs (baseline per env, each sweep group, best setup per env) it saves
one PNG into charts/ with two plots side by side:
  left:  training episode duration (smoothed, so the trend is visible)
  right: duration of each of the 100 test episodes

Usage:
    uv run plots.py
"""

import os

import matplotlib
import mlflow
import numpy as np

matplotlib.use("Agg")  # save to files, no window
import matplotlib.pyplot as plt

from run import MLFLOW_EXPERIMENT

SMOOTH = 20  # moving average over 20 training episodes


def history(client, run_id, key):
    points = sorted(client.get_metric_history(run_id, key), key=lambda m: m.step)
    return np.array([m.value for m in points])


def plot_group(client, runs, label_of, title, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    for _, r in runs.iterrows():
        label = f"{label_of(r)} (test mean {r['metrics.test_mean_duration']:.0f})"
        train = history(client, r.run_id, "train/duration")
        smooth = np.convolve(train, np.ones(SMOOTH) / SMOOTH, mode="valid")
        left.plot(np.arange(len(smooth)) + SMOOTH, smooth, label=label)
        right.plot(history(client, r.run_id, "test/duration"), ".", label=label)
    left.set(title="Training (smoothed)", xlabel="training episode", ylabel="episode duration (steps)")
    right.set(title="Test (100 episodes, no exploration)", xlabel="test episode", ylabel="episode duration (steps)")
    left.legend(fontsize=8)
    right.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    client = mlflow.tracking.MlflowClient()
    runs = mlflow.search_runs(experiment_names=[MLFLOW_EXPERIMENT],
                              filter_string="attributes.status = 'FINISHED'")
    for folder in ("charts/baseline", "charts/sweep", "charts/best"):
        os.makedirs(folder, exist_ok=True)

    for (group, env), group_runs in runs.groupby(["tags.group", "params.env"]):
        group_runs = group_runs.sort_values("start_time")
        if group in ("baseline", "best"):
            label_of = lambda r: r["tags.mlflow.runName"]
            path = f"charts/{group}/{env}.png"
            title = f"{env}: {group} runs"
        elif group.endswith("_200steps"):  # extra MountainCar runs with the normal 200-step limit
            label_of = lambda r: r["params.algo"].upper()
            path = f"charts/baseline/{env}-2.png"
            title = f"{env}: training with the normal 200-step limit"
        else:  # sweep group, e.g. CartPole-v1_dqn_lr -> label each run by its lr value
            param = group.split("_", 2)[2]
            group_runs = group_runs.sort_values(f"params.{param}", key=lambda v: v.astype(float))
            label_of = lambda r, p=param: f"{p} = {r[f'params.{p}']}"
            path = f"charts/sweep/{group}.png"
            title = f"{group}: effect of {param}"
        plot_group(client, group_runs, label_of, title, path)
        print("saved", path)


if __name__ == "__main__":
    main()
