"""Gymnasium run script: train a DQN/DDQN agent, test it 100 times, record a video.

Everything is logged to MLflow (view it with `uv run mlflow ui`).

Examples:
    uv run run.py                                   # all 3 envs x (dqn, ddqn), default settings
    uv run run.py --envs CartPole-v1 --algos ddqn   # a single run
    uv run run.py --envs Acrobot-v1 --algos dqn --lr 0.0005 --gamma 0.95
    uv run run.py --envs CartPole-v1 --algos ddqn --lr 0.0001 --group best   # label the run "best"
"""

import argparse
import time

import gymnasium as gym
import numpy as np
import mlflow
import torch
from gymnasium.wrappers import RecordVideo

from dqn import DQNAgent

# The network is tiny: one CPU thread is faster than many (less overhead),
# and it lets several runs go in parallel without slowing each other down.
torch.set_num_threads(1)

ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]
ALGOS = ["dqn", "ddqn"]

# Default (baseline) hyperparameters for each environment.
DEFAULTS = {
    "CartPole-v1": dict(episodes=600, gamma=0.99, eps_decay=0.99, lr=1e-4,
                        memory_size=50_000, batch_size=64),
    "Acrobot-v1": dict(episodes=300, gamma=0.99, eps_decay=0.98, lr=1e-3,
                       memory_size=10_000, batch_size=128),
    "MountainCar-v0": dict(episodes=400, gamma=0.99, eps_decay=0.98, lr=1e-3,
                           memory_size=50_000, batch_size=64),
}

# MountainCar only: during TRAINING an episode may last 1000 steps instead of 200,
# otherwise random exploration never reaches the flag (see Report.md).
# Testing always uses the normal limit.
TRAIN_MAX_STEPS = {"MountainCar-v0": 1000}

# Fixed settings (not part of the hyperparameter study).
EPS_START = 1.0
EPS_END = 0.05
TARGET_UPDATE = 500
TEST_EPISODES = 100
MLFLOW_EXPERIMENT = "rl-assignment-3-dqn"


def train(agent, env, config):
    epsilon = EPS_START
    for episode in range(config["episodes"]):
        state, _ = env.reset()
        total_reward, duration, done = 0, 0, False

        while not done:
            action = agent.select_action(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            # store `terminated` only: hitting the time limit (truncated) is not a real end
            agent.memory.push(state, action, reward, next_state, terminated)
            agent.learn()

            state = next_state
            total_reward += reward
            duration += 1
            done = terminated or truncated

        epsilon = max(EPS_END, epsilon * config["eps_decay"])
        mlflow.log_metrics({"train/reward": total_reward, "train/duration": duration,
                            "train/epsilon": epsilon}, step=episode)


def test(agent, env):
    """Run the greedy agent (no exploration) and return the episode durations."""
    durations = []
    for episode in range(TEST_EPISODES):
        state, _ = env.reset()
        total_reward, duration, done = 0, 0, False

        while not done:
            action = agent.select_action(state, epsilon=0)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            duration += 1
            done = terminated or truncated

        durations.append(duration)
        mlflow.log_metrics({"test/duration": duration, "test/reward": total_reward},
                           step=episode)
    return durations


def record_video(agent, env_name, name):
    """Record one greedy episode into videos/<run name>-episode-0.mp4 and attach it to the MLflow run."""
    env = gym.make(env_name, render_mode="rgb_array")
    env = RecordVideo(env, video_folder="videos", name_prefix=name,
                      episode_trigger=lambda episode: True)
    state, _ = env.reset()
    done = False
    while not done:
        action = agent.select_action(state, epsilon=0)
        state, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    env.close()

    video_path = f"videos/{name}-episode-0.mp4"
    mlflow.log_artifact(video_path, artifact_path="video")


def run(env_name, algo, overrides=None, group="baseline", video=True):
    """One full experiment: train, test, (optionally) record. One MLflow run."""
    config = {**DEFAULTS[env_name], "train_max_steps": TRAIN_MAX_STEPS.get(env_name),
              **(overrides or {}), "env": env_name, "algo": algo}
    # the environment's own step limit is not added to the name (it is the default)
    env_limit = gym.spec(env_name).max_episode_steps
    name = f"{env_name}_{algo}" + "".join(f"_{k}={v}" for k, v in (overrides or {}).items()
                                          if not (k == "train_max_steps" and v == env_limit))
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    # the "group" tag marks which sweep group a run belongs to (e.g. CartPole-v1_dqn_lr)
    mlflow.start_run(run_name=name, tags={"group": group})
    mlflow.log_params(config)

    # None = the environment's normal time limit
    train_env = gym.make(env_name, max_episode_steps=config["train_max_steps"])
    test_env = gym.make(env_name)
    agent = DQNAgent(
        n_states=test_env.observation_space.shape[0],
        n_actions=test_env.action_space.n,
        double=(algo == "ddqn"),
        gamma=config["gamma"],
        lr=config["lr"],
        memory_size=config["memory_size"],
        batch_size=config["batch_size"],
        target_update=TARGET_UPDATE,
    )

    start = time.time()
    train(agent, train_env, config)
    train_time = time.time() - start

    durations = test(agent, test_env)
    train_env.close()
    test_env.close()

    mlflow.log_metrics({"train_time_sec": train_time,
                        "test_mean_duration": float(np.mean(durations)),
                        "test_std_duration": float(np.std(durations))})
    print(f"{name}: trained in {train_time:.0f}s, test duration "
          f"{np.mean(durations):.1f} +- {np.std(durations):.1f}")

    if video:
        record_video(agent, env_name, name)
    mlflow.end_run()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", nargs="+", choices=ENVS, default=ENVS)
    parser.add_argument("--algos", nargs="+", choices=ALGOS, default=ALGOS)
    # optional overrides of the default hyperparameters
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--eps-decay", type=float)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--memory-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--train-max-steps", type=int, help="max steps per training episode (e.g. 200 for MountainCar)")
    parser.add_argument("--group", default="baseline", help='label for the run in MLflow, e.g. "best"')
    args = parser.parse_args()

    overrides = {key: value for key, value in vars(args).items()
                 if key not in ("envs", "algos", "group") and value is not None}
    for env_name in args.envs:
        for algo in args.algos:
            run(env_name, algo, overrides, group=args.group)


if __name__ == "__main__":
    main()
