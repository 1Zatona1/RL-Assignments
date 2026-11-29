"""Hyperparameter study: change ONE hyperparameter at a time, keep the rest at default.

Each hyperparameter gets its own group (MLflow tag "group"), e.g. "CartPole-v1_dqn_lr".
In the MLflow UI, filter with  tags.group = "CartPole-v1_dqn_lr"  to compare its 3 runs.

Examples:
    uv run sweep.py                                       # everything (long)
    uv run sweep.py --envs CartPole-v1 --algos dqn        # one env, one algo
    uv run sweep.py --envs CartPole-v1 --params lr gamma  # only some hyperparameters
"""

import argparse

from run import ALGOS, DEFAULTS, ENVS, run

PARAMS = ["gamma", "eps_decay", "lr", "memory_size", "batch_size"]


def values_to_try(env_name, param):
    """A value below the default, the default itself, and a value above it."""
    default = DEFAULTS[env_name][param]
    if param == "gamma":
        return [0.9, default, 0.999]
    if param == "eps_decay":
        return [0.95, default, 0.999]
    if param == "lr":
        return [default / 10, default, default * 10]
    if param == "memory_size":
        return [default // 10, default, default * 10]
    if param == "batch_size":
        return [default // 4, default, default * 4]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", nargs="+", choices=ENVS, default=ENVS)
    parser.add_argument("--algos", nargs="+", choices=ALGOS, default=ALGOS)
    parser.add_argument("--params", nargs="+", choices=PARAMS, default=PARAMS)
    args = parser.parse_args()

    for env_name in args.envs:
        for algo in args.algos:
            for param in args.params:
                for value in values_to_try(env_name, param):
                    run(env_name, algo, overrides={param: value},
                        group=f"{env_name}_{algo}_{param}", video=False)


if __name__ == "__main__":
    main()
