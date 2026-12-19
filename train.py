"""Train a Briscola policy with MaskablePPO self-play, then evaluate and save it.

Examples::

    python train.py --players 2 --steps 1000000 --seed 0
    python train.py --players 4 --opponent pool --steps 2000000 --mlflow

Each run writes ``<out>/briscola_<n>p_<tag>.zip``, the ONNX export next to it, and a JSON
file with the config and evaluation tables (per seat vs random and vs heuristic, 95% Wilson
CIs, ties split). With ``--mlflow`` the same config, metrics and files are logged to MLflow.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict

import torch as th
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback

from lib.briscola_env.opponents import SnapshotPool
from lib.briscola_env.rewards import terminal_rewards
from lib.briscola_env.selfplay_env import SelfPlayEnv
from lib.eval import HeuristicAgent, ModelAgent, RandomAgent, evaluate_by_seat, random_baseline

HYPERPARAMS = dict(
    n_steps=160,
    batch_size=40,
    learning_rate=3e-4,
    ent_coef=0.01,
    vf_coef=0.65,
    gamma=1.0,
    gae_lambda=0.95,
    normalize_advantage=True,
)


class SnapshotCallback(BaseCallback):
    """Adds a frozen copy of the policy to ``pool`` every ``every`` environment steps."""

    def __init__(self, pool: SnapshotPool, every: int):
        super().__init__()
        self.pool = pool
        self.every = every

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every == 0:
            self.pool.add_snapshot(self.model)
        return True


def reward_definition(players: int, mode: str) -> str:
    """Human-readable reward table, logged with each run."""
    if players == 2:
        examples = {"win": [70, 50], "draw": [60, 60]}
    else:
        examples = {"win": [50, 30, 25, 15], "tie_top": [40, 40, 25, 15]}
    rows = {k: [round(r, 3) for r in terminal_rewards(v, mode)] for k, v in examples.items()}
    return f"mode={mode}, terminal only, outcome + 0.25*points/120; examples {examples} -> {rows}"


def evaluate(agent, players: int, n_games: int, seed: int) -> dict:
    """Agent in every seat vs random and vs heuristic opponents, plus the random baseline."""
    base = random_baseline(players, n_games, seed)
    vs_random = evaluate_by_seat(agent, lambda s: RandomAgent(s), players, n_games, seed + 1)
    vs_heur = evaluate_by_seat(agent, lambda s: HeuristicAgent(), players, n_games, seed + 2)
    return {
        "random_baseline": [asdict(s) for s in base],
        "vs_random": [asdict(vs_random[s][s]) for s in range(players)],
        "vs_heuristic": [asdict(vs_heur[s][s]) for s in range(players)],
    }


def train(args) -> dict:
    th.set_num_threads(args.threads)
    env = ActionMasker(
        SelfPlayEnv(args.players, reward_mode=args.reward_mode), lambda e: e.action_mask()
    )
    env.reset(seed=args.seed)
    model = MaskablePPO(MaskableActorCriticPolicy, env, seed=args.seed, verbose=0, **HYPERPARAMS)
    callbacks = []
    if args.opponent == "pool":
        pool = SnapshotPool(model, max_size=args.pool_size, p_live=args.p_live, seed=args.seed)
        env.unwrapped.set_opponent(pool)
        callbacks.append(SnapshotCallback(pool, args.snapshot_every))
    else:
        env.unwrapped.set_opponent(ModelAgent(model, deterministic=False, seed=args.seed))

    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=callbacks)
    train_seconds = time.time() - t0

    tag = args.tag or f"{args.opponent}_{args.steps // 1000}k_s{args.seed}"
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"briscola_{args.players}p_{tag}")
    model.save(stem + ".zip")

    from lib.onnxable import export_onnx

    onnx_path = export_onnx(stem + ".zip", stem + ".onnx")

    t1 = time.time()
    results = evaluate(ModelAgent(model, deterministic=True), args.players, args.eval_games, 1000)
    report = {
        "config": {**vars(args), "hyperparams": HYPERPARAMS},
        "reward": reward_definition(args.players, args.reward_mode),
        "train_seconds": round(train_seconds),
        "eval_seconds": round(time.time() - t1),
        "model": stem + ".zip",
        "onnx": onnx_path,
        **results,
    }
    with open(stem + ".json", "w") as f:
        json.dump(report, f, indent=1)
    if args.mlflow:
        log_mlflow(report, stem)
    return report


def log_mlflow(report: dict, stem: str) -> None:
    import mlflow

    cfg = report["config"]
    mlflow.set_experiment(f"briscola-{cfg['players']}p")
    with mlflow.start_run(run_name=os.path.basename(stem)):
        mlflow.log_params({k: v for k, v in cfg.items() if k != "hyperparams"})
        mlflow.log_params(cfg["hyperparams"])
        mlflow.log_param("reward", report["reward"])
        for table in ("vs_random", "vs_heuristic", "random_baseline"):
            for seat, s in enumerate(report[table]):
                mlflow.log_metric(f"{table}_seat{seat}", s["rate"])
                mlflow.log_metric(f"{table}_seat{seat}_lo", s["lo"])
        mlflow.log_metric("train_seconds", report["train_seconds"])
        for ext in (".zip", ".onnx", ".json"):
            mlflow.log_artifact(stem + ext)


def summary(report: dict) -> str:
    lines = [f"{report['model']}  (train {report['train_seconds']}s)"]
    for table in ("random_baseline", "vs_random", "vs_heuristic"):
        cells = "  ".join(
            f"s{i} {100 * s['rate']:.1f} [{100 * s['lo']:.1f},{100 * s['hi']:.1f}]"
            for i, s in enumerate(report[table])
        )
        lines.append(f"  {table:<16} {cells}")
    return "\n".join(lines)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--players", type=int, choices=(2, 4), default=2)
    p.add_argument("--steps", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reward-mode", choices=("rank", "winner"), default="rank")
    p.add_argument("--opponent", choices=("self", "pool"), default="self")
    p.add_argument("--snapshot-every", type=int, default=50_000)
    p.add_argument("--pool-size", type=int, default=20)
    p.add_argument("--p-live", type=float, default=0.5)
    p.add_argument("--eval-games", type=int, default=5000)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", default="models")
    p.add_argument("--tag", default=None)
    p.add_argument("--mlflow", action="store_true")
    print(summary(train(p.parse_args(argv))))


if __name__ == "__main__":
    main()
