import os
import argparse
import time
import numpy as np

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor
from stable_baselines3.common.utils import set_random_seed

from callbacks import PPOTrainingMetricsCallback



def make_env(env_id: str, seed: int, log_dir: str):
    def _init():
        env = gym.make(env_id)
        env.reset(seed=seed)
        env = Monitor(env, filename=os.path.join(log_dir, "monitor.csv"))
        return env
    return _init


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="LunarLander-v3")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)

    # PPO hyperparams (coursework-friendly defaults)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--n_steps", type=int, default=2048)     # rollout length
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--n_epochs", type=int, default=10)
    parser.add_argument("--ent_coef", type=float, default=0.0)   # start simple
    parser.add_argument("--vf_coef", type=float, default=0.5)

    args = parser.parse_args()

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_name = f"PPO_{args.env}_seed{args.seed}_clip{args.clip_range}_{timestamp}"
    log_dir = os.path.join("logs", run_name)
    model_dir = "models"
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    set_random_seed(args.seed)

    # Vectorized env for SB3 (even if just 1 env)
    env = DummyVecEnv([make_env(args.env, args.seed, log_dir)])
    env = VecMonitor(env, filename=os.path.join(log_dir, "vecmonitor.csv"))

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_range=args.clip_range,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        verbose=1,
        tensorboard_log=log_dir,  # creates progress.csv and TB logs
        seed=args.seed,
    )

    metrics_cb = PPOTrainingMetricsCallback(log_dir=log_dir)
    model.learn(total_timesteps=args.timesteps, progress_bar=True, callback=metrics_cb)

    save_path = os.path.join(model_dir, f"{run_name}.zip")
    model.save(save_path)

    print(f"\nSaved model to: {save_path}")
    print(f"Logs saved to:  {log_dir}")
    print("Next: python plot_results.py --logdir <that log_dir> --outdir figs")


if __name__ == "__main__":
    main()
