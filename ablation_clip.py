import os
import subprocess
import argparse


def run(env: str, timesteps: int, seed: int, clip: float):
    cmd = [
        "python", "train.py",
        "--env", env,
        "--timesteps", str(timesteps),
        "--seed", str(seed),
        "--clip_range", str(clip),
    ]
    print("\nRunning:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="LunarLander-v3")
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--clips", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    args = parser.parse_args()

    for clip in args.clips:
        run(args.env, args.timesteps, args.seed, clip)

    print("\nDone. Now run: python plot_results.py --ablation logs --outdir figs")


if __name__ == "__main__":
    main()
