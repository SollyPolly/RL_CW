import os
import argparse
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def read_monitor_csv(monitor_path: str) -> pd.DataFrame:
    """
    SB3 Monitor CSV has a JSON header line beginning with '#'.
    We'll skip comment lines and load the rest.
    Columns typically: r, l, t (reward, episode length, time).
    """
    df = pd.read_csv(monitor_path, comment="#")
    return df


def find_progress_csv(logdir: str) -> str | None:
    # SB3 writes progress.csv in tensorboard log folder (often logdir/PPO_*/ or directly logdir/)
    candidates = glob.glob(os.path.join(logdir, "**", "progress.csv"), recursive=True)
    return candidates[0] if candidates else None


def smooth(y, window=20):
    if len(y) < window:
        return y
    return pd.Series(y).rolling(window=window, min_periods=1).mean().to_numpy()


def plot_learning_curve(logdir: str, outdir: str):
    monitor_path = os.path.join(logdir, "monitor.csv")
    if not os.path.exists(monitor_path):
        raise FileNotFoundError(f"monitor.csv not found in {logdir}")

    df = read_monitor_csv(monitor_path)

    # Use cumulative episodes as x if timesteps not available; approximate steps via episode length.
    steps = np.cumsum(df["l"].to_numpy())
    rewards = df["r"].to_numpy()

    plt.figure()
    plt.plot(steps, smooth(rewards, window=20))
    plt.xlabel("Environment steps (approx.)")
    plt.ylabel("Episode return")
    plt.title("PPO Learning Curve (smoothed)")
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "fig_learning_curve.png")
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved:", outpath)


def plot_ppo_metrics(logdir: str, outdir: str):
    metrics_csv = os.path.join(logdir, "metrics.csv")

    if os.path.exists(metrics_csv):
        df = pd.read_csv(metrics_csv)
        xcol = "timesteps"

        plt.figure()
        for col, label in [
            ("train/approx_kl", "approx_kl"),
            ("train/clip_fraction", "clip_fraction"),
            ("train/entropy_loss", "entropy_loss"),
        ]:
            if col in df.columns:
                plt.plot(df[xcol], smooth(df[col].to_numpy(), window=5), label=label)

        plt.xlabel("Training timesteps")
        plt.ylabel("Metric value (smoothed)")
        plt.title("PPO Training Diagnostics")
        plt.legend()
        os.makedirs(outdir, exist_ok=True)
        outpath = os.path.join(outdir, "fig_metrics.png")
        plt.savefig(outpath, dpi=200, bbox_inches="tight")
        plt.close()
        print("Saved:", outpath)
        return

    # fallback to old behaviour
    progress_path = find_progress_csv(logdir)
    if progress_path is None:
        print("No progress.csv or metrics.csv found. Skipping metrics plot.")
        return


def plot_ablation(logs_root: str, outdir: str):
    """
    Scan logs_root for runs and overlay their learning curves.
    Assumes train.py creates logs/run_name/monitor.csv
    """
    run_dirs = sorted([p for p in glob.glob(os.path.join(logs_root, "PPO_*")) if os.path.isdir(p)])
    if not run_dirs:
        print(f"No PPO_* runs found under {logs_root}")
        return

    plt.figure()
    for run in run_dirs:
        monitor_path = os.path.join(run, "monitor.csv")
        if not os.path.exists(monitor_path):
            continue
        df = read_monitor_csv(monitor_path)
        steps = np.cumsum(df["l"].to_numpy())
        rewards = smooth(df["r"].to_numpy(), window=20)

        label = os.path.basename(run)
        # make label shorter for plot readability
        label = label.replace("PPO_LunarLander-v3_", "").replace("_", " ")
        plt.plot(steps, rewards, label=label[:60])

    plt.xlabel("Environment steps (approx.)")
    plt.ylabel("Episode return")
    plt.title("Ablation: PPO clip_range comparison (smoothed)")
    plt.legend(fontsize=8)
    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, "fig_ablation_learning_curve.png")
    plt.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved:", outpath)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", type=str, default=None, help="Path to one run folder in logs/")
    parser.add_argument("--ablation", type=str, default=None, help="Path to logs/ to scan PPO_* runs")
    parser.add_argument("--outdir", type=str, default="figs")
    args = parser.parse_args()

    if args.logdir:
        plot_learning_curve(args.logdir, args.outdir)
        plot_ppo_metrics(args.logdir, args.outdir)

    if args.ablation:
        plot_ablation(args.ablation, args.outdir)


if __name__ == "__main__":
    main()
