import os
import subprocess
import time

# ===== USER SETTINGS =====
ENV = "Acrobot-v1" #"CartPole-v1"
TIMESTEPS = 150_000
SEED = 0
CLIPS = [0.1, 0.2, 0.3]

FIG_DIR = r"C:\Code_From_OneDrive\RL_CW\figs"
LOG_DIR = "logs"
# =========================


def run(cmd):
    print("\n>>>", " ".join(cmd))
    subprocess.run(cmd, check=True)


def newest_logdir(base="logs"):
    runs = [
        os.path.join(base, d)
        for d in os.listdir(base)
        if os.path.isdir(os.path.join(base, d))
    ]
    return max(runs, key=os.path.getmtime)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)

    print("\n=== 1. Running main PPO experiment ===")
    run([
        "python", "train.py",
        "--env", ENV,
        "--timesteps", str(TIMESTEPS),
        "--seed", str(SEED),
        "--clip_range", "0.2",
    ])

    time.sleep(1)
    main_run = newest_logdir(LOG_DIR)

    print("\n=== 2. Plotting learning curve + metrics ===")
    run([
        "python", "plot_results.py",
        "--logdir", main_run,
        "--outdir", FIG_DIR,
    ])

    print("\n=== 3. Running ablation study (clip_range) ===")
    for clip in CLIPS:
        run([
            "python", "train.py",
            "--env", ENV,
            "--timesteps", str(TIMESTEPS),
            "--seed", str(SEED),
            "--clip_range", str(clip),
        ])

    print("\n=== 4. Plotting ablation results ===")
    run([
        "python", "plot_results.py",
        "--ablation", LOG_DIR,
        "--outdir", FIG_DIR,
    ])

    print("\n=== DONE ===")
    print("Figures saved to:")
    print(FIG_DIR)


if __name__ == "__main__":
    main()
