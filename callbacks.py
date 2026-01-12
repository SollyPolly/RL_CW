import os
import csv
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class PPOTrainingMetricsCallback(BaseCallback):
    """
    Logs PPO training diagnostics to a CSV so you can plot them reliably:
      - approx_kl
      - clip_fraction
      - entropy_loss
      - value_loss
      - policy_gradient_loss
    These keys are present in SB3's logger during training.
    """
    def __init__(self, log_dir: str, filename: str = "metrics.csv", verbose: int = 0):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.path = os.path.join(log_dir, filename)
        self._file = None
        self._writer = None
        self._header_written = False

        self.fields = [
            "timesteps",
            "train/approx_kl",
            "train/clip_fraction",
            "train/entropy_loss",
            "train/value_loss",
            "train/policy_gradient_loss",
        ]

    def _on_training_start(self) -> None:
        os.makedirs(self.log_dir, exist_ok=True)
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.fields)
        self._writer.writeheader()
        self._header_written = True

    def _on_training_end(self) -> None:
        if self._file is not None:
            self._file.close()

    def _on_step(self) -> bool:
        # only log when SB3 writes a training update (not every env step)
        return True

    def _on_rollout_end(self) -> None:
        # logger may not have all keys every time; handle missing gracefully
        row = {"timesteps": int(self.num_timesteps)}
        for k in self.fields[1:]:
            v = self.model.logger.name_to_value.get(k, np.nan)
            # SB3 can store numpy scalars
            try:
                v = float(v)
            except Exception:
                v = np.nan
            row[k] = v

        self._writer.writerow(row)
        self._file.flush()
