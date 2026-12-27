import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional
import yaml


class ExperimentLogger:
    """Unified logger writing config.yaml, history.csv, results.json, and optional TensorBoard."""

    def __init__(self, run_dir: str, config: Dict[str, Any], use_tensorboard: bool = False):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.run_dir / "history.csv"
        self.results_path = self.run_dir / "results.json"
        self.config_path = self.run_dir / "config.yaml"
        self._csv_fieldnames: Optional[list] = None
        self._rows: list = []

        with open(self.config_path, "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)

        self.tb_writer = None
        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.tb_writer = SummaryWriter(log_dir=str(self.run_dir / "tb"))
            except Exception:
                self.tb_writer = None

    def log_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        row = {"epoch": epoch}
        row.update(metrics)
        self._rows.append(row)

        # Dynamically expand CSV columns if new eval metrics appear on periodic epochs
        all_keys = list(self._csv_fieldnames or [])
        changed = False
        for k in row.keys():
            if k not in all_keys:
                all_keys.append(k)
                changed = True

        if changed or not self.history_path.exists():
            self._csv_fieldnames = all_keys
            with open(self.history_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self._csv_fieldnames)
                writer.writeheader()
                for r in self._rows:
                    writer.writerow(r)
        else:
            with open(self.history_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self._csv_fieldnames)
                writer.writerow(row)

        if self.tb_writer is not None:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self.tb_writer.add_scalar(k, v, epoch)

    def save_results(self, results: Dict[str, Any]) -> None:
        with open(self.results_path, "w") as f:
            json.dump(results, f, indent=2)

    def close(self) -> None:
        if self.tb_writer is not None:
            self.tb_writer.close()
