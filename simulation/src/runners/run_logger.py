"""Per-run logging: config snapshot, epoch metrics, checkpoints, and plots."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _git_meta(cwd: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {"commit": None, "dirty": None, "branch": None}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=cwd,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        meta.update(commit=commit, branch=branch, dirty=dirty)
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return meta


class RunLogger:
    """Creates ``runs/<timestamp>_<tag>/`` and writes config, metrics, and artifacts."""

    def __init__(
        self,
        config: dict[str, Any],
        *,
        tag: str = "run",
        root: str | Path = "runs",
        vehicle_config_path: str | Path | None = None,
    ):
        self.started_at = _utc_now()
        stamp = self.started_at.strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(root) / f"{stamp}_{tag}"
        self.artifacts_dir = self.run_dir / "artifacts"
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        self._metrics_path = self.run_dir / "metrics.jsonl"
        self._metrics_path.touch()
        self.best_loss: float | None = None
        self.best_epoch: int | None = None

        if vehicle_config_path is not None:
            src = Path(vehicle_config_path)
            if src.is_file():
                shutil.copy2(src, self.run_dir / "vehicle.yaml")

        with open(self.run_dir / "config.yaml", "w") as f:
            yaml.safe_dump(config, f, default_flow_style=False, sort_keys=False)

        meta = {
            "tag": tag,
            "started_at": self.started_at.isoformat(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "git": _git_meta(Path.cwd()),
        }
        self._write_json(self.run_dir / "meta.json", meta)
        print(f"[run] logging to {self.run_dir.resolve()}")

    def log_epoch(self, metrics: dict[str, Any]) -> None:
        """Append one metrics row and print a short status line."""
        row = dict(metrics)
        row.setdefault("wall_time", _utc_now().isoformat())
        with open(self._metrics_path, "a") as f:
            f.write(json.dumps(row, default=_json_default) + "\n")

        epoch = row.get("epoch", "?")
        loss = row.get("loss")
        loss_str = f"{loss:.6f}" if isinstance(loss, (int, float)) else str(loss)
        extras = []
        if "loss_att" in row and "loss_rate" in row:
            extras.append(f"att={row['loss_att']:.6f}")
            extras.append(f"rate={row['loss_rate']:.6f}")
        if "max_tilt_deg" in row:
            extras.append(f"tilt={row['max_tilt_deg']:.2f}°")
        if "grad_norm" in row and row["grad_norm"] is not None:
            extras.append(f"grad={row['grad_norm']:.4f}")
        suffix = f" ({', '.join(extras)})" if extras else ""
        print(f"Epoch {epoch} — loss: {loss_str}{suffix}")

        if isinstance(loss, (int, float)):
            if self.best_loss is None or loss < self.best_loss:
                self.best_loss = float(loss)
                self.best_epoch = int(epoch) if isinstance(epoch, int) else None

    def save_checkpoint(self, name: str, payload: dict[str, Any]) -> Path:
        path = self.checkpoints_dir / name
        if not path.suffix:
            path = path.with_suffix(".pt")
        torch.save(payload, path)
        return path

    def save_figure(self, fig, name: str) -> Path:
        path = self.artifacts_dir / name
        if not path.suffix:
            path = path.with_suffix(".png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        return path

    def save_npz(self, name: str, **arrays) -> Path:
        path = self.artifacts_dir / name
        if not path.suffix:
            path = path.with_suffix(".npz")
        # local import keeps numpy optional at module import for non-array callers
        import numpy as np

        np.savez_compressed(path, **arrays)
        return path

    def finish(self, summary: dict[str, Any] | None = None) -> Path:
        ended = _utc_now()
        payload = {
            "started_at": self.started_at.isoformat(),
            "ended_at": ended.isoformat(),
            "duration_s": (ended - self.started_at).total_seconds(),
            "run_dir": str(self.run_dir.resolve()),
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
        }
        if summary:
            payload.update(summary)
        path = self.run_dir / "summary.json"
        self._write_json(path, payload)
        print(f"[run] finished → {path}")
        return path

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        with open(path, "w") as f:
            json.dump(payload, f, indent=2, default=_json_default)
            f.write("\n")


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
