# SPDX-License-Identifier: CC0-1.0
"""Global workstation configuration loader (`config.yml` with `config.example.yml` defaults)."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import torch
import yaml


@dataclass(frozen=True)
class LabGlobalConfig:
    """Repository-wide runtime defaults loaded from `config.yml` when present."""

    device: str = "auto"            # "auto" | "gpu" | "cuda" | "cuda:<idx>" | "cpu"
    data_dir: str = "./data"        # scratch dataset & checkpoint cache root
    output_dir: str = "experiment"  # "experiment" (drops into <exp_dir>/receipts/) or external path

    def resolve_device(self, cli_override: str | None = None) -> torch.device:
        raw = (cli_override or self.device).strip().lower()
        if raw == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if raw in ("gpu", "cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError(f"Device '{raw}' requested in config/CLI, but CUDA is unavailable")
            return torch.device("cuda")
        if raw.startswith("cuda:"):
            if not torch.cuda.is_available():
                raise RuntimeError(f"Device '{raw}' requested in config/CLI, but CUDA is unavailable")
            return torch.device(raw)
        if raw == "cpu":
            return torch.device("cpu")
        raise ValueError(f"Unsupported device '{raw}'; expected 'auto', 'gpu', 'cuda', 'cuda:<idx>', or 'cpu'")

    def resolve_paths(
        self,
        *,
        repo_root: Path,
        exp_dir: Path,
        exp_slug: str,
        cli_output_dir: str | None = None,
        publish_receipts: bool = False,
    ) -> tuple[Path, Path]:
        """Resolve `(data_cache_dir, run_output_dir)` for an experiment."""
        d_root = Path(self.data_dir)
        if not d_root.is_absolute():
            d_root = (repo_root / d_root).resolve()
        data_cache = d_root / exp_slug

        target_out = "experiment" if publish_receipts else (cli_output_dir or self.output_dir)
        if target_out in ("", "experiment"):
            out_dir = exp_dir / "receipts"
        else:
            o_root = Path(target_out)
            if not o_root.is_absolute():
                o_root = (repo_root / o_root).resolve()
            out_dir = o_root / exp_slug
        return data_cache, out_dir


def load_global_config(repo_root: Path, config_path: str | Path | None = None) -> LabGlobalConfig:
    """Load `config.yml` if present (or explicit `config_path`); otherwise return clean defaults."""
    target = Path(config_path) if config_path is not None else (repo_root / "config.yml")
    if not target.exists():
        if config_path is not None:
            raise FileNotFoundError(f"Global config file not found: {target}")
        return LabGlobalConfig()

    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if raw is None:
        return LabGlobalConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"Global config {target} must be a YAML mapping")

    allowed = {f.name for f in fields(LabGlobalConfig)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in {target}: {unknown}")
    return LabGlobalConfig(**{k: str(v) for k, v in raw.items() if v is not None})
