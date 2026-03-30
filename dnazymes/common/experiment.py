from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .config import DataPaths, DataSplitConfig


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_data_paths(root: Path) -> DataPaths:
    return DataPaths(
        rna_cleaving_sequences=root / "databases" / "rna_cleaving_sequences.txt",
        all_dnazyme_sequences=root / "databases" / "dnazyme_sequences.txt",
    )


def load_flat_params(params_json: Path | None, defaults: Mapping[str, Any]) -> dict[str, Any]:
    if params_json is None:
        return dict(defaults)
    payload = json.loads(params_json.read_text())
    if "best_params" in payload:
        payload = payload["best_params"]
    return dict(payload)


def build_split_config_from_args(args: Any) -> DataSplitConfig:
    return DataSplitConfig(
        val_size=args.val_size,
        test_size=args.test_size,
        random_state=args.seed,
        max_len=args.max_len,
    )
