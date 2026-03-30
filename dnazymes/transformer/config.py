from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..common.config import TrainingConfig, build_augmentation_config_from_flat_params, build_training_config_from_flat_params


@dataclass(frozen=True)
class TransformerModelConfig:
    emb_dim: int = 128
    num_heads: int = 4
    ff_dim: int = 256
    num_layers: int = 4
    dropout: float = 0.1
    max_len: int = 125


DEFAULT_TRANSFORMER_PARAMS: dict[str, float | int | bool] = {
    "max_augs_per_seq": 2,
    "hard_aug": True,
    "rc_prob": 0.331261142176991,
    "mutate_frac": 0.04675666141341164,
    "use_inversion": False,
    "invert_min": 1,
    "invert_max": 0,
    "use_shift": False,
    "shift_min": 1,
    "shift_max": 0,
    "use_deletion": False,
    "delete_min": 0,
    "delete_max": 0,
    "use_insertion": False,
    "insert_min": 0,
    "insert_max": 0,
    "batch_size": 64,
    "weight_decay": 0.02,
    "s1_lr": 0.0015,
    "s2_lr": 0.0008,
    "s3_lr": 0.0002,
    "emb_dim": 128,
    "num_heads": 4,
    "ff_dim": 256,
    "num_layers": 4,
    "dropout": 0.1,
}


DEFAULT_TRANSFORMER_MODEL_CONFIG = TransformerModelConfig()
DEFAULT_TRAIN_PARAMS = DEFAULT_TRANSFORMER_PARAMS


def build_transformer_configs_from_flat_params(
    params: Mapping[str, Any],
) -> tuple[TransformerModelConfig, TrainingConfig, dict[str, Any]]:
    model_config = TransformerModelConfig(
        emb_dim=int(params["emb_dim"]),
        num_heads=int(params["num_heads"]),
        ff_dim=int(params["ff_dim"]),
        num_layers=int(params["num_layers"]),
        dropout=float(params["dropout"]),
        max_len=int(params.get("max_len", 125)),
    )
    training_config = build_training_config_from_flat_params(params)
    augmentation_config = build_augmentation_config_from_flat_params(params)
    return model_config, training_config, augmentation_config
