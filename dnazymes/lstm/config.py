from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..common.config import TrainingConfig, build_augmentation_config_from_flat_params, build_training_config_from_flat_params


@dataclass(frozen=True)
class LSTMModelConfig:
    emb_dim: int = 64
    hidden_dim: int = 512
    num_layers: int = 1
    dropout: float = 0.2900581282031752

NOTEBOOK_BEST_PARAMS: dict[str, float | int | bool] = {
    "max_augs_per_seq": 2,
    "hard_aug": True,
    "rc_prob": 0.3389443903016291,
    "mutate_frac": 0.12811314649326236,
    "use_inversion": True,
    "invert_min": 1,
    "invert_max": 13,
    "use_shift": False,
    "shift_min": 1,
    "shift_max": 0,
    "use_deletion": True,
    "delete_min": 0,
    "delete_max": 3,
    "use_insertion": False,
    "insert_min": 0,
    "insert_max": 0,
    "batch_size": 32,
    "weight_decay": 0.013207319404802926,
    "s1_lr": 0.0011513252922045623,
    "s2_lr": 0.00016137558563392282,
    "s3_lr": 7.475553121642862e-05,
    "emb_dim": 32,
    "hidden_dim": 512,
    "num_layers": 1,
    "dropout": 0.23019729515991194,
}


DEFAULT_LSTM_MODEL_CONFIG = LSTMModelConfig()


def build_lstm_configs_from_flat_params(
    params: Mapping[str, Any],
) -> tuple[LSTMModelConfig, TrainingConfig, dict[str, Any]]:
    model_config = LSTMModelConfig(
        emb_dim=int(params["emb_dim"]),
        hidden_dim=int(params["hidden_dim"]),
        num_layers=int(params["num_layers"]),
        dropout=float(params["dropout"]),
    )
    training_config = build_training_config_from_flat_params(params)
    augmentation_config = build_augmentation_config_from_flat_params(params)
    return model_config, training_config, augmentation_config
