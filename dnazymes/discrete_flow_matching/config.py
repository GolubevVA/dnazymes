from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from dnazymes.common.config import TrainingConfig, build_augmentation_config_from_flat_params, build_training_config_from_flat_params


@dataclass(frozen=True)
class DiscreteFlowMatchingModelConfig:
    denoiser: str = "cnn"
    dropout: float = 0.1
    cnn_hidden_dim: int = 128
    cnn_num_stacks: int = 4
    cnn_kernel_size: int = 9
    cnn_dilation_growth: int = 2
    cnn_max_dilation: int = 16
    cnn_stochastic_depth_prob: float = 0.2
    cnn_time_embed_scale: float = 30.0
    transformer_hidden_size: int = 256
    transformer_cond_dim: int = 256
    transformer_n_heads: int = 8
    transformer_n_blocks: int = 8


@dataclass(frozen=True)
class DiscreteFlowMatchingFlowConfig:
    source_distribution: str = "mask"
    epsilon: float = 1e-3
    warmup_steps: int = 0
    scheduler_power: int = 2


DEFAULT_MODEL_CONFIG = DiscreteFlowMatchingModelConfig()
DEFAULT_FLOW_CONFIG = DiscreteFlowMatchingFlowConfig()

DEFAULT_PARAMS: dict[str, Any] = {
    "denoiser": "cnn",
    "source_distribution": "mask",
    "epsilon": 1e-3,
    "warmup_steps": 0,
    "scheduler_power": 2,
    "batch_size": 16,
    "weight_decay": 1e-5,
    "s1_lr": 2e-4,
    "s2_lr": 1e-4,
    "s3_lr": 3e-5,
    "dropout": 0.1,
    "cnn_hidden_dim": 256,
    "cnn_num_stacks": 4,
    "cnn_kernel_size": 9,
    "cnn_dilation_growth": 2,
    "cnn_max_dilation": 16,
    "cnn_stochastic_depth_prob": 0.25,
    "cnn_time_embed_scale": 30.0,
    "transformer_hidden_size": 256,
    "transformer_cond_dim": 256,
    "transformer_n_heads": 8,
    "transformer_n_blocks": 8,
    "max_augs_per_seq": 2,
    "hard_aug": False,
    "rc_prob": 0.1,
    "mutate_frac": 0.068,
    "use_inversion": True,
    "invert_min": 0,
    "invert_max": 5,
    "use_shift": True,
    "shift_min": 0,
    "shift_max": 5,
    "use_deletion": True,
    "delete_min": 0,
    "delete_max": 4,
    "use_insertion": False,
    "insert_min": 1,
    "insert_max": 5,
}


def build_configs_from_flat_params(
    params: Mapping[str, Any],
) -> tuple[DiscreteFlowMatchingModelConfig, TrainingConfig, DiscreteFlowMatchingFlowConfig, dict[str, Any]]:
    denoiser = str(params.get("denoiser", DEFAULT_MODEL_CONFIG.denoiser)).lower()
    if denoiser not in {"cnn", "transformer"}:
        raise ValueError("denoiser must be one of: cnn, transformer")

    source_distribution = str(params.get("source_distribution", DEFAULT_FLOW_CONFIG.source_distribution)).lower()
    if source_distribution not in {"uniform", "mask"}:
        raise ValueError("source_distribution must be one of: uniform, mask")

    model_config = DiscreteFlowMatchingModelConfig(
        denoiser=denoiser,
        dropout=float(params.get("dropout", DEFAULT_MODEL_CONFIG.dropout)),
        cnn_hidden_dim=int(params.get("cnn_hidden_dim", DEFAULT_MODEL_CONFIG.cnn_hidden_dim)),
        cnn_num_stacks=int(params.get("cnn_num_stacks", DEFAULT_MODEL_CONFIG.cnn_num_stacks)),
        cnn_kernel_size=int(params.get("cnn_kernel_size", DEFAULT_MODEL_CONFIG.cnn_kernel_size)),
        cnn_dilation_growth=int(params.get("cnn_dilation_growth", DEFAULT_MODEL_CONFIG.cnn_dilation_growth)),
        cnn_max_dilation=int(params.get("cnn_max_dilation", DEFAULT_MODEL_CONFIG.cnn_max_dilation)),
        cnn_stochastic_depth_prob=float(
            params.get("cnn_stochastic_depth_prob", DEFAULT_MODEL_CONFIG.cnn_stochastic_depth_prob)
        ),
        cnn_time_embed_scale=float(params.get("cnn_time_embed_scale", DEFAULT_MODEL_CONFIG.cnn_time_embed_scale)),
        transformer_hidden_size=int(params.get("transformer_hidden_size", DEFAULT_MODEL_CONFIG.transformer_hidden_size)),
        transformer_cond_dim=int(params.get("transformer_cond_dim", DEFAULT_MODEL_CONFIG.transformer_cond_dim)),
        transformer_n_heads=int(params.get("transformer_n_heads", DEFAULT_MODEL_CONFIG.transformer_n_heads)),
        transformer_n_blocks=int(params.get("transformer_n_blocks", DEFAULT_MODEL_CONFIG.transformer_n_blocks)),
    )
    if model_config.cnn_kernel_size <= 0 or model_config.cnn_kernel_size % 2 == 0:
        raise ValueError("cnn_kernel_size must be a positive odd integer")
    if model_config.cnn_dilation_growth <= 0:
        raise ValueError("cnn_dilation_growth must be positive")
    if model_config.cnn_max_dilation <= 0:
        raise ValueError("cnn_max_dilation must be positive")
    if not 0.0 <= model_config.cnn_stochastic_depth_prob < 1.0:
        raise ValueError("cnn_stochastic_depth_prob must be in [0, 1)")
    if model_config.cnn_time_embed_scale <= 0:
        raise ValueError("cnn_time_embed_scale must be positive")
    if model_config.transformer_hidden_size % model_config.transformer_n_heads != 0:
        raise ValueError("transformer_hidden_size must be divisible by transformer_n_heads")

    training_config = build_training_config_from_flat_params(params)
    flow_config = DiscreteFlowMatchingFlowConfig(
        source_distribution=source_distribution,
        epsilon=float(params.get("epsilon", DEFAULT_FLOW_CONFIG.epsilon)),
        warmup_steps=int(params.get("warmup_steps", DEFAULT_FLOW_CONFIG.warmup_steps)),
        scheduler_power=int(params.get("scheduler_power", DEFAULT_FLOW_CONFIG.scheduler_power)),
    )
    augmentation_config = build_augmentation_config_from_flat_params(params)
    return model_config, training_config, flow_config, augmentation_config
