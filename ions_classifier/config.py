from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from dnazymes.common.config import DEFAULT_MAX_LEN, OptunaConfig, build_augmentation_config_from_flat_params
from dnazymes.common.experiment import project_root


@dataclass(frozen=True)
class IonsDataPaths:
    sequencecraft_csv: Path
    dnamoredb_csv: Path


@dataclass(frozen=True)
class IonsSplitConfig:
    val_size: float = 0.15
    test_size: float = 0.15
    random_state: int = 42
    max_len: int = DEFAULT_MAX_LEN
    min_val_per_class: int = 7
    min_test_per_class: int = 7
    top_k_ions: int | None = None
    target_ions: tuple[str, ...] | None = None
    min_ion_count: int = 30
    include_other_class: bool = True
    other_label: str = "OTHER"


@dataclass(frozen=True)
class HyenaEmbeddingConfig:
    checkpoint: str = "LongSafari/hyenadna-tiny-1k-seqlen-hf"
    batch_size: int = 64


@dataclass(frozen=True)
class IonsModelConfig:
    hidden_dims: tuple[int, ...] = (128, 128)
    dropouts: tuple[float, ...] = (0.2, 0.2)
    use_batch_norm: bool = True


@dataclass(frozen=True)
class IonsTrainingConfig:
    batch_size: int = 64
    stage1_learning_rate: float = 5e-4
    stage2_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    stage1_max_epochs: int = 300
    stage1_patience: int = 50
    stage2_max_epochs: int = 200
    stage2_patience: int = 40
    train_aug_copies: int = 1
    use_pos_weight: bool = True


DEFAULT_IONS_DATA_PATHS = IonsDataPaths(
    sequencecraft_csv=project_root() / "databases" / "sequencecraft_database.csv",
    dnamoredb_csv=project_root() / "databases" / "dnamoredb_database.csv",
)
DEFAULT_IONS_SPLIT_CONFIG = IonsSplitConfig()
DEFAULT_IONS_MODEL_CONFIG = IonsModelConfig()
DEFAULT_IONS_TRAINING_CONFIG = IonsTrainingConfig()

DEFAULT_IONS_PARAMS: dict[str, Any] = {
    "hidden_dims": [128, 128],
    "dropouts": [0.2, 0.2],
    "use_batch_norm": True,
    "batch_size": 64,
    "stage1_learning_rate": 5e-4,
    "stage2_learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "stage1_max_epochs": 300,
    "stage1_patience": 50,
    "stage2_max_epochs": 200,
    "stage2_patience": 40,
    "train_aug_copies": 1,
    "use_pos_weight": True,
    "max_augs_per_seq": 2,
    "hard_aug": True,
    "rc_prob": 0.33,
    "mutate_frac": 0.05,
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
}


def _coerce_hidden_layers(params: Mapping[str, Any]) -> tuple[tuple[int, ...], tuple[float, ...]]:
    if "hidden_dims" in params:
        hidden_dims = tuple(int(value) for value in params["hidden_dims"])
        if not hidden_dims:
            raise ValueError("At least one hidden layer is required.")
        if "dropouts" in params:
            dropouts = tuple(float(value) for value in params["dropouts"])
        else:
            dropouts = tuple(float(params.get(f"dropout_{index + 1}", 0.0)) for index in range(len(hidden_dims)))
    else:
        n_hidden_layers = int(params.get("n_hidden_layers", 1))
        hidden_dims = tuple(int(params[f"hidden_dim_{index + 1}"]) for index in range(n_hidden_layers))
        dropouts = tuple(float(params.get(f"dropout_{index + 1}", 0.0)) for index in range(n_hidden_layers))

    if len(hidden_dims) != len(dropouts):
        raise ValueError("hidden_dims and dropouts must have the same length.")
    return hidden_dims, dropouts


def build_ions_configs_from_flat_params(
    params: Mapping[str, Any],
) -> tuple[IonsModelConfig, IonsTrainingConfig, dict[str, Any]]:
    hidden_dims, dropouts = _coerce_hidden_layers(params)
    model_config = IonsModelConfig(
        hidden_dims=hidden_dims,
        dropouts=dropouts,
        use_batch_norm=bool(params.get("use_batch_norm", True)),
    )
    training_config = IonsTrainingConfig(
        batch_size=int(params.get("batch_size", DEFAULT_IONS_TRAINING_CONFIG.batch_size)),
        stage1_learning_rate=float(params.get("stage1_learning_rate", DEFAULT_IONS_TRAINING_CONFIG.stage1_learning_rate)),
        stage2_learning_rate=float(params.get("stage2_learning_rate", DEFAULT_IONS_TRAINING_CONFIG.stage2_learning_rate)),
        weight_decay=float(params.get("weight_decay", DEFAULT_IONS_TRAINING_CONFIG.weight_decay)),
        stage1_max_epochs=int(params.get("stage1_max_epochs", DEFAULT_IONS_TRAINING_CONFIG.stage1_max_epochs)),
        stage1_patience=int(params.get("stage1_patience", DEFAULT_IONS_TRAINING_CONFIG.stage1_patience)),
        stage2_max_epochs=int(params.get("stage2_max_epochs", DEFAULT_IONS_TRAINING_CONFIG.stage2_max_epochs)),
        stage2_patience=int(params.get("stage2_patience", DEFAULT_IONS_TRAINING_CONFIG.stage2_patience)),
        train_aug_copies=int(params.get("train_aug_copies", DEFAULT_IONS_TRAINING_CONFIG.train_aug_copies)),
        use_pos_weight=bool(params.get("use_pos_weight", DEFAULT_IONS_TRAINING_CONFIG.use_pos_weight)),
    )
    augmentation_config = build_augmentation_config_from_flat_params(params)
    return model_config, training_config, augmentation_config


def build_ions_split_config_from_args(args: Any) -> IonsSplitConfig:
    target_ions = tuple(args.target_ions) if args.target_ions else None
    return IonsSplitConfig(
        val_size=args.val_size,
        test_size=args.test_size,
        random_state=args.seed,
        max_len=args.max_len,
        min_val_per_class=args.min_val_per_class,
        min_test_per_class=args.min_test_per_class,
        top_k_ions=args.top_k_ions,
        target_ions=target_ions,
        min_ion_count=args.min_ion_count,
        include_other_class=not args.disable_other_class,
        other_label=args.other_label,
    )


def build_embedding_config_from_args(args: Any) -> HyenaEmbeddingConfig:
    return HyenaEmbeddingConfig(
        checkpoint=args.embedding_checkpoint,
        batch_size=args.embedding_batch_size,
    )


def build_optuna_config_from_args(args: Any) -> OptunaConfig:
    return OptunaConfig(
        n_trials=args.n_trials,
        timeout_seconds=args.timeout,
        warmup_steps=args.warmup_steps,
    )
