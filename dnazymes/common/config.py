from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

import torch

PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
DNA_ALPHABET = "ACGT"
DEFAULT_MAX_LEN = 125


@dataclass(frozen=True)
class Vocabulary:
    pad_token_id: int = PAD_TOKEN_ID
    bos_token_id: int = BOS_TOKEN_ID
    eos_token_id: int = EOS_TOKEN_ID
    stoi: dict[str, int] = field(default_factory=lambda: {"A": 3, "C": 4, "G": 5, "T": 6})

    @property
    def itos(self) -> dict[int, str]:
        mapping = {value: key for key, value in self.stoi.items()}
        mapping[self.pad_token_id] = "[PAD]"
        mapping[self.bos_token_id] = "[BOS]"
        mapping[self.eos_token_id] = "[EOS]"
        return mapping

    @property
    def vocab_size(self) -> int:
        return max(self.itos) + 1


DEFAULT_VOCAB = Vocabulary()


@dataclass(frozen=True)
class DataPaths:
    rna_cleaving_sequences: Path
    all_dnazyme_sequences: Path


@dataclass(frozen=True)
class DataSplitConfig:
    val_size: float = 0.15
    test_size: float = 0.15
    random_state: int = 42
    max_len: int = DEFAULT_MAX_LEN


class TrainingStages(str, Enum):
    ALL_DNAZYMES_PRETRAIN = "stage_1_all_dnazyme_evoaug"
    RNA_CLEAVING_DNAZYMES_AUG = "stage_2_rna_evoaug"
    FINE_TUNING = "stage_3_rna_clean_ft"


@dataclass(frozen=True)
class StageConfig:
    name: TrainingStages
    learning_rate: float
    max_epochs: int
    patience: int
    use_augmentation: bool


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 64
    weight_decay: float = 0.029087538832936757
    gradient_clip_norm: float = 1.0
    sample_max_len: int = DEFAULT_MAX_LEN
    sample_temperature: float = 1.0
    sample_top_k: int | None = 10  # 10 > number of tokens, so effectively no top-k filtering
    stages: tuple[StageConfig, ...] = (
        StageConfig(
            name=TrainingStages.ALL_DNAZYMES_PRETRAIN,
            learning_rate=0.0026559281726822714,
            max_epochs=200,
            patience=25,
            use_augmentation=True,
        ),
        StageConfig(
            name=TrainingStages.RNA_CLEAVING_DNAZYMES_AUG,
            learning_rate=0.0016684619386293468,
            max_epochs=150,
            patience=20,
            use_augmentation=True,
        ),
        StageConfig(
            name=TrainingStages.FINE_TUNING,
            learning_rate=0.00039246176690796805,
            max_epochs=100,
            patience=15,
            use_augmentation=False,
        ),
    )


@dataclass(frozen=True)
class OptunaConfig:
    n_trials: int = 40
    timeout_seconds: int | None = None
    warmup_steps: int = 10


DEFAULT_DATA_SPLIT_CONFIG = DataSplitConfig()
DEFAULT_TRAINING_CONFIG = TrainingConfig()
DEFAULT_OPTUNA_CONFIG = OptunaConfig()


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_training_config_from_flat_params(params: Mapping[str, Any]) -> TrainingConfig:
    return TrainingConfig(
        batch_size=int(params["batch_size"]),
        weight_decay=float(params["weight_decay"]),
        gradient_clip_norm=1.0,
        sample_max_len=DEFAULT_MAX_LEN,
        sample_temperature=1.0,
        sample_top_k=10,  # 10 > number of tokens, so effectively no top-k filtering
        stages=(
            StageConfig(
                name=TrainingStages.ALL_DNAZYMES_PRETRAIN,
                learning_rate=float(params["s1_lr"]),
                max_epochs=200,
                patience=25,
                use_augmentation=True,
            ),
            StageConfig(
                name=TrainingStages.RNA_CLEAVING_DNAZYMES_AUG,
                learning_rate=float(params["s2_lr"]),
                max_epochs=150,
                patience=20,
                use_augmentation=True,
            ),
            StageConfig(
                name=TrainingStages.FINE_TUNING,
                learning_rate=float(params["s3_lr"]),
                max_epochs=100,
                patience=15,
                use_augmentation=False,
            ),
        ),
    )


def build_augmentation_config_from_flat_params(params: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "max_augs_per_seq": int(params.get("max_augs_per_seq", 2)),
        "hard_aug": bool(params.get("hard_aug", True)),
        "rc_prob": float(params["rc_prob"]),
        "mutate_frac": float(params["mutate_frac"]),
        "use_inversion": bool(params.get("use_inversion", False)),
        "invert_min": int(params.get("invert_min", 1)),
        "invert_max": int(params.get("invert_max", 0)),
        "use_shift": bool(params.get("use_shift", False)),
        "shift_min": int(params.get("shift_min", 1)),
        "shift_max": int(params.get("shift_max", 0)),
        "use_deletion": bool(params.get("use_deletion", False)),
        "delete_min": int(params.get("delete_min", 0)),
        "delete_max": int(params.get("delete_max", 0)),
        "use_insertion": bool(params.get("use_insertion", False)),
        "insert_min": int(params.get("insert_min", 0)),
        "insert_max": int(params.get("insert_max", 0)),
    }
