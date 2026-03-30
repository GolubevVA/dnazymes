from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from dnazymes.common.config import DEFAULT_MAX_LEN, TrainingConfig, build_augmentation_config_from_flat_params, build_training_config_from_flat_params
from dnazymes.common.experiment import project_root


@dataclass(frozen=True)
class DDSMModelConfig:
	channels: tuple[int, ...] = (64, 128, 256, 512)
	embed_dim: int = 256
	dropout: float = 0.1
	max_time: float = 4.0


@dataclass(frozen=True)
class DDSMNoiseConfig:
	path: Path
	num_samples: int = 6000
	num_time_steps: int = 200
	max_time: float = 4.0
	order: int = 100
	steps_per_tick: int = 100
	mode: str = "path"
	logspace: bool = False
	speed_balanced: bool = False
	weight_estimation_num_batches: int = 32
	elbo_eval_num_batches: int = 0  # defaults to 0 <=> no ELBO evaluations during training
	elbo_order: int = 200


@dataclass(frozen=True)
class DDSMTrainingConfig:
	batch_size: int = 32
	weight_decay: float = 1e-5
	dna_token_loss_weight: float = 1.0
	eos_token_loss_weight: float = 8.0
	pad_token_loss_weight: float = 0.1
	stage1_learning_rate: float = 5e-4
	stage2_learning_rate: float = 2e-4
	stage3_learning_rate: float = 1e-4
	stage1_max_epochs: int = 80
	stage2_max_epochs: int = 60
	stage3_max_epochs: int = 40
	stage1_patience: int = 12
	stage2_patience: int = 10
	stage3_patience: int = 8

	def as_common_training_config(self) -> TrainingConfig:
		params = {
			"batch_size": self.batch_size,
			"weight_decay": self.weight_decay,
			"dna_token_loss_weight": self.dna_token_loss_weight,
			"eos_token_loss_weight": self.eos_token_loss_weight,
			"pad_token_loss_weight": self.pad_token_loss_weight,
			"s1_lr": self.stage1_learning_rate,
			"s2_lr": self.stage2_learning_rate,
			"s3_lr": self.stage3_learning_rate,
		}
		return build_training_config_from_flat_params(params | {"rc_prob": 0.0, "mutate_frac": 0.0})


DEFAULT_DDSM_MODEL_CONFIG = DDSMModelConfig()
DEFAULT_DDSM_NOISE_CONFIG = DDSMNoiseConfig(path=project_root() / "artifacts" / "ddsm" / "ddsm_factory.pth")
DEFAULT_DDSM_TRAINING_CONFIG = DDSMTrainingConfig()

DEFAULT_DDSM_PARAMS: dict[str, Any] = {
	"channels": [64, 128, 256, 512],
	"embed_dim": 256,
	"dropout": 0.1,
	"batch_size": 32,
	"weight_decay": 1e-5,
	"dna_token_loss_weight": 1.0,
	"eos_token_loss_weight": 8.0,
	"pad_token_loss_weight": 0.1,
	"stage1_learning_rate": 5e-4,
	"stage2_learning_rate": 2e-4,
	"stage3_learning_rate": 1e-4,
	"stage1_max_epochs": 80,
	"stage2_max_epochs": 60,
	"stage3_max_epochs": 40,
	"stage1_patience": 12,
	"stage2_patience": 10,
	"stage3_patience": 8,
	"noise_num_samples": 6000,
	"noise_num_time_steps": 200,
	"noise_max_time": 4.0,
	"noise_order": 100,
	"noise_steps_per_tick": 100,
	"noise_mode": "path",
	"noise_logspace": False,
	"noise_speed_balanced": False,
	"weight_estimation_num_batches": 32,
	"elbo_eval_num_batches": 0,
	"elbo_order": 200,
	"max_augs_per_seq": 2,
	"hard_aug": True,
	"rc_prob": 0.2,
	"mutate_frac": 0.04,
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


def _coerce_channels(params: Mapping[str, Any]) -> tuple[int, ...]:
	if "channels" in params:
		channels = tuple(int(value) for value in params["channels"])
		if len(channels) < 2:
			raise ValueError("channels must contain at least two levels.")
		return channels
	base_channels = int(params.get("base_channels", 64))
	num_levels = int(params.get("num_levels", 4))
	return tuple(base_channels * (2 ** level) for level in range(num_levels))


def build_ddsm_configs_from_flat_params(
	params: Mapping[str, Any],
) -> tuple[DDSMModelConfig, DDSMTrainingConfig, DDSMNoiseConfig, dict[str, Any]]:
	model_config = DDSMModelConfig(
		channels=_coerce_channels(params),
		embed_dim=int(params.get("embed_dim", DEFAULT_DDSM_MODEL_CONFIG.embed_dim)),
		dropout=float(params.get("dropout", DEFAULT_DDSM_MODEL_CONFIG.dropout)),
		max_time=float(params.get("noise_max_time", DEFAULT_DDSM_MODEL_CONFIG.max_time)),
	)
	training_config = DDSMTrainingConfig(
		batch_size=int(params.get("batch_size", DEFAULT_DDSM_TRAINING_CONFIG.batch_size)),
		weight_decay=float(params.get("weight_decay", DEFAULT_DDSM_TRAINING_CONFIG.weight_decay)),
		dna_token_loss_weight=float(params.get("dna_token_loss_weight", DEFAULT_DDSM_TRAINING_CONFIG.dna_token_loss_weight)),
		eos_token_loss_weight=float(params.get("eos_token_loss_weight", DEFAULT_DDSM_TRAINING_CONFIG.eos_token_loss_weight)),
		pad_token_loss_weight=float(params.get("pad_token_loss_weight", DEFAULT_DDSM_TRAINING_CONFIG.pad_token_loss_weight)),
		stage1_learning_rate=float(params.get("stage1_learning_rate", DEFAULT_DDSM_TRAINING_CONFIG.stage1_learning_rate)),
		stage2_learning_rate=float(params.get("stage2_learning_rate", DEFAULT_DDSM_TRAINING_CONFIG.stage2_learning_rate)),
		stage3_learning_rate=float(params.get("stage3_learning_rate", DEFAULT_DDSM_TRAINING_CONFIG.stage3_learning_rate)),
		stage1_max_epochs=int(params.get("stage1_max_epochs", DEFAULT_DDSM_TRAINING_CONFIG.stage1_max_epochs)),
		stage2_max_epochs=int(params.get("stage2_max_epochs", DEFAULT_DDSM_TRAINING_CONFIG.stage2_max_epochs)),
		stage3_max_epochs=int(params.get("stage3_max_epochs", DEFAULT_DDSM_TRAINING_CONFIG.stage3_max_epochs)),
		stage1_patience=int(params.get("stage1_patience", DEFAULT_DDSM_TRAINING_CONFIG.stage1_patience)),
		stage2_patience=int(params.get("stage2_patience", DEFAULT_DDSM_TRAINING_CONFIG.stage2_patience)),
		stage3_patience=int(params.get("stage3_patience", DEFAULT_DDSM_TRAINING_CONFIG.stage3_patience)),
	)
	noise_path = params.get("noise_path")
	noise_config = DDSMNoiseConfig(
		path=Path(noise_path) if noise_path is not None else DEFAULT_DDSM_NOISE_CONFIG.path,
		num_samples=int(params.get("noise_num_samples", DEFAULT_DDSM_NOISE_CONFIG.num_samples)),
		num_time_steps=int(params.get("noise_num_time_steps", DEFAULT_DDSM_NOISE_CONFIG.num_time_steps)),
		max_time=float(params.get("noise_max_time", DEFAULT_DDSM_NOISE_CONFIG.max_time)),
		order=int(params.get("noise_order", DEFAULT_DDSM_NOISE_CONFIG.order)),
		steps_per_tick=int(params.get("noise_steps_per_tick", DEFAULT_DDSM_NOISE_CONFIG.steps_per_tick)),
		mode=str(params.get("noise_mode", DEFAULT_DDSM_NOISE_CONFIG.mode)),
		logspace=bool(params.get("noise_logspace", DEFAULT_DDSM_NOISE_CONFIG.logspace)),
		speed_balanced=bool(params.get("noise_speed_balanced", DEFAULT_DDSM_NOISE_CONFIG.speed_balanced)),
		weight_estimation_num_batches=int(params.get("weight_estimation_num_batches", DEFAULT_DDSM_NOISE_CONFIG.weight_estimation_num_batches)),
		elbo_eval_num_batches=int(params.get("elbo_eval_num_batches", DEFAULT_DDSM_NOISE_CONFIG.elbo_eval_num_batches)),
		elbo_order=int(params.get("elbo_order", DEFAULT_DDSM_NOISE_CONFIG.elbo_order)),
	)
	augmentation_config = build_augmentation_config_from_flat_params(params)
	return model_config, training_config, noise_config, augmentation_config
