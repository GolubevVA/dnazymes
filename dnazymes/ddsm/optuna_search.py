from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import optuna
import torch

from dnazymes.common.augmentation import build_evoaug_augment_fn, set_seed
from dnazymes.common.config import DataPaths, DataSplitConfig, OptunaConfig
from dnazymes.common.data.datasets import load_experiment_sequences
from dnazymes.common.optuna import OptunaSearchResult

from .config import build_ddsm_configs_from_flat_params
from .data import DDSM_VOCAB, build_ddsm_experiment_loaders
from .model import DDSMScoreNet
from .training import run_ddsm_training_pipeline


def suggest_ddsm_hyperparameters(trial: optuna.Trial) -> dict[str, Any]:
	base_channels = trial.suggest_categorical("base_channels", [16, 32, 48, 64])
	num_levels = trial.suggest_categorical("num_levels", [3, 4])
	stage1_lr = trial.suggest_float("stage1_learning_rate", 1e-4, 2e-3, log=True)
	stage2_ratio = trial.suggest_float("stage2_lr_ratio", 0.3, 1.0)
	stage3_ratio = trial.suggest_float("stage3_lr_ratio", 0.2, 1.0)
	params: dict[str, Any] = {
		"base_channels": base_channels,
		"num_levels": num_levels,
		"embed_dim": trial.suggest_categorical("embed_dim", [32, 64, 128]),
		"dropout": trial.suggest_float("dropout", 0.0, 0.25),
		"batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
		"weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-4, log=True),
		"dna_token_loss_weight": 1.0,
		"eos_token_loss_weight": trial.suggest_float("eos_token_loss_weight", 2.0, 24.0, log=True),
		"pad_token_loss_weight": trial.suggest_float("pad_token_loss_weight", 0.01, 0.5, log=True),
		"stage1_learning_rate": stage1_lr,
		"stage2_learning_rate": stage1_lr * stage2_ratio,
		"stage3_learning_rate": stage1_lr * stage2_ratio * stage3_ratio,
		"stage1_max_epochs": 50,
		"stage2_max_epochs": 35,
		"stage3_max_epochs": 25,
		"stage1_patience": trial.suggest_int("stage1_patience", 8, 15),
		"stage2_patience": trial.suggest_int("stage2_patience", 6, 12),
		"stage3_patience": trial.suggest_int("stage3_patience", 5, 10),
		"noise_num_samples": trial.suggest_categorical("noise_num_samples", [4000, 6000]),
		"noise_num_time_steps": trial.suggest_categorical("noise_num_time_steps", [50, 100, 150, 200]),
		"noise_max_time": 4.0,
		"noise_order": 80,
		"noise_steps_per_tick": trial.suggest_categorical("noise_steps_per_tick", [60, 100]),
		"noise_mode": "path",
		"noise_logspace": False,
		"noise_speed_balanced": False,
		"weight_estimation_num_batches": 16,
		"elbo_eval_num_batches": 0,
		"elbo_order": 100,
		"max_augs_per_seq": trial.suggest_int("max_augs_per_seq", 1, 3),
		"hard_aug": trial.suggest_categorical("hard_aug", [True, False]),
		"rc_prob": trial.suggest_float("rc_prob", 0.0, 0.5),
		"mutate_frac": trial.suggest_float("mutate_frac", 0.0, 0.15),
		"use_inversion": trial.suggest_categorical("use_inversion", [True, False]),
		"invert_min": 1,
		"invert_max": trial.suggest_int("invert_max", 5, 25),
		"use_shift": trial.suggest_categorical("use_shift", [True, False]),
		"shift_min": 1,
		"shift_max": trial.suggest_int("shift_max", 3, 20),
		"use_deletion": trial.suggest_categorical("use_deletion", [True, False]),
		"delete_min": 0,
		"delete_max": trial.suggest_int("delete_max", 1, 15),
		"use_insertion": trial.suggest_categorical("use_insertion", [True, False]),
		"insert_min": 0,
		"insert_max": trial.suggest_int("insert_max", 1, 8),
	}
	return params


def run_optuna_search(
	*,
	data_paths: DataPaths,
	split_config: DataSplitConfig,
	device: str,
	optuna_config: OptunaConfig,
	seed: int = 42,
	best_params_output: Path | None = None,
) -> OptunaSearchResult:
	sequences = load_experiment_sequences(data_paths, split_config)

	def objective(trial: optuna.Trial) -> float:
		set_seed(seed)
		params = suggest_ddsm_hyperparameters(trial)
		model_config, training_config, noise_config, augmentation_config = build_ddsm_configs_from_flat_params(params)
		augment_fn = build_evoaug_augment_fn(**augmentation_config)
		loaders = build_ddsm_experiment_loaders(
			sequences,
			max_len=split_config.max_len,
			batch_size=training_config.batch_size,
			augment_fn=augment_fn,
		)
		trial_noise_path = noise_config.path.with_name(f"{noise_config.path.stem}.trial{trial.number}{noise_config.path.suffix or '.pth'}")
		noise_config = type(noise_config)(**{**noise_config.__dict__, "path": trial_noise_path})
		model = DDSMScoreNet(len(DDSM_VOCAB), model_config).to(device)
		result = run_ddsm_training_pipeline(
			model=model,
			training_config=training_config,
			noise_config=noise_config,
			train_loaders=loaders.train_loaders,
			val_loader=loaders.val_loader,
			test_loader=None,
			device=device,
			checkpoint_path=None,
			model_config=model_config,
			extra_payload=None,
			trial=trial,
			show_progress=False,
		)
		trial.set_user_attr("final_val_elbo", result.final_val_elbo)
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		return float(result.final_val_loss)

	sampler = optuna.samplers.TPESampler(seed=seed)
	pruner = optuna.pruners.MedianPruner(n_warmup_steps=optuna_config.warmup_steps)
	study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
	study.optimize(objective, n_trials=optuna_config.n_trials, timeout=optuna_config.timeout_seconds)

	resolved_best_params = dict(study.best_params)
	if "stage1_learning_rate" in resolved_best_params and "stage2_lr_ratio" in resolved_best_params:
		resolved_best_params["stage2_learning_rate"] = (
			float(resolved_best_params["stage1_learning_rate"]) * float(resolved_best_params["stage2_lr_ratio"])
		)
	if "stage2_learning_rate" in resolved_best_params and "stage3_lr_ratio" in resolved_best_params:
		resolved_best_params["stage3_learning_rate"] = (
			float(resolved_best_params["stage2_learning_rate"]) * float(resolved_best_params["stage3_lr_ratio"])
		)

	if best_params_output is not None:
		best_params_output.parent.mkdir(parents=True, exist_ok=True)
		best_params_output.write_text(
			json.dumps(
				{
					"best_value": study.best_value,
					"best_params": resolved_best_params,
				},
				ensure_ascii=False,
				indent=2,
			)
		)

	return OptunaSearchResult(best_params=resolved_best_params, best_value=float(study.best_value))
