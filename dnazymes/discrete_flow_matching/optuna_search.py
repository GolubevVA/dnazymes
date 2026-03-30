from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import optuna
import torch

from dnazymes.common.augmentation import build_evoaug_augment_fn, set_seed
from dnazymes.common.config import DataPaths, DataSplitConfig, OptunaConfig
from dnazymes.common.data.datasets import SequenceTokenizer, load_experiment_sequences
from dnazymes.common.optuna import OptunaSearchResult

from .config import build_configs_from_flat_params
from .data import build_experiment_loaders
from .model import build_denoiser
from .training import run_training_pipeline


def suggest_hyperparameters(trial: optuna.Trial, *, denoiser: str, source_distribution: str) -> dict[str, Any]:
    stage1_lr = trial.suggest_float("s1_lr", 1e-4, 2e-3, log=True)
    stage2_ratio = trial.suggest_float("s2_lr_ratio", 0.3, 1.0)
    stage3_ratio = trial.suggest_float("s3_lr_ratio", 0.2, 1.0)
    params: dict[str, Any] = {
        "denoiser": denoiser,
        "source_distribution": source_distribution,
        "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
        "weight_decay": trial.suggest_float("weight_decay", 1e-7, 1e-4, log=True),
        "s1_lr": stage1_lr,
        "s2_lr": stage1_lr * stage2_ratio,
        "s3_lr": stage1_lr * stage2_ratio * stage3_ratio,
        "epsilon": trial.suggest_float("epsilon", 1e-5, 5e-3, log=True),
        "warmup_steps": trial.suggest_categorical("warmup_steps", [0, 100, 200, 500, 1000, 2000]),
        "scheduler_power": trial.suggest_categorical("scheduler_power", [1, 2, 3, 4]),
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
        "delete_max": trial.suggest_int("delete_max", 1, 12),
        "use_insertion": trial.suggest_categorical("use_insertion", [True, False]),
        "insert_min": 0,
        "insert_max": trial.suggest_int("insert_max", 1, 8),
    }
    if denoiser == "cnn":
        params.update(
            {
                "dropout": trial.suggest_float("dropout", 0.0, 0.25),
                "cnn_hidden_dim": trial.suggest_categorical("cnn_hidden_dim", [64, 96, 128, 192, 256]),
                "cnn_num_stacks": trial.suggest_categorical("cnn_num_stacks", [1, 2, 3, 4]),
                "cnn_kernel_size": trial.suggest_categorical("cnn_kernel_size", [5, 7, 9, 11]),
                "cnn_dilation_growth": trial.suggest_categorical("cnn_dilation_growth", [2, 3]),
                "cnn_max_dilation": trial.suggest_categorical("cnn_max_dilation", [8, 12, 16, 24, 32]),
                "cnn_stochastic_depth_prob": trial.suggest_float("cnn_stochastic_depth_prob", 0.0, 0.35),
                "cnn_time_embed_scale": trial.suggest_categorical("cnn_time_embed_scale", [10.0, 20.0, 30.0, 40.0, 60.0]),
            }
        )
    elif denoiser == "transformer":
        hidden_size = trial.suggest_categorical("transformer_hidden_size", [128, 256, 384])
        n_heads = trial.suggest_categorical("transformer_n_heads", [4, 8])
        if hidden_size % n_heads != 0:
            raise optuna.exceptions.TrialPruned()
        params.update(
            {
                "dropout": trial.suggest_float("dropout", 0.0, 0.25),
                "transformer_hidden_size": hidden_size,
                "transformer_cond_dim": trial.suggest_categorical("transformer_cond_dim", [128, 256, 384]),
                "transformer_n_heads": n_heads,
                "transformer_n_blocks": trial.suggest_categorical("transformer_n_blocks", [4, 6, 8]),
            }
        )
    else:
        raise ValueError(f"Unsupported denoiser: {denoiser}")
    return params


def run_optuna_search(
    *,
    data_paths: DataPaths,
    split_config: DataSplitConfig,
    device: str,
    optuna_config: OptunaConfig,
    denoiser: str,
    source_distribution: str,
    seed: int = 42,
    best_params_output: Path | None = None,
) -> OptunaSearchResult:
    sequences = load_experiment_sequences(data_paths, split_config)
    tokenizer = SequenceTokenizer()

    def objective(trial: optuna.Trial) -> float:
        set_seed(seed)
        params = suggest_hyperparameters(trial, denoiser=denoiser, source_distribution=source_distribution)
        model_config, training_config, flow_config, augmentation_config = build_configs_from_flat_params(params)
        augment_fn = build_evoaug_augment_fn(**augmentation_config)
        loaders = build_experiment_loaders(
            sequences,
            tokenizer,
            max_len=split_config.max_len,
            batch_size=training_config.batch_size,
            augment_fn=augment_fn,
        )
        bundle = build_denoiser(base_vocab_size=tokenizer.vocab_size, model_config=model_config, flow_config=flow_config)
        model = bundle.model.to(device)
        result = run_training_pipeline(
            model=model,
            training_config=training_config,
            flow_config=flow_config,
            vocabulary_size=bundle.vocabulary_size,
            mask_token_id=bundle.mask_token_id,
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
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return float(result.final_val_loss)

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=optuna_config.warmup_steps)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=optuna_config.n_trials, timeout=optuna_config.timeout_seconds)

    resolved_best_params = dict(study.best_params)
    resolved_best_params["denoiser"] = denoiser
    resolved_best_params["source_distribution"] = source_distribution
    if "s1_lr" in resolved_best_params and "s2_lr_ratio" in resolved_best_params:
        resolved_best_params["s2_lr"] = float(resolved_best_params["s1_lr"]) * float(resolved_best_params["s2_lr_ratio"])
    if "s2_lr" in resolved_best_params and "s3_lr_ratio" in resolved_best_params:
        resolved_best_params["s3_lr"] = float(resolved_best_params["s2_lr"]) * float(resolved_best_params["s3_lr_ratio"])

    if best_params_output is not None:
        best_params_output.parent.mkdir(parents=True, exist_ok=True)
        best_params_output.write_text(
            json.dumps({"best_value": study.best_value, "best_params": resolved_best_params}, ensure_ascii=False, indent=2)
        )

    return OptunaSearchResult(best_params=resolved_best_params, best_value=float(study.best_value))
