from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import optuna

from ..common.augmentation import build_evoaug_augment_fn, set_seed
from ..common.config import DataPaths, DataSplitConfig, OptunaConfig
from ..common.data.datasets import SequenceTokenizer, build_default_experiment_loaders, load_experiment_sequences
from ..common.optuna import OptunaSearchResult
from ..common.training import run_training_pipeline
from .config import build_transformer_configs_from_flat_params
from .model import TransformerLanguageModel


def suggest_transformer_hyperparameters(trial: optuna.Trial) -> dict[str, Any]:
    params = {
        "max_augs_per_seq": trial.suggest_int("max_augs_per_seq", 1, 3),
        "hard_aug": trial.suggest_categorical("hard_aug", [True, False]),
        "rc_prob": trial.suggest_float("rc_prob", 0.0, 0.5),
        "mutate_frac": trial.suggest_float("mutate_frac", 0.0, 0.15),
        "use_inversion": trial.suggest_categorical("use_inversion", [True, False]),
        "invert_min": 1,
        "invert_max": trial.suggest_int("invert_max", 5, 30),
        "use_shift": trial.suggest_categorical("use_shift", [True, False]),
        "shift_min": 1,
        "shift_max": trial.suggest_int("shift_max", 3, 20),
        "use_deletion": trial.suggest_categorical("use_deletion", [True, False]),
        "delete_min": 0,
        "delete_max": trial.suggest_int("delete_max", 1, 15),
        "use_insertion": trial.suggest_categorical("use_insertion", [True, False]),
        "insert_min": 0,
        "insert_max": trial.suggest_int("insert_max", 1, 8),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.05),
        "s1_lr": trial.suggest_float("s1_lr", 2e-4, 3e-3, log=True),
        "s2_lr": trial.suggest_float("s2_lr", 1e-4, 1.5e-3, log=True),
        "s3_lr": trial.suggest_float("s3_lr", 5e-5, 5e-4, log=True),
        "emb_dim": trial.suggest_categorical("emb_dim", [64, 128, 256]),
        "num_heads": trial.suggest_categorical("num_heads", [2, 4, 8]),
        "ff_dim": trial.suggest_categorical("ff_dim", [128, 256, 512, 1024]),
        "num_layers": trial.suggest_int("num_layers", 2, 6),
        "dropout": trial.suggest_float("dropout", 0.0, 0.35),
        "max_len": 125,
    }
    if params["emb_dim"] % params["num_heads"] != 0:
        raise optuna.exceptions.TrialPruned()
    if not (params["s1_lr"] >= params["s2_lr"] >= params["s3_lr"]):
        raise optuna.exceptions.TrialPruned()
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
    tokenizer = SequenceTokenizer()

    def objective(trial: optuna.Trial) -> float:
        set_seed(seed)
        params = suggest_transformer_hyperparameters(trial)
        model_config, training_config, augmentation_config = build_transformer_configs_from_flat_params(params)
        augment_fn = build_evoaug_augment_fn(**augmentation_config)
        loaders = build_default_experiment_loaders(
            sequences,
            tokenizer,
            max_len=split_config.max_len,
            batch_size=training_config.batch_size,
            augment_fn=augment_fn,
        )
        model = TransformerLanguageModel(
            tokenizer.vocab_size,
            model_config,
            pad_token_id=tokenizer.pad_token_id,
        ).to(device)
        result = run_training_pipeline(
            model=model,
            training_config=training_config,
            train_loaders=loaders.train_loaders,
            val_loader=loaders.val_loader,
            test_loader=None,
            device=device,
            vocab_size=tokenizer.vocab_size,
            pad_token_id=tokenizer.pad_token_id,
            trial=trial,
            show_progress=True,
            leave_progress=False,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return result.final_val_nll

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=optuna_config.warmup_steps)
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=optuna_config.n_trials, timeout=optuna_config.timeout_seconds)

    print(f"Best val NLL/token: {study.best_value:.6f} | Best val PPL: {math.exp(study.best_value):.6f}")

    if best_params_output is not None:
        best_params_output.parent.mkdir(parents=True, exist_ok=True)
        best_params_output.write_text(
            json.dumps(
                {
                    "best_value": study.best_value,
                    "best_params": study.best_params,
                },
                ensure_ascii=False,
                indent=2,
            )
        )

    return OptunaSearchResult(best_params=dict(study.best_params), best_value=float(study.best_value))
