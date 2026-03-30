from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import optuna
import pandas as pd

from dnazymes.common.optuna import OptunaSearchResult

from .config import (
    HyenaEmbeddingConfig,
    IonsDataPaths,
    IonsSplitConfig,
    build_ions_configs_from_flat_params,
)
from .data import load_prepared_ions_dataset, split_prepared_ions_dataset
from .embeddings import HyenaDNAEmbedder
from .training import run_ions_classifier_pipeline


def suggest_mlp_ions_hyperparameters(trial: optuna.Trial) -> dict[str, Any]:
    n_hidden_layers = trial.suggest_int("n_hidden_layers", 1, 3)
    stage1_learning_rate = trial.suggest_float("stage1_learning_rate", 1e-4, 5e-3, log=True)
    stage2_lr_ratio = trial.suggest_float("stage2_lr_ratio", 0.05, 1.0, log=True)
    params: dict[str, Any] = {
        "n_hidden_layers": n_hidden_layers,
        "use_batch_norm": trial.suggest_categorical("use_batch_norm", [True, False]),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "stage1_learning_rate": stage1_learning_rate,
        "stage2_learning_rate": stage1_learning_rate * stage2_lr_ratio,
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        "stage1_max_epochs": 300,
        "stage1_patience": trial.suggest_int("stage1_patience", 25, 100),
        "stage2_max_epochs": 200,
        "stage2_patience": trial.suggest_int("stage2_patience", 20, 80),
        "train_aug_copies": trial.suggest_int("train_aug_copies", 0, 2),
        "use_pos_weight": trial.suggest_categorical("use_pos_weight", [True, False]),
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
    }
    for layer_index in range(n_hidden_layers):
        params[f"hidden_dim_{layer_index + 1}"] = trial.suggest_categorical(f"hidden_dim_{layer_index + 1}", [64, 128, 256, 512])
        params[f"dropout_{layer_index + 1}"] = trial.suggest_float(f"dropout_{layer_index + 1}", 0.0, 0.5)
    return params


def run_optuna_search(
    *,
    data_paths: IonsDataPaths,
    split_config: IonsSplitConfig,
    embedding_config: HyenaEmbeddingConfig,
    device: str,
    optuna_config,
    seed: int,
    best_params_output: Path | None = None,
    show_progress: bool = False,
) -> tuple[OptunaSearchResult, pd.DataFrame, pd.DataFrame]:
    prepared = load_prepared_ions_dataset(data_paths, split_config)
    split = split_prepared_ions_dataset(prepared)
    embedder = HyenaDNAEmbedder(embedding_config, device=device)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_mlp_ions_hyperparameters(trial)
        model_config, training_config, augmentation_config = build_ions_configs_from_flat_params(params)
        result = run_ions_classifier_pipeline(
            train_sequences=split.train_sequences,
            val_sequences=split.val_sequences,
            test_sequences=split.test_sequences,
            y_train=split.y_train,
            y_val=split.y_val,
            y_test=split.y_test,
            class_names=prepared.classes,
            embedder=embedder,
            model_config=model_config,
            training_config=training_config,
            augmentation_config=augmentation_config,
            device=device,
            checkpoint_path=None,
            extra_payload=None,
            trial=trial,
            show_progress=show_progress,
        )
        trial.set_user_attr("stage1_best_val_loss", result.stage_results[0]["best_val_loss"])
        trial.set_user_attr("stage2_best_val_loss", result.stage_results[1]["best_val_loss"])
        trial.set_user_attr("best_val_loss", result.best_val_loss)
        trial.set_user_attr("val_macro_f1", result.val_metrics.get("macro_f1", 0.0))
        return float(result.val_metrics["micro_f1"])

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=optuna_config.n_trials, timeout=optuna_config.timeout_seconds)

    completed_trials = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not completed_trials:
        raise RuntimeError("Optuna search finished without completed trials. Try increasing n-trials or loosening the search space.")

    resolved_best_params = dict(study.best_params)
    if "stage1_learning_rate" in resolved_best_params and "stage2_lr_ratio" in resolved_best_params:
        resolved_best_params["stage2_learning_rate"] = (
            float(resolved_best_params["stage1_learning_rate"]) * float(resolved_best_params["stage2_lr_ratio"])
        )

    leaderboard = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
    leaderboard = leaderboard.sort_values(["value", "number"], ascending=[False, True]).reset_index(drop=True)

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

    return (
        OptunaSearchResult(best_params=resolved_best_params, best_value=float(study.best_value)),
        split.split_summary,
        leaderboard,
    )
