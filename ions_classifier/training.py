from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

from dnazymes.common.augmentation import build_evoaug_augment_fn

from .config import IonsModelConfig, IonsTrainingConfig
from .embeddings import HyenaDNAEmbedder
from .model import MLPClassifier

try:
    import optuna
except ImportError:
    optuna = None


@dataclass(frozen=True)
class IonsClassifierResult:
    stage_results: list[dict[str, Any]]
    best_epoch: int
    best_val_loss: float
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    train_metrics: dict[str, float]
    empty_test_metrics: dict[str, float]
    thresholds: list[float]
    thresholds_table: pd.DataFrame
    per_class_test_table: pd.DataFrame
    summary_table: pd.DataFrame


def evaluate_with_thresholds(y_true: np.ndarray, probabilities: np.ndarray, thresholds: np.ndarray) -> dict[str, float]:
    y_pred = (probabilities >= thresholds[None, :]).astype(np.int32)
    return {
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }


@torch.no_grad()
def predict_proba(model: nn.Module, x: torch.Tensor, *, device: str, batch_size: int = 256) -> np.ndarray:
    model.eval()
    probabilities: list[np.ndarray] = []
    for start in range(0, x.shape[0], batch_size):
        batch_x = x[start : start + batch_size].to(device)
        logits = model(batch_x)
        probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.vstack(probabilities) if probabilities else np.zeros((0, 0), dtype=np.float32)


@torch.no_grad()
def compute_logits_loss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    criterion: nn.Module,
    device: str,
    batch_size: int = 256,
) -> float:
    model.eval()
    losses: list[float] = []
    for start in range(0, x.shape[0], batch_size):
        batch_x = x[start : start + batch_size].to(device)
        batch_y = y[start : start + batch_size].to(device)
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else math.inf


def _best_interval_midpoint_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float, float, float]:
    unique_scores = np.unique(probabilities.astype(np.float64))
    if unique_scores.size == 0:
        return 0.5, 0.0, 1.0, 0.0

    boundaries = np.concatenate(([0.0], unique_scores, [1.0]))
    lower_bounds = boundaries[:-1]
    upper_bounds = boundaries[1:]
    candidate_thresholds = (lower_bounds + upper_bounds) / 2.0

    best_f1 = -1.0
    candidate_f1s = np.zeros_like(candidate_thresholds, dtype=np.float64)
    for index, threshold in enumerate(candidate_thresholds):
        predicted = (probabilities >= threshold).astype(np.int32)
        candidate_f1s[index] = f1_score(labels, predicted, zero_division=0)
        if candidate_f1s[index] > best_f1:
            best_f1 = float(candidate_f1s[index])

    best_indices = np.flatnonzero(np.isclose(candidate_f1s, best_f1, rtol=1e-12, atol=1e-12))
    if best_indices.size == 0:
        return 0.5, 0.0, 1.0, 0.0

    runs: list[tuple[int, int]] = []
    run_start = int(best_indices[0])
    run_end = run_start
    for index in best_indices[1:]:
        index = int(index)
        if index == run_end + 1:
            run_end = index
        else:
            runs.append((run_start, run_end))
            run_start = index
            run_end = index
    runs.append((run_start, run_end))

    best_run = max(runs, key=lambda pair: upper_bounds[pair[1]] - lower_bounds[pair[0]])
    best_lower = float(lower_bounds[best_run[0]])
    best_upper = float(upper_bounds[best_run[1]])
    best_threshold = float((best_lower + best_upper) / 2.0)
    return best_threshold, best_lower, best_upper, float(best_f1)


def tune_thresholds(
    class_names: list[str],
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame, dict[str, float]]:
    if probabilities.size == 0:
        thresholds = np.zeros((len(class_names),), dtype=np.float32)
        return thresholds, pd.DataFrame(columns=["ion", "thr_low", "thr", "thr_high", "val_f1", "support"]), {}

    thresholds = np.full(len(class_names), 0.5, dtype=np.float32)
    rows: list[dict[str, Any]] = []

    for class_index in range(len(class_names)):
        labels = y_true[:, class_index]
        if labels.sum() == 0:
            rows.append(
                {
                    "ion": class_names[class_index],
                    "thr_low": 0.0,
                    "thr": 0.5,
                    "thr_high": 1.0,
                    "val_f1": 0.0,
                    "support": 0,
                }
            )
            continue
        class_probabilities = probabilities[:, class_index]
        best_threshold, best_lower, best_upper, best_f1 = _best_interval_midpoint_threshold(labels, class_probabilities)
        thresholds[class_index] = best_threshold
        rows.append(
            {
                "ion": class_names[class_index],
                "thr_low": best_lower,
                "thr": best_threshold,
                "thr_high": best_upper,
                "val_f1": best_f1,
                "support": int(labels.sum()),
            }
        )

    threshold_table = pd.DataFrame(rows).sort_values(["val_f1", "support", "ion"], ascending=[False, False, True]).reset_index(drop=True)
    tuned_metrics = evaluate_with_thresholds(y_true, probabilities, thresholds)
    return thresholds, threshold_table, tuned_metrics


def _per_class_metrics_table(class_names: list[str], y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    rows = []
    for class_index, class_name in enumerate(class_names):
        labels = y_true[:, class_index]
        predictions = y_pred[:, class_index]
        rows.append(
            {
                "ion": class_name,
                "support": int(labels.sum()),
                "precision": float(precision_score(labels, predictions, zero_division=0)),
                "recall": float(recall_score(labels, predictions, zero_division=0)),
                "f1": float(f1_score(labels, predictions, zero_division=0)),
            }
        )
    return pd.DataFrame(rows).sort_values(["f1", "support", "ion"], ascending=[False, False, True]).reset_index(drop=True)


def _empty_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    empty_true = (y_true.sum(axis=1) == 0).astype(np.int32)
    empty_pred = (y_pred.sum(axis=1) == 0).astype(np.int32)
    return {
        "n_test": int(len(empty_true)),
        "n_true_empty": int(empty_true.sum()),
        "n_pred_empty": int(empty_pred.sum()),
        "precision_empty": float(precision_score(empty_true, empty_pred, zero_division=0)),
        "recall_empty": float(recall_score(empty_true, empty_pred, zero_division=0)),
        "f1_empty": float(f1_score(empty_true, empty_pred, zero_division=0)),
    }


def _summary_table(train_metrics: dict[str, float], val_metrics: dict[str, float], test_metrics: dict[str, float]) -> pd.DataFrame:
    rows = []
    for split_name, metrics in (("train", train_metrics), ("val", val_metrics), ("test", test_metrics)):
        rows.append(
            {
                "split": split_name,
                "micro_precision": metrics.get("micro_precision", 0.0),
                "micro_recall": metrics.get("micro_recall", 0.0),
                "micro_f1": metrics.get("micro_f1", 0.0),
                "macro_precision": metrics.get("macro_precision", 0.0),
                "macro_recall": metrics.get("macro_recall", 0.0),
                "macro_f1": metrics.get("macro_f1", 0.0),
            }
        )
    return pd.DataFrame(rows)


def _augment_training_sequences(
    sequences: list[str],
    labels: np.ndarray,
    *,
    augmentation_config: dict[str, Any],
    train_aug_copies: int,
) -> tuple[list[str], np.ndarray]:
    if train_aug_copies <= 0:
        return [], np.zeros((0, labels.shape[1]), dtype=labels.dtype)

    augment_fn = build_evoaug_augment_fn(**augmentation_config)
    augmented_sequences: list[str] = []
    augmented_labels: list[np.ndarray] = []
    for _ in range(train_aug_copies):
        augmented_sequences.extend(augment_fn(sequence) for sequence in sequences)
        augmented_labels.append(labels)
    return augmented_sequences, np.concatenate(augmented_labels, axis=0)


def _build_pos_weight(train_y: torch.Tensor, *, use_pos_weight: bool, device: str) -> torch.Tensor | None:
    if not use_pos_weight:
        return None
    positives = train_y.sum(dim=0).clamp(min=1.0)
    negatives = float(train_y.shape[0]) - positives
    return (negatives / positives).to(torch.float32).to(device)


def train_mlp_stage(
    model: MLPClassifier,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    *,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    stage_name: str,
    criterion: nn.Module,
    device: str,
    trial: optuna.Trial | None = None, # type: ignore
    report_offset: int = 0,
    show_progress: bool = True,
) -> tuple[dict[str, torch.Tensor], int, float]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    train_dataset = TensorDataset(train_x, train_y)
    train_loader = DataLoader(
        train_dataset,
        batch_size=max(1, min(int(batch_size), train_x.shape[0])) if train_x.shape[0] > 0 else 1,
        shuffle=True,
        drop_last=False,
    )

    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    best_val_loss = math.inf
    bad_epochs = 0

    epoch_iterator = range(1, max_epochs + 1)
    progress_bar = tqdm(epoch_iterator, desc=stage_name, leave=False) if show_progress else None
    iterator = progress_bar if progress_bar is not None else epoch_iterator

    try:
        for epoch in iterator:
            model.train()
            train_losses: list[float] = []
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))

            val_loss = compute_logits_loss(model, val_x, val_y, criterion=criterion, device=device)
            if progress_bar is not None:
                progress_bar.set_postfix(
                    train_loss=f"{float(np.mean(train_losses)):.4f}" if train_losses else "nan",
                    val_loss=f"{val_loss:.4f}",
                    best_val=f"{min(best_val_loss, val_loss):.4f}",
                )

            if trial is not None:
                trial.report(-val_loss, report_offset + epoch)
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break
    finally:
        if progress_bar is not None:
            progress_bar.close()

    if best_state is None:
        raise RuntimeError(f"Stage '{stage_name}' finished without a valid checkpoint state.")

    return best_state, best_epoch, best_val_loss


def save_ions_classifier_checkpoint(
    checkpoint_path: Path,
    *,
    model: nn.Module,
    class_names: list[str],
    thresholds: list[float],
    model_config: IonsModelConfig,
    training_config: IonsTrainingConfig,
    metrics: IonsClassifierResult,
    extra_payload: dict[str, Any] | None = None,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "class_names": class_names,
        "thresholds": thresholds,
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "metrics": {
            "stage_results": metrics.stage_results,
            "best_epoch": metrics.best_epoch,
            "best_val_loss": metrics.best_val_loss,
            "val_metrics": metrics.val_metrics,
            "test_metrics": metrics.test_metrics,
            "train_metrics": metrics.train_metrics,
            "empty_test_metrics": metrics.empty_test_metrics,
        },
    }
    if extra_payload:
        payload.update(extra_payload)
    torch.save(payload, checkpoint_path)


def write_summary_tables(base_path: Path, result: IonsClassifierResult) -> dict[str, Path]:
    stem = base_path.with_suffix("")
    thresholds_path = stem.with_name(stem.name + "_thresholds.csv")
    per_class_path = stem.with_name(stem.name + "_per_class_test.csv")
    summary_path = stem.with_name(stem.name + "_summary.csv")
    result.thresholds_table.to_csv(thresholds_path, index=False)
    result.per_class_test_table.to_csv(per_class_path, index=False)
    result.summary_table.to_csv(summary_path, index=False)
    return {
        "thresholds": thresholds_path,
        "per_class_test": per_class_path,
        "summary": summary_path,
    }


def run_ions_classifier_pipeline(
    *,
    train_sequences: list[str],
    val_sequences: list[str],
    test_sequences: list[str],
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    embedder: HyenaDNAEmbedder,
    model_config: IonsModelConfig,
    training_config: IonsTrainingConfig,
    augmentation_config: dict[str, Any],
    device: str,
    checkpoint_path: Path | None = None,
    extra_payload: dict[str, Any] | None = None,
    trial: optuna.Trial | None = None, # type: ignore
    show_progress: bool = True,
) -> IonsClassifierResult:
    augmented_only_sequences, augmented_only_y = _augment_training_sequences(
        train_sequences,
        y_train,
        augmentation_config=augmentation_config,
        train_aug_copies=training_config.train_aug_copies,
    )

    clean_train_x = embedder.embed_sequences(
        train_sequences,
        batch_size=embedder.config.batch_size,
        show_progress=show_progress,
        desc="Embedding clean train",
    )
    stage1_train_x = clean_train_x
    stage1_train_y = y_train
    if augmented_only_sequences:
        augmented_only_x = embedder.embed_sequences(
            augmented_only_sequences,
            batch_size=embedder.config.batch_size,
            show_progress=show_progress,
            desc="Embedding aug train",
        )
        stage1_train_x = torch.cat([clean_train_x, augmented_only_x], dim=0)
        stage1_train_y = np.concatenate([y_train, augmented_only_y], axis=0)

    val_x = embedder.embed_sequences(
        val_sequences,
        batch_size=embedder.config.batch_size,
        show_progress=False,
        desc="Embedding val",
    )
    test_x = embedder.embed_sequences(
        test_sequences,
        batch_size=embedder.config.batch_size,
        show_progress=False,
        desc="Embedding test",
    )

    stage1_train_y_tensor = torch.from_numpy(stage1_train_y).to(torch.float32)
    clean_train_y_tensor = torch.from_numpy(y_train).to(torch.float32)
    val_y_tensor = torch.from_numpy(y_val).to(torch.float32)
    model = MLPClassifier(int(clean_train_x.shape[1]), int(clean_train_y_tensor.shape[1]), model_config).to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=_build_pos_weight(stage1_train_y_tensor, use_pos_weight=training_config.use_pos_weight, device=device)
    )

    stage_results: list[dict[str, Any]] = []
    stage1_state, stage1_best_epoch, stage1_best_val_loss = train_mlp_stage(
        model,
        stage1_train_x,
        stage1_train_y_tensor,
        val_x,
        val_y_tensor,
        batch_size=training_config.batch_size,
        learning_rate=training_config.stage1_learning_rate,
        weight_decay=training_config.weight_decay,
        max_epochs=training_config.stage1_max_epochs,
        patience=training_config.stage1_patience,
        stage_name="Ions MLP | augmented",
        criterion=criterion,
        device=device,
        trial=trial,
        report_offset=0,
        show_progress=show_progress,
    )
    model.load_state_dict(stage1_state)
    model.to(device)
    stage_results.append(
        {
            "stage_name": "augmented",
            "best_epoch": int(stage1_best_epoch),
            "best_val_loss": float(stage1_best_val_loss),
            "learning_rate": float(training_config.stage1_learning_rate),
            "used_augmentation": True,
        }
    )

    criterion_finetune = nn.BCEWithLogitsLoss(
        pos_weight=_build_pos_weight(clean_train_y_tensor, use_pos_weight=training_config.use_pos_weight, device=device)
    )
    stage2_state, stage2_best_epoch, stage2_best_val_loss = train_mlp_stage(
        model,
        clean_train_x,
        clean_train_y_tensor,
        val_x,
        val_y_tensor,
        batch_size=training_config.batch_size,
        learning_rate=training_config.stage2_learning_rate,
        weight_decay=training_config.weight_decay,
        max_epochs=training_config.stage2_max_epochs,
        patience=training_config.stage2_patience,
        stage_name="Ions MLP | fine-tune",
        criterion=criterion_finetune,
        device=device,
        trial=trial,
        report_offset=training_config.stage1_max_epochs,
        show_progress=show_progress,
    )
    model.load_state_dict(stage2_state)
    model.to(device)
    model.eval()
    stage_results.append(
        {
            "stage_name": "fine_tune",
            "best_epoch": int(stage2_best_epoch),
            "best_val_loss": float(stage2_best_val_loss),
            "learning_rate": float(training_config.stage2_learning_rate),
            "used_augmentation": False,
        }
    )

    train_probabilities = predict_proba(model, clean_train_x, device=device)
    val_probabilities = predict_proba(model, val_x, device=device)
    test_probabilities = predict_proba(model, test_x, device=device)

    thresholds, thresholds_table, val_metrics = tune_thresholds(
        class_names,
        y_val.astype(np.int32),
        val_probabilities,
    )
    train_metrics = evaluate_with_thresholds(y_train.astype(np.int32), train_probabilities, thresholds)
    test_metrics = evaluate_with_thresholds(y_test.astype(np.int32), test_probabilities, thresholds)

    y_test_pred = (test_probabilities >= thresholds[None, :]).astype(np.int32)
    per_class_test_table = _per_class_metrics_table(class_names, y_test.astype(np.int32), y_test_pred)
    summary_table = _summary_table(train_metrics, val_metrics, test_metrics)
    empty_test_metrics = _empty_metrics(y_test.astype(np.int32), y_test_pred)

    result = IonsClassifierResult(
        stage_results=stage_results,
        best_epoch=stage2_best_epoch,
        best_val_loss=float(stage2_best_val_loss),
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        train_metrics=train_metrics,
        empty_test_metrics=empty_test_metrics,
        thresholds=[float(value) for value in thresholds.tolist()],
        thresholds_table=thresholds_table,
        per_class_test_table=per_class_test_table,
        summary_table=summary_table,
    )

    if checkpoint_path is not None:
        save_ions_classifier_checkpoint(
            checkpoint_path,
            model=model,
            class_names=class_names,
            thresholds=result.thresholds,
            model_config=model_config,
            training_config=training_config,
            metrics=result,
            extra_payload=extra_payload,
        )
        write_summary_tables(checkpoint_path, result)

    return result
