from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dnazymes.common.config import TrainingConfig, TrainingStages

from .config import DiscreteFlowMatchingFlowConfig, DiscreteFlowMatchingModelConfig

try:
    import optuna
except ImportError:
    optuna = None


@dataclass(frozen=True)
class StageResult:
    stage_name: str
    best_epoch: int
    best_val_loss: float


@dataclass(frozen=True)
class TrainingResult:
    stage_results: list[StageResult]
    best_overall_stage_name: str | None
    best_overall_epoch: int | None
    best_overall_val_loss: float | None
    train_loss: float | None
    final_val_loss: float
    test_loss: float | None


def _build_source_tokens(
    x_1: torch.Tensor,
    *,
    source_distribution: str,
    vocabulary_size: int,
    mask_token_id: int | None,
) -> torch.Tensor:
    if source_distribution == "uniform":
        return torch.randint(low=0, high=vocabulary_size, size=x_1.shape, device=x_1.device)
    if source_distribution == "mask":
        if mask_token_id is None:
            raise ValueError("mask_token_id must be provided for mask source distribution")
        return torch.full_like(x_1, fill_value=mask_token_id)
    raise ValueError(f"Unsupported source_distribution: {source_distribution}")


def _evaluate_loss(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    path: MixtureDiscreteProbPath,
    loss_fn: MixturePathGeneralizedKL,
    flow_config: DiscreteFlowMatchingFlowConfig,
    vocabulary_size: int,
    mask_token_id: int | None,
    device: str,
) -> float:
    model.eval()
    total_loss = 0.0
    total_items = 0
    with torch.no_grad():
        for x_1_cpu in dataloader:
            x_1 = x_1_cpu.to(device)
            x_0 = _build_source_tokens(
                x_1,
                source_distribution=flow_config.source_distribution,
                vocabulary_size=vocabulary_size,
                mask_token_id=mask_token_id,
            )
            t = torch.rand(x_1.shape[0], device=device) * (1 - flow_config.epsilon)
            path_sample = path.sample(t=t, x_0=x_0, x_1=x_1)
            logits = model(path_sample.x_t, path_sample.t)
            loss = loss_fn(logits=logits, x_1=x_1, x_t=path_sample.x_t, t=path_sample.t)
            total_loss += float(loss.item()) * x_1.shape[0]
            total_items += x_1.shape[0]
    model.train()
    return total_loss / max(1, total_items)


def train_stage(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    training_config: TrainingConfig,
    flow_config: DiscreteFlowMatchingFlowConfig,
    vocabulary_size: int,
    mask_token_id: int | None,
    learning_rate: float,
    max_epochs: int,
    patience: int,
    stage_name: str,
    device: str,
    optimizer_step_offset: int = 0,
    trial: optuna.Trial | None = None,  # type: ignore
    report_offset: int = 0,
    show_progress: bool = True,
) -> tuple[dict[str, torch.Tensor], int, float, int]:
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=training_config.weight_decay)
    scheduler = PolynomialConvexScheduler(n=flow_config.scheduler_power)
    path = MixtureDiscreteProbPath(scheduler=scheduler)
    loss_fn = MixturePathGeneralizedKL(path=path)

    best_state: dict[str, torch.Tensor] | None = None
    best_val_loss = math.inf
    best_epoch = 0
    bad_epochs = 0
    step_count = optimizer_step_offset

    epoch_iterator = range(1, max_epochs + 1)
    progress_bar = tqdm(epoch_iterator, desc=stage_name, leave=False) if show_progress else None
    iterator = progress_bar if progress_bar is not None else epoch_iterator

    try:
        for epoch in iterator:
            model.train()
            train_loss_sum = 0.0
            total_items = 0
            for x_1_cpu in train_loader:
                step_count += 1
                x_1 = x_1_cpu.to(device)
                x_0 = _build_source_tokens(
                    x_1,
                    source_distribution=flow_config.source_distribution,
                    vocabulary_size=vocabulary_size,
                    mask_token_id=mask_token_id,
                )
                t = torch.rand(x_1.shape[0], device=device) * (1 - flow_config.epsilon)
                path_sample = path.sample(t=t, x_0=x_0, x_1=x_1)
                logits = model(path_sample.x_t, path_sample.t)
                loss = loss_fn(logits=logits, x_1=x_1, x_t=path_sample.x_t, t=path_sample.t)

                if flow_config.warmup_steps > 0:
                    warmup_scale = min(step_count / flow_config.warmup_steps, 1.0)
                    for group in optimizer.param_groups:
                        group["lr"] = learning_rate * warmup_scale

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if training_config.gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.gradient_clip_norm)
                optimizer.step()

                train_loss_sum += float(loss.item()) * x_1.shape[0]
                total_items += x_1.shape[0]

            train_loss = train_loss_sum / max(1, total_items)
            val_loss = _evaluate_loss(
                model,
                val_loader,
                path=path,
                loss_fn=loss_fn,
                flow_config=flow_config,
                vocabulary_size=vocabulary_size,
                mask_token_id=mask_token_id,
                device=device,
            )
            if progress_bar is not None:
                progress_bar.set_postfix(
                    train_loss=f"{train_loss:.4f}",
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
        raise RuntimeError(f"Discrete flow matching stage '{stage_name}' produced no valid checkpoint.")
    return best_state, best_epoch, best_val_loss, step_count


def save_checkpoint(
    checkpoint_path: Path,
    *,
    model: nn.Module,
    model_config: DiscreteFlowMatchingModelConfig,
    training_config: TrainingConfig,
    flow_config: DiscreteFlowMatchingFlowConfig,
    result: TrainingResult,
    extra_payload: dict[str, Any] | None = None,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "flow_config": asdict(flow_config),
        "training_result": {
            "stage_results": [asdict(stage_result) for stage_result in result.stage_results],
            "best_overall_stage_name": result.best_overall_stage_name,
            "best_overall_epoch": result.best_overall_epoch,
            "best_overall_val_loss": result.best_overall_val_loss,
            "train_loss": result.train_loss,
            "final_val_loss": result.final_val_loss,
            "test_loss": result.test_loss,
        },
    }
    if extra_payload:
        payload.update(extra_payload)
    torch.save(payload, checkpoint_path)


def run_training_pipeline(
    *,
    model: nn.Module,
    training_config: TrainingConfig,
    flow_config: DiscreteFlowMatchingFlowConfig,
    vocabulary_size: int,
    mask_token_id: int | None,
    train_loaders: dict[TrainingStages, DataLoader],
    val_loader: DataLoader,
    test_loader: DataLoader | None,
    device: str,
    checkpoint_path: Path | None = None,
    model_config: DiscreteFlowMatchingModelConfig | None = None,
    extra_payload: dict[str, Any] | None = None,
    trial: optuna.Trial | None = None,  # type: ignore
    show_progress: bool = True,
) -> TrainingResult:
    stage_results: list[StageResult] = []
    best_overall_state: dict[str, torch.Tensor] | None = None
    best_overall_stage_name: str | None = None
    best_overall_stage_key: TrainingStages | None = None
    best_overall_epoch: int | None = None
    best_overall_val_loss = math.inf
    report_offset = 0
    step_count = 0

    for stage in training_config.stages:
        state_dict, best_epoch, best_val_loss, step_count = train_stage(
            model,
            train_loaders[stage.name],
            val_loader,
            training_config=training_config,
            flow_config=flow_config,
            vocabulary_size=vocabulary_size,
            mask_token_id=mask_token_id,
            learning_rate=stage.learning_rate,
            max_epochs=stage.max_epochs,
            patience=stage.patience,
            stage_name=str(stage.name.value),
            device=device,
            optimizer_step_offset=step_count,
            trial=trial,
            report_offset=report_offset,
            show_progress=show_progress,
        )
        model.load_state_dict(state_dict)
        model.to(device)
        stage_results.append(StageResult(stage_name=str(stage.name.value), best_epoch=best_epoch, best_val_loss=best_val_loss))
        if best_val_loss < best_overall_val_loss:
            best_overall_state = state_dict
            best_overall_stage_name = str(stage.name.value)
            best_overall_stage_key = stage.name
            best_overall_epoch = best_epoch
            best_overall_val_loss = best_val_loss
        report_offset += stage.max_epochs

    if best_overall_state is not None:
        model.load_state_dict(best_overall_state)
        model.to(device)

    scheduler = PolynomialConvexScheduler(n=flow_config.scheduler_power)
    path = MixtureDiscreteProbPath(scheduler=scheduler)
    loss_fn = MixturePathGeneralizedKL(path=path)
    train_loader_for_metrics = train_loaders[best_overall_stage_key or TrainingStages.FINE_TUNING]
    train_loss = _evaluate_loss(
        model,
        train_loader_for_metrics,
        path=path,
        loss_fn=loss_fn,
        flow_config=flow_config,
        vocabulary_size=vocabulary_size,
        mask_token_id=mask_token_id,
        device=device,
    )
    final_val_loss = _evaluate_loss(
        model,
        val_loader,
        path=path,
        loss_fn=loss_fn,
        flow_config=flow_config,
        vocabulary_size=vocabulary_size,
        mask_token_id=mask_token_id,
        device=device,
    )
    test_loss = None
    if test_loader is not None:
        test_loss = _evaluate_loss(
            model,
            test_loader,
            path=path,
            loss_fn=loss_fn,
            flow_config=flow_config,
            vocabulary_size=vocabulary_size,
            mask_token_id=mask_token_id,
            device=device,
        )

    result = TrainingResult(
        stage_results=stage_results,
        best_overall_stage_name=best_overall_stage_name,
        best_overall_epoch=best_overall_epoch,
        best_overall_val_loss=None if not math.isfinite(best_overall_val_loss) else float(best_overall_val_loss),
        train_loss=train_loss,
        final_val_loss=final_val_loss,
        test_loss=test_loss,
    )

    if checkpoint_path is not None and model_config is not None:
        save_checkpoint(
            checkpoint_path,
            model=model,
            model_config=model_config,
            training_config=training_config,
            flow_config=flow_config,
            result=result,
            extra_payload=extra_payload,
        )

    return result
