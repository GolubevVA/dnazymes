from __future__ import annotations

import math
from dataclasses import asdict, dataclass, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import TrainingConfig

try:
    import optuna
except ImportError:
    optuna = None


@dataclass(frozen=True)
class StageResult:
    stage_name: str
    best_epoch: int
    best_val_nll: float

    @property
    def best_val_ppl(self) -> float:
        return math.exp(self.best_val_nll)


@dataclass(frozen=True)
class TrainingResult:
    stage_results: list[StageResult]
    final_val_nll: float
    test_nll: float | None

    @property
    def final_val_ppl(self) -> float:
        return math.exp(self.final_val_nll)

    @property
    def test_ppl(self) -> float | None:
        if self.test_nll is None:
            return None
        return math.exp(self.test_nll)


def evaluate_nll(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    device: str,
    vocab_size: int,
    pad_token_id: int,
    criterion: nn.Module | None = None,
) -> float:
    loss_fn = criterion or nn.CrossEntropyLoss(ignore_index=pad_token_id)
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = loss_fn(logits.reshape(-1, vocab_size), y.reshape(-1))
            tokens = (y != pad_token_id).sum().item()
            total_nll += float(loss.item()) * tokens
            total_tokens += tokens
    return total_nll / max(1, total_tokens)


def _format_stage_desc(stage_name: str | Enum | None) -> str:
    if stage_name is None:
        return "Training"
    if isinstance(stage_name, Enum):
        return str(stage_name.value)
    return str(stage_name)


def train_stage(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    optimizer: torch.optim.Optimizer,
    max_epochs: int,
    patience: int,
    gradient_clip_norm: float,
    device: str,
    vocab_size: int,
    pad_token_id: int,
    trial: optuna.Trial | None = None,  # type: ignore[attr-defined]
    report_offset: int = 0,
    stage_name: str | Enum | None = None,
    show_progress: bool = True,
    leave_progress: bool = False,
) -> tuple[float, dict[str, torch.Tensor], int]:
    criterion = nn.CrossEntropyLoss(ignore_index=pad_token_id)
    best_state: dict[str, torch.Tensor] | None = None
    best_val_nll = float("inf")
    best_epoch = 0
    bad_epochs = 0

    desc = _format_stage_desc(stage_name)
    if trial is not None:
        desc = f"Trial {trial.number} | {desc}"

    epoch_iterator = range(1, max_epochs + 1)
    progress_bar = tqdm(epoch_iterator, desc=desc, leave=leave_progress) if show_progress else None
    iterator = progress_bar if progress_bar is not None else epoch_iterator

    try:
        for epoch in iterator:
            model.train()
            train_nll_sum = 0.0
            train_token_count = 0
            for x, y in train_loader:
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()

                token_count = (y != pad_token_id).sum().item()
                train_nll_sum += float(loss.item()) * token_count
                train_token_count += token_count

            train_nll = train_nll_sum / max(1, train_token_count)
            val_nll = evaluate_nll(
                model,
                val_loader,
                device=device,
                vocab_size=vocab_size,
                pad_token_id=pad_token_id,
                criterion=criterion,
            )

            if progress_bar is not None:
                progress_bar.set_postfix(
                    train_ppl=f"{math.exp(train_nll):.2f}",
                    val_ppl=f"{math.exp(val_nll):.2f}",
                    best_ppl=f"{math.exp(min(best_val_nll, val_nll)):.2f}",
                )

            if trial is not None:
                trial.report(val_nll, report_offset + epoch)
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

            if val_nll < best_val_nll - 1e-4:
                best_val_nll = val_nll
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
        raise RuntimeError("Stage finished without producing a valid checkpoint state.")

    return best_val_nll, best_state, best_epoch


def run_training_pipeline(
    model: nn.Module,
    training_config: TrainingConfig,
    train_loaders: dict[Any, DataLoader],
    val_loader: DataLoader,
    *,
    device: str,
    vocab_size: int,
    pad_token_id: int,
    test_loader: DataLoader | None = None,
    checkpoint_path: Path | None = None,
    model_config: Any | None = None,
    extra_payload: dict[str, Any] | None = None,
    trial: optuna.Trial | None = None,  # type: ignore[attr-defined]
    show_progress: bool = True,
    leave_progress: bool = False,
) -> TrainingResult:
    report_offset = 0
    stage_results: list[StageResult] = []

    for stage in training_config.stages:
        if stage.name not in train_loaders:
            raise KeyError(f"Missing train dataloader for stage '{stage.name}'.")

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=stage.learning_rate,
            weight_decay=training_config.weight_decay,
        )
        best_val_nll, best_state, best_epoch = train_stage(
            model,
            train_loaders[stage.name],
            val_loader,
            optimizer=optimizer,
            max_epochs=stage.max_epochs,
            patience=stage.patience,
            gradient_clip_norm=training_config.gradient_clip_norm,
            device=device,
            vocab_size=vocab_size,
            pad_token_id=pad_token_id,
            trial=trial,
            report_offset=report_offset,
            stage_name=stage.name,
            show_progress=show_progress,
            leave_progress=leave_progress,
        )
        model.load_state_dict(best_state)
        model.to(device)
        stage_results.append(StageResult(_format_stage_desc(stage.name), best_epoch, best_val_nll))
        report_offset += stage.max_epochs + 20

    final_val_nll = evaluate_nll(
        model,
        val_loader,
        device=device,
        vocab_size=vocab_size,
        pad_token_id=pad_token_id,
    )
    test_nll = None
    if test_loader is not None:
        test_nll = evaluate_nll(
            model,
            test_loader,
            device=device,
            vocab_size=vocab_size,
            pad_token_id=pad_token_id,
        )

    result = TrainingResult(
        stage_results=stage_results,
        final_val_nll=final_val_nll,
        test_nll=test_nll,
    )

    if checkpoint_path is not None:
        save_checkpoint(
            checkpoint_path=checkpoint_path,
            model=model,
            training_result=result,
            model_config=model_config,
            training_config=training_config,
            extra_payload=extra_payload,
        )

    return result


def save_checkpoint(
    checkpoint_path: Path,
    *,
    model: nn.Module,
    training_result: TrainingResult,
    model_config: Any | None,
    training_config: TrainingConfig,
    extra_payload: dict[str, Any] | None = None,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "training_result": {
            "final_val_nll": training_result.final_val_nll,
            "final_val_ppl": training_result.final_val_ppl,
            "test_nll": training_result.test_nll,
            "test_ppl": training_result.test_ppl,
            "stage_results": [
                {
                    "stage_name": stage_result.stage_name,
                    "best_epoch": stage_result.best_epoch,
                    "best_val_nll": stage_result.best_val_nll,
                    "best_val_ppl": stage_result.best_val_ppl,
                }
                for stage_result in training_result.stage_results
            ],
        },
        "training_config": asdict(training_config),
    }
    if model_config is not None:
        payload["model_config"] = asdict(model_config) if is_dataclass(model_config) else model_config
    if extra_payload:
        payload.update(extra_payload)
    torch.save(payload, checkpoint_path)
