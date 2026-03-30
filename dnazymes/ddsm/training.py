from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dnazymes.common.config import TrainingStages

import external.ddsm as ddsm_module
from external.ddsm import (
    UnitStickBreakingTransform,
    diffusion_factory,
    gx_to_gv,
    jacobi_diffusion_density,
    noise_factory,
    ode_likelihood,
)

from .config import DDSMModelConfig, DDSMNoiseConfig, DDSMTrainingConfig
from .data import TOKEN_TO_INDEX

try:
    import optuna
except ImportError:
    optuna = None


@dataclass(frozen=True)
class DDSMStageResult:
    stage_name: str
    best_epoch: int
    best_val_loss: float
    best_val_elbo: float | None = None
    best_val_ppl: float | None = None


@dataclass(frozen=True)
class DDSMTrainingResult:
    stage_results: list[DDSMStageResult]
    best_overall_stage_name: str | None
    best_overall_epoch: int | None
    best_overall_val_loss: float | None
    train_loss: float | None
    train_elbo: float | None
    train_ppl: float | None
    final_val_loss: float
    final_val_elbo: float | None
    final_val_ppl: float | None
    test_loss: float | None
    test_elbo: float | None
    test_ppl: float | None


@dataclass(frozen=True)
class DDSMNoiseCache:
    v_one: torch.Tensor
    v_zero: torch.Tensor
    v_one_loggrad: torch.Tensor
    v_zero_loggrad: torch.Tensor
    timepoints: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    num_categories: int
    speed_balanced: bool


def elbo_to_ppl(elbo: float | None) -> float | None:
    if elbo is None or not math.isfinite(elbo):
        return None
    exponent = -float(elbo)
    if exponent >= 80:
        return float("inf")
    return float(math.exp(exponent))


def _finite_or_none(value: float | None) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def ensure_presampled_noise(*, noise_config: DDSMNoiseConfig, num_categories: int, device: str) -> DDSMNoiseCache:
    noise_path = Path(noise_config.path)
    noise_path.parent.mkdir(parents=True, exist_ok=True)

    if noise_path.exists():
        v_one, v_zero, v_one_loggrad, v_zero_loggrad, timepoints = torch.load(noise_path)
    else:
        alpha = torch.ones(num_categories - 1, dtype=torch.float32, device=device)
        beta = torch.arange(num_categories - 1, 0, -1, dtype=torch.float32, device=device)
        v_one, v_zero, v_one_loggrad, v_zero_loggrad, timepoints = noise_factory(
            noise_config.num_samples,
            noise_config.num_time_steps,
            alpha,
            beta,
            total_time=noise_config.max_time,
            order=noise_config.order,
            time_steps=noise_config.steps_per_tick,
            speed_balanced=noise_config.speed_balanced,
            logspace=noise_config.logspace,
            mode=noise_config.mode,
            device=device,
        )
        payload = (
            v_one.cpu(),
            v_zero.cpu(),
            v_one_loggrad.cpu(),
            v_zero_loggrad.cpu(),
            torch.tensor(timepoints, dtype=torch.float32),
        )
        torch.save(payload, noise_path)
        v_one, v_zero, v_one_loggrad, v_zero_loggrad, timepoints = payload

    alpha = torch.ones(num_categories - 1, dtype=torch.float32)
    beta = torch.arange(num_categories - 1, 0, -1, dtype=torch.float32)
    return DDSMNoiseCache(
        v_one=v_one,
        v_zero=v_zero,
        v_one_loggrad=v_one_loggrad,
        v_zero_loggrad=v_zero_loggrad,
        timepoints=timepoints.to(torch.float32),
        alpha=alpha,
        beta=beta,
        num_categories=num_categories,
        speed_balanced=noise_config.speed_balanced,
    )


def _speed_factors(num_categories: int, *, speed_balanced: bool, device: str) -> torch.Tensor:
    if speed_balanced:
        return 2 / (
            torch.ones(num_categories - 1, device=device)
            + torch.arange(num_categories - 1, 0, -1, device=device).float()
        )
    return torch.ones(num_categories - 1, device=device)


def build_token_loss_weights(training_config: DDSMTrainingConfig, *, device: str) -> torch.Tensor:
    weights = torch.full((len(TOKEN_TO_INDEX),), float(training_config.dna_token_loss_weight), device=device)
    weights[TOKEN_TO_INDEX["[EOS]"]] = float(training_config.eos_token_loss_weight)
    weights[TOKEN_TO_INDEX["[PAD]"]] = float(training_config.pad_token_loss_weight)
    return weights


def ddsm_loss_fn(
    score: torch.Tensor,
    perturbed_x_grad: torch.Tensor,
    perturbed_x: torch.Tensor,
    *,
    clean_x: torch.Tensor | None = None,
    token_loss_weights: torch.Tensor | None = None,
    speed_factors: torch.Tensor,
    sb: UnitStickBreakingTransform,
    importance_sampling_weights: torch.Tensor | None = None,
    create_graph: bool = True,
) -> torch.Tensor:
    nd = perturbed_x.ndim
    perturbed_v = sb._inverse(perturbed_x, prevent_nan=True).detach()
    if importance_sampling_weights is not None:
        safe_importance_weights = importance_sampling_weights.clamp(min=1e-8)
        weights = 1.0 / safe_importance_weights[(...,) + (None,) * (nd - 1)]
    else:
        weights = 1.0
    diff = gx_to_gv(score, perturbed_x, create_graph=create_graph, compute_gradlogdet=False) - gx_to_gv(
        perturbed_x_grad,
        perturbed_x,
        create_graph=False,
        compute_gradlogdet=False,
    )
    weighted = (
        weights
        * speed_factors[(None,) * (nd - 1)]
        * perturbed_v
        * (1 - perturbed_v)
        * (diff ** 2)
    )
    if clean_x is not None and token_loss_weights is not None:
        token_ids = clean_x.argmax(dim=-1)
        position_weights = token_loss_weights[token_ids][..., None]
        weighted = weighted * position_weights
    reduce_dims = tuple(range(1, weighted.ndim))
    return torch.mean(torch.mean(weighted, dim=reduce_dims))


def estimate_importance_weights(
    dataloader: DataLoader,
    *,
    noise_cache: DDSMNoiseCache,
    token_loss_weights: torch.Tensor,
    device: str,
    num_batches: int,
) -> torch.Tensor:
    sb = UnitStickBreakingTransform()
    speed_factors = _speed_factors(noise_cache.num_categories, speed_balanced=noise_cache.speed_balanced, device=device)
    n_time_steps = int(noise_cache.timepoints.shape[0])
    time_dependent_cums = torch.zeros(n_time_steps, device=device)
    time_dependent_counts = torch.zeros(n_time_steps, device=device)

    for batch_index, x_cpu in enumerate(dataloader):
        if num_batches > 0 and batch_index >= num_batches:
            break
        random_t_cpu = torch.randint(0, n_time_steps, (x_cpu.shape[0],), dtype=torch.long)
        random_t = random_t_cpu.to(device)
        clean_x = x_cpu.to(device)
        perturbed_x_cpu, perturbed_x_grad_cpu = diffusion_factory(
            x_cpu,
            random_t_cpu,
            noise_cache.v_one,
            noise_cache.v_zero,
            noise_cache.v_one_loggrad,
            noise_cache.v_zero_loggrad,
            noise_cache.alpha,
            noise_cache.beta,
            device="cpu",
        )
        perturbed_x = perturbed_x_cpu.to(device)
        perturbed_x_grad = perturbed_x_grad_cpu.to(device)
        perturbed_v = sb._inverse(perturbed_x, prevent_nan=True).detach()
        gvv = gx_to_gv(perturbed_x_grad, perturbed_x, compute_gradlogdet=False)
        token_ids = clean_x.argmax(dim=-1)
        position_weights = token_loss_weights[token_ids][..., None]
        time_dependent_cums[random_t] += (
            (position_weights * perturbed_v * (1 - perturbed_v) * speed_factors[(None,) * (x_cpu.ndim - 1)] * (gvv ** 2))
            .view(x_cpu.shape[0], -1)
            .mean(dim=1)
            .detach()
        )
        time_dependent_counts[random_t] += 1

    weights = time_dependent_cums / time_dependent_counts.clamp(min=1)
    weights = weights.clamp(min=1e-8)
    return weights / weights.mean().clamp(min=1e-8)


def evaluate_ddsm_loss(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    noise_cache: DDSMNoiseCache,
    importance_weights: torch.Tensor,
    token_loss_weights: torch.Tensor,
    device: str,
) -> float:
    model.eval()
    sb = UnitStickBreakingTransform()
    speed_factors = _speed_factors(noise_cache.num_categories, speed_balanced=noise_cache.speed_balanced, device=device)
    n_time_steps = int(noise_cache.timepoints.shape[0])
    total_loss = 0.0
    total_items = 0

    with torch.set_grad_enabled(True):
        for x_cpu in dataloader:
            random_t_cpu = torch.randint(0, n_time_steps, (x_cpu.shape[0],), dtype=torch.long)
            random_t = random_t_cpu.to(device)
            clean_x = x_cpu.to(device)
            perturbed_x_cpu, perturbed_x_grad_cpu = diffusion_factory(
                x_cpu,
                random_t_cpu,
                noise_cache.v_one,
                noise_cache.v_zero,
                noise_cache.v_one_loggrad,
                noise_cache.v_zero_loggrad,
                noise_cache.alpha,
                noise_cache.beta,
                device="cpu",
            )
            perturbed_x = perturbed_x_cpu.to(device)
            perturbed_x_grad = perturbed_x_grad_cpu.to(device)
            random_timepoints = noise_cache.timepoints.to(device)[random_t]
            score = model(perturbed_x, random_timepoints)
            loss = ddsm_loss_fn(
                score,
                perturbed_x_grad,
                perturbed_x,
                clean_x=clean_x,
                token_loss_weights=token_loss_weights,
                speed_factors=speed_factors,
                sb=sb,
                importance_sampling_weights=torch.sqrt(importance_weights.clamp(min=1e-8))[random_t],
                create_graph=False,
            )
            total_loss += float(loss.item()) * x_cpu.shape[0]
            total_items += x_cpu.shape[0]
    model.train()
    return total_loss / max(1, total_items)


def _compute_batch_elbo(
    x_cpu: torch.Tensor,
    *,
    model: nn.Module,
    noise_cache: DDSMNoiseCache,
    noise_config: DDSMNoiseConfig,
    device: str,
) -> torch.Tensor:
    sb = UnitStickBreakingTransform()
    min_time = float(noise_cache.timepoints[0].item())
    max_time = float(noise_cache.timepoints[-1].item())
    diffusion_factory_fn = lambda x, time_inds: diffusion_factory(
        x,
        time_inds,
        noise_cache.v_one,
        noise_cache.v_zero,
        noise_cache.v_one_loggrad,
        noise_cache.v_zero_loggrad,
        noise_cache.alpha,
        noise_cache.beta,
        device="cpu",
    )
    perturbed_x_cpu, _ = diffusion_factory_fn(x_cpu, torch.zeros(x_cpu.shape[0], dtype=torch.long))
    perturbed_x = perturbed_x_cpu.to(device)
    x = x_cpu.to(device)
    v = sb._inverse(x, prevent_nan=False)
    perturbed_v = sb._inverse(perturbed_x, prevent_nan=False)
    original_prior_likelihood = ddsm_module.prior_likelihood

    def _prior_likelihood_on_device(v_like, alpha_like, beta_like, device_arg=None):
        return original_prior_likelihood(v_like, alpha_like, beta_like, device=device)

    ddsm_module.prior_likelihood = _prior_likelihood_on_device
    try:
        _, loglik = ode_likelihood(
            perturbed_v,
            model,
            eps=1e-5,
            min_time=min_time,
            max_time=max_time,
            device=device,
            alpha=None,
            beta=None,
            speed_balanced=noise_cache.speed_balanced,
        )
    finally:
        ddsm_module.prior_likelihood = original_prior_likelihood
    sequence_length = max(1, int(np.prod(x.shape[1:-1])))
    loglik = loglik / sequence_length
    loglik_x = (torch.log(perturbed_x.clamp(min=1e-8)) * (x == 1)).sum(-1).mean()
    qlog = jacobi_diffusion_density(
        v.float(),
        perturbed_v.float(),
        min_time,
        noise_cache.alpha.to(device),
        noise_cache.beta.to(device),
        order=noise_config.elbo_order,
        speed_balanced=noise_cache.speed_balanced,
    ).log()
    qlog = (qlog.sum(-1) + sb.log_abs_det_jacobian(perturbed_v)).mean().float()
    elbo = loglik + loglik_x - qlog
    if isinstance(elbo, torch.Tensor) and elbo.ndim > 0:
        elbo = elbo.mean()
    return elbo


def evaluate_ddsm_elbo(
    model: nn.Module,
    dataloader: DataLoader,
    *,
    noise_cache: DDSMNoiseCache,
    noise_config: DDSMNoiseConfig,
    device: str,
) -> float:
    if noise_config.elbo_eval_num_batches <= 0:
        return math.nan
    model.eval()
    elbos: list[float] = []
    with torch.set_grad_enabled(True):
        for batch_index, x_cpu in enumerate(dataloader):
            if batch_index >= noise_config.elbo_eval_num_batches:
                break
            elbo = _compute_batch_elbo(x_cpu, model=model, noise_cache=noise_cache, noise_config=noise_config, device=device)
            elbos.append(float(elbo.detach().mean().cpu().item()))
    model.train()
    return float(np.mean(elbos)) if elbos else math.nan


def train_ddsm_stage(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    training_config: DDSMTrainingConfig,
    learning_rate: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    stage_name: str,
    noise_cache: DDSMNoiseCache,
    noise_config: DDSMNoiseConfig,
    device: str,
    trial: optuna.Trial | None = None, # type: ignore
    report_offset: int = 0,
    show_progress: bool = True,
) -> tuple[dict[str, torch.Tensor], int, float, torch.Tensor, float | None, float | None]:
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    sb = UnitStickBreakingTransform()
    speed_factors = _speed_factors(noise_cache.num_categories, speed_balanced=noise_cache.speed_balanced, device=device)
    token_loss_weights = build_token_loss_weights(training_config, device=device)
    importance_weights = estimate_importance_weights(
        train_loader,
        noise_cache=noise_cache,
        token_loss_weights=token_loss_weights,
        device=device,
        num_batches=noise_config.weight_estimation_num_batches,
    )
    n_time_steps = int(noise_cache.timepoints.shape[0])
    timepoints = noise_cache.timepoints.to(device)

    best_state: dict[str, torch.Tensor] | None = None
    best_val_loss = math.inf
    best_val_elbo: float | None = None
    best_val_ppl: float | None = None
    best_epoch = 0
    bad_epochs = 0

    epoch_iterator = range(1, max_epochs + 1)
    progress_bar = tqdm(epoch_iterator, desc=stage_name, leave=False) if show_progress else None
    iterator = progress_bar if progress_bar is not None else epoch_iterator

    try:
        for epoch in iterator:
            model.train()
            train_loss_sum = 0.0
            total_items = 0
            safe_importance_weights = importance_weights.clamp(min=1e-8)
            sampling_probabilities = (torch.sqrt(safe_importance_weights) / torch.sqrt(safe_importance_weights).sum()).detach()
            for x_cpu in train_loader:
                random_t_cpu = torch.from_numpy(
                    np.random.choice(np.arange(n_time_steps), size=x_cpu.shape[0], p=sampling_probabilities.cpu().numpy())
                ).long()
                random_t = random_t_cpu.to(device)
                clean_x = x_cpu.to(device)
                perturbed_x_cpu, perturbed_x_grad_cpu = diffusion_factory(
                    x_cpu,
                    random_t_cpu,
                    noise_cache.v_one,
                    noise_cache.v_zero,
                    noise_cache.v_one_loggrad,
                    noise_cache.v_zero_loggrad,
                    noise_cache.alpha,
                    noise_cache.beta,
                    device="cpu",
                )
                perturbed_x = perturbed_x_cpu.to(device)
                perturbed_x_grad = perturbed_x_grad_cpu.to(device)
                random_timepoints = timepoints[random_t]
                score = model(perturbed_x, random_timepoints)
                loss = ddsm_loss_fn(
                    score,
                    perturbed_x_grad,
                    perturbed_x,
                    clean_x=clean_x,
                    token_loss_weights=token_loss_weights,
                    speed_factors=speed_factors,
                    sb=sb,
                    importance_sampling_weights=torch.sqrt(safe_importance_weights)[random_t],
                    create_graph=True,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                train_loss_sum += float(loss.item()) * x_cpu.shape[0]
                total_items += x_cpu.shape[0]

            train_loss = train_loss_sum / max(1, total_items)
            val_loss = evaluate_ddsm_loss(
                model,
                val_loader,
                noise_cache=noise_cache,
                importance_weights=importance_weights,
                token_loss_weights=token_loss_weights,
                device=device,
            )
            val_elbo: float | None = None
            val_ppl: float | None = None
            if trial is None and noise_config.elbo_eval_num_batches > 0:
                val_elbo = _finite_or_none(evaluate_ddsm_elbo(
                    model,
                    val_loader,
                    noise_cache=noise_cache,
                    noise_config=noise_config,
                    device=device,
                ))
                val_ppl = elbo_to_ppl(val_elbo)
            if progress_bar is not None:
                postfix: dict[str, str] = {
                    "train_loss": f"{train_loss:.4f}",
                    "val_loss": f"{val_loss:.4f}",
                    "best_val": f"{min(best_val_loss, val_loss):.4f}",
                }
                if val_elbo is not None and math.isfinite(val_elbo):
                    postfix["val_elbo"] = f"{val_elbo:.4f}"
                if val_ppl is not None:
                    postfix["val_ppl"] = f"{val_ppl:.4f}" if math.isfinite(val_ppl) else "inf"
                progress_bar.set_postfix(postfix)

            if trial is not None:
                trial.report(-val_loss, report_offset + epoch)
                if trial.should_prune():
                    raise optuna.exceptions.TrialPruned()

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_val_elbo = val_elbo
                best_val_ppl = val_ppl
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
        raise RuntimeError(f"DDSM stage '{stage_name}' produced no valid checkpoint.")
    return best_state, best_epoch, best_val_loss, importance_weights, best_val_elbo, best_val_ppl


def save_ddsm_checkpoint(
    checkpoint_path: Path,
    *,
    model: nn.Module,
    model_config: DDSMModelConfig,
    training_config: DDSMTrainingConfig,
    noise_config: DDSMNoiseConfig,
    result: DDSMTrainingResult,
    extra_payload: dict[str, Any] | None = None,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "noise_config": {**asdict(noise_config), "path": str(noise_config.path)},
        "training_result": {
            "stage_results": [asdict(stage_result) for stage_result in result.stage_results],
            "best_overall_stage_name": result.best_overall_stage_name,
            "best_overall_epoch": result.best_overall_epoch,
            "best_overall_val_loss": result.best_overall_val_loss,
            "train_loss": result.train_loss,
            "train_elbo": result.train_elbo,
            "train_ppl": result.train_ppl,
            "final_val_loss": result.final_val_loss,
            "final_val_elbo": result.final_val_elbo,
            "final_val_ppl": result.final_val_ppl,
            "test_loss": result.test_loss,
            "test_elbo": result.test_elbo,
            "test_ppl": result.test_ppl,
        },
    }
    if extra_payload:
        payload.update(extra_payload)
    torch.save(payload, checkpoint_path)


def run_ddsm_training_pipeline(
    *,
    model: nn.Module,
    training_config: DDSMTrainingConfig,
    noise_config: DDSMNoiseConfig,
    train_loaders: dict[TrainingStages, DataLoader],
    val_loader: DataLoader,
    test_loader: DataLoader | None,
    device: str,
    checkpoint_path: Path | None = None,
    model_config: DDSMModelConfig | None = None,
    extra_payload: dict[str, Any] | None = None,
    trial: optuna.Trial | None = None, # type: ignore
    show_progress: bool = True,
    compute_final_elbo: bool = False,
) -> DDSMTrainingResult:
    sample_batch = next(iter(val_loader))
    num_categories = int(sample_batch.shape[-1])
    noise_cache = ensure_presampled_noise(noise_config=noise_config, num_categories=num_categories, device=device)

    stage_schedule = [
        (TrainingStages.ALL_DNAZYMES_PRETRAIN, training_config.stage1_learning_rate, training_config.stage1_max_epochs, training_config.stage1_patience),
        (TrainingStages.RNA_CLEAVING_DNAZYMES_AUG, training_config.stage2_learning_rate, training_config.stage2_max_epochs, training_config.stage2_patience),
        (TrainingStages.FINE_TUNING, training_config.stage3_learning_rate, training_config.stage3_max_epochs, training_config.stage3_patience),
    ]

    stage_results: list[DDSMStageResult] = []
    best_overall_state: dict[str, torch.Tensor] | None = None
    best_overall_stage_name: str | None = None
    best_overall_stage_key: TrainingStages | None = None
    best_overall_epoch: int | None = None
    best_overall_val_loss = math.inf
    report_offset = 0
    for stage_name, learning_rate, max_epochs, patience in stage_schedule:
        state_dict, best_epoch, best_val_loss, _, best_val_elbo, best_val_ppl = train_ddsm_stage(
            model,
            train_loaders[stage_name],
            val_loader,
            training_config=training_config,
            learning_rate=learning_rate,
            weight_decay=training_config.weight_decay,
            max_epochs=max_epochs,
            patience=patience,
            stage_name=str(stage_name.value),
            noise_cache=noise_cache,
            noise_config=noise_config,
            device=device,
            trial=trial,
            report_offset=report_offset,
            show_progress=show_progress,
        )
        model.load_state_dict(state_dict)
        model.to(device)
        stage_results.append(
            DDSMStageResult(
                stage_name=str(stage_name.value),
                best_epoch=best_epoch,
                best_val_loss=best_val_loss,
                best_val_elbo=best_val_elbo,
                best_val_ppl=best_val_ppl,
            )
        )
        if best_val_loss < best_overall_val_loss:
            best_overall_state = state_dict
            best_overall_stage_name = str(stage_name.value)
            best_overall_stage_key = stage_name
            best_overall_epoch = best_epoch
            best_overall_val_loss = best_val_loss
        report_offset += max_epochs

    if best_overall_state is not None:
        model.load_state_dict(best_overall_state)
        model.to(device)

    metrics_train_loader_key = best_overall_stage_key or TrainingStages.FINE_TUNING
    final_importance_weights = estimate_importance_weights(
        train_loaders[metrics_train_loader_key],
        noise_cache=noise_cache,
        token_loss_weights=build_token_loss_weights(training_config, device=device),
        device=device,
        num_batches=noise_config.weight_estimation_num_batches,
    )
    token_loss_weights = build_token_loss_weights(training_config, device=device)
    train_loss = evaluate_ddsm_loss(
        model,
        train_loaders[metrics_train_loader_key],
        noise_cache=noise_cache,
        importance_weights=final_importance_weights,
        token_loss_weights=token_loss_weights,
        device=device,
    )
    train_elbo = None
    if compute_final_elbo:
        train_elbo = _finite_or_none(
            evaluate_ddsm_elbo(model, train_loaders[metrics_train_loader_key], noise_cache=noise_cache, noise_config=noise_config, device=device)
        )
    train_ppl = elbo_to_ppl(train_elbo)
    final_val_loss = evaluate_ddsm_loss(
        model,
        val_loader,
        noise_cache=noise_cache,
        importance_weights=final_importance_weights,
        token_loss_weights=token_loss_weights,
        device=device,
    )
    final_val_elbo = None
    if compute_final_elbo:
        final_val_elbo = _finite_or_none(
            evaluate_ddsm_elbo(model, val_loader, noise_cache=noise_cache, noise_config=noise_config, device=device)
        )
    final_val_ppl = elbo_to_ppl(final_val_elbo)
    test_loss = None
    test_elbo = None
    test_ppl = None
    if test_loader is not None:
        test_loss = evaluate_ddsm_loss(
            model,
            test_loader,
            noise_cache=noise_cache,
            importance_weights=final_importance_weights,
            token_loss_weights=token_loss_weights,
            device=device,
        )
        if compute_final_elbo:
            test_elbo = _finite_or_none(
                evaluate_ddsm_elbo(model, test_loader, noise_cache=noise_cache, noise_config=noise_config, device=device)
            )
        test_ppl = elbo_to_ppl(test_elbo)

    result = DDSMTrainingResult(
        stage_results=stage_results,
        best_overall_stage_name=best_overall_stage_name,
        best_overall_epoch=best_overall_epoch,
        best_overall_val_loss=None if not math.isfinite(best_overall_val_loss) else best_overall_val_loss,
        train_loss=train_loss,
        train_elbo=train_elbo,
        train_ppl=train_ppl,
        final_val_loss=final_val_loss,
        final_val_elbo=final_val_elbo,
        final_val_ppl=final_val_ppl,
        test_loss=test_loss,
        test_elbo=test_elbo,
        test_ppl=test_ppl,
    )

    if checkpoint_path is not None and model_config is not None:
        save_ddsm_checkpoint(
            checkpoint_path,
            model=model,
            model_config=model_config,
            training_config=training_config,
            noise_config=noise_config,
            result=result,
            extra_payload=extra_payload,
        )
    return result
