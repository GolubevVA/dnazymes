from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from dnazymes.common import (
    DEFAULT_DATA_SPLIT_CONFIG,
    DEFAULT_OPTUNA_CONFIG,
    OptunaConfig,
    build_evoaug_augment_fn,
    build_split_config_from_args,
    default_data_paths,
    get_device,
    load_flat_params,
    project_root,
    set_seed,
)
from dnazymes.common.data.datasets import load_experiment_sequences
from dnazymes.ddsm.config import DEFAULT_DDSM_PARAMS, build_ddsm_configs_from_flat_params
from dnazymes.ddsm.data import DDSM_VOCAB, build_ddsm_experiment_loaders
from dnazymes.ddsm.model import DDSMScoreNet
from dnazymes.ddsm.optuna_search import run_optuna_search
from dnazymes.ddsm.training import run_ddsm_training_pipeline
from external.ddsm import Euler_Maruyama_sampler


def _is_finite_number(value: float | None) -> bool:
    return value is not None and value == value and value not in (float("inf"), float("-inf"))


def run_train(args: argparse.Namespace) -> None:
    root = project_root()
    data_paths = default_data_paths(root)
    split_config = build_split_config_from_args(args)
    device = args.device or get_device()
    set_seed(args.seed)

    params = load_flat_params(args.params_json, DEFAULT_DDSM_PARAMS)
    model_config, training_config, noise_config, augmentation_config = build_ddsm_configs_from_flat_params(params)
    if args.noise_path is not None:
        noise_config = type(noise_config)(**{**noise_config.__dict__, "path": Path(args.noise_path)})
    sequences = load_experiment_sequences(data_paths, split_config)
    augment_fn = build_evoaug_augment_fn(**augmentation_config)
    loaders = build_ddsm_experiment_loaders(
        sequences,
        max_len=split_config.max_len,
        batch_size=training_config.batch_size,
        augment_fn=augment_fn,
    )

    model = DDSMScoreNet(len(DDSM_VOCAB), model_config).to(device)
    checkpoint_path = Path(args.best_checkpoint)
    result = run_ddsm_training_pipeline(
        model=model,
        training_config=training_config,
        noise_config=noise_config,
        train_loaders=loaders.train_loaders,
        val_loader=loaders.val_loader,
        test_loader=loaders.test_loader,
        device=device,
        checkpoint_path=checkpoint_path,
        model_config=model_config,
        extra_payload={
            "model_family": "ddsm",
            "data_paths": {
                "rna_cleaving_sequences": str(data_paths.rna_cleaving_sequences),
                "all_dnazyme_sequences": str(data_paths.all_dnazyme_sequences),
            },
            "data_split_config": asdict(split_config),
            "augmentation_config": augmentation_config,
            "noise_config": {**asdict(noise_config), "path": str(noise_config.path)},
            "flat_params": params,
        },
        show_progress=not args.no_progress,
        compute_final_elbo=True,
    )

    print(f"Device: {device}")
    print(
        f"Global best checkpoint: stage={result.best_overall_stage_name}, "
        f"epoch={result.best_overall_epoch}, val_loss={result.best_overall_val_loss:.6f}"
    )
    for stage_result in result.stage_results:
        suffix_parts = [
            f"{stage_result.stage_name}: best_epoch={stage_result.best_epoch}",
            f"best_val_loss={stage_result.best_val_loss:.6f}",
        ]
        if _is_finite_number(stage_result.best_val_elbo):
            suffix_parts.append(f"best_val_elbo={stage_result.best_val_elbo:.6f}")
        if stage_result.best_val_ppl is not None:
            suffix_parts.append(
                f"best_val_ppl={stage_result.best_val_ppl:.6f}"
                if _is_finite_number(stage_result.best_val_ppl)
                else "best_val_ppl=inf"
            )
        print(", ".join(suffix_parts))
    if result.train_loss is not None:
        print(f"Train loss: {result.train_loss:.6f}")
    if _is_finite_number(result.train_elbo):
        print(f"Train ELBO: {result.train_elbo:.6f}")
    if result.train_ppl is not None:
        print(
            f"Train PPL (from ELBO): {result.train_ppl:.6f}"
            if _is_finite_number(result.train_ppl)
            else "Train PPL (from ELBO): inf"
        )
    print(f"Final validation loss: {result.final_val_loss:.6f}")
    if _is_finite_number(result.final_val_elbo):
        print(f"Final validation ELBO: {result.final_val_elbo:.6f}")
    if result.final_val_ppl is not None:
        print(
            f"Final validation PPL (from ELBO): {result.final_val_ppl:.6f}"
            if _is_finite_number(result.final_val_ppl)
            else "Final validation PPL (from ELBO): inf"
        )
    if result.test_loss is not None:
        print(f"Test loss: {result.test_loss:.6f}")
    if _is_finite_number(result.test_elbo):
        print(f"Test ELBO: {result.test_elbo:.6f}")
    if result.test_ppl is not None:
        print(
            f"Test PPL (from ELBO): {result.test_ppl:.6f}"
            if _is_finite_number(result.test_ppl)
            else "Test PPL (from ELBO): inf"
        )
    print(f"Best checkpoint saved to: {checkpoint_path}")

    sample_count = int(getattr(args, "sample_count", 0)) if hasattr(args, "sample_count") else 0
    if sample_count > 0:
        model.eval()
        sample_batch = next(iter(loaders.val_loader))
        sample_shape = tuple(sample_batch.shape[1:])
        try:
            samples = Euler_Maruyama_sampler(
                model,
                sample_shape,
                batch_size=sample_count,
                device=device,
                max_time=model_config.max_time,
                num_steps=200,
                speed_balanced=noise_config.speed_balanced,
            )
        except Exception as exc:
            print(f"Sampling failed: {exc}")
            return

        indices = samples.argmax(dim=-1).cpu().numpy()
        for i in range(indices.shape[0]):
            tokens = []
            seq_length = 0
            for idx in indices[i]:
                token = DDSM_VOCAB[int(idx)]
                seq_length += 1
                if token == "[EOS]":
                    seq_length -= 1
                elif token == "[PAD]":
                    seq_length -= 1
                tokens.append(token)
            sequence = "".join(tokens)
            print(f"sample_{i + 1}: {sequence} | len={seq_length}")


def run_tune(args: argparse.Namespace) -> None:
    root = project_root()
    data_paths = default_data_paths(root)
    split_config = build_split_config_from_args(args)
    device = args.device or get_device()
    set_seed(args.seed)
    optuna_config = OptunaConfig(
        n_trials=args.n_trials,
        timeout_seconds=args.timeout,
        warmup_steps=args.warmup_steps,
    )
    result = run_optuna_search(
        data_paths=data_paths,
        split_config=split_config,
        device=device,
        optuna_config=optuna_config,
        seed=args.seed,
        best_params_output=args.best_params_out,
    )
    print(f"Best validation loss: {result.best_value:.6f}")
    print("Best params:")
    for key, value in result.best_params.items():
        print(f"  {key}: {value}")
    if args.best_params_out is not None:
        print(f"Best params saved to: {args.best_params_out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or tune the DNAzyme DDSM model.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Run the 3-stage DDSM training pipeline.")
    train_parser.add_argument("--best-checkpoint", type=str, required=True, help="Path where the best checkpoint will be saved.")
    train_parser.add_argument("--params-json", type=Path, default=None, help="Optional JSON file with flat params or with a top-level 'best_params' field.")
    train_parser.add_argument("--noise-path", type=str, default=None, help="Optional path to presampled DDSM noise cache.")
    train_parser.add_argument("--sample-count", type=int, default=10, help="How many samples to print after training (0 = disabled).")
    train_parser.set_defaults(handler=run_train)

    tune_parser = subparsers.add_parser("tune", help="Run Optuna search for the 3-stage DDSM pipeline.")
    tune_parser.add_argument("--n-trials", type=int, default=DEFAULT_OPTUNA_CONFIG.n_trials)
    tune_parser.add_argument("--timeout", type=int, default=DEFAULT_OPTUNA_CONFIG.timeout_seconds)
    tune_parser.add_argument("--warmup-steps", type=int, default=DEFAULT_OPTUNA_CONFIG.warmup_steps)
    tune_parser.add_argument("--best-params-out", type=Path, default=None, help="Optional JSON output for best params.")
    tune_parser.set_defaults(handler=run_tune)

    for subparser in (train_parser, tune_parser):
        subparser.add_argument("--device", type=str, default=None, help="Override device: cpu, cuda, or mps.")
        subparser.add_argument("--seed", type=int, default=DEFAULT_DATA_SPLIT_CONFIG.random_state)
        subparser.add_argument("--max-len", type=int, default=DEFAULT_DATA_SPLIT_CONFIG.max_len)
        subparser.add_argument("--val-size", type=float, default=DEFAULT_DATA_SPLIT_CONFIG.val_size)
        subparser.add_argument("--test-size", type=float, default=DEFAULT_DATA_SPLIT_CONFIG.test_size)
        subparser.add_argument("--no-progress", action="store_true")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
