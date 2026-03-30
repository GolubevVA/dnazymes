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
from dnazymes.common.data.datasets import SequenceTokenizer, load_experiment_sequences
from dnazymes.discrete_flow_matching.config import DEFAULT_PARAMS, build_configs_from_flat_params
from dnazymes.discrete_flow_matching.data import build_experiment_loaders
from dnazymes.discrete_flow_matching.model import build_denoiser
from dnazymes.discrete_flow_matching.optuna_search import run_optuna_search
from dnazymes.discrete_flow_matching.training import run_training_pipeline


def run_train(args: argparse.Namespace) -> None:
    root = project_root()
    data_paths = default_data_paths(root)
    split_config = build_split_config_from_args(args)
    device = args.device or get_device()
    set_seed(args.seed)

    params = load_flat_params(args.params_json, DEFAULT_PARAMS)
    if args.denoiser is not None:
        params["denoiser"] = args.denoiser
    if args.source_distribution is not None:
        params["source_distribution"] = args.source_distribution

    model_config, training_config, flow_config, augmentation_config = build_configs_from_flat_params(params)
    tokenizer = SequenceTokenizer()
    sequences = load_experiment_sequences(data_paths, split_config)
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

    checkpoint_path = Path(args.best_checkpoint)
    result = run_training_pipeline(
        model=model,
        training_config=training_config,
        flow_config=flow_config,
        vocabulary_size=bundle.vocabulary_size,
        mask_token_id=bundle.mask_token_id,
        train_loaders=loaders.train_loaders,
        val_loader=loaders.val_loader,
        test_loader=loaders.test_loader,
        device=device,
        checkpoint_path=checkpoint_path,
        model_config=model_config,
        extra_payload={
            "model_family": "discrete_flow_matching",
            "data_paths": {
                "rna_cleaving_sequences": str(data_paths.rna_cleaving_sequences),
                "all_dnazyme_sequences": str(data_paths.all_dnazyme_sequences),
            },
            "data_split_config": asdict(split_config),
            "augmentation_config": augmentation_config,
            "flow_config": asdict(flow_config),
            "flat_params": params,
        },
        show_progress=not args.no_progress,
    )

    print(f"Device: {device}")
    print(f"Denoiser: {model_config.denoiser}")
    print(f"Source distribution: {flow_config.source_distribution}")
    if result.best_overall_stage_name is not None:
        print(
            f"Global best checkpoint: stage={result.best_overall_stage_name}, "
            f"epoch={result.best_overall_epoch}, val_loss={result.best_overall_val_loss:.6f}"
        )
    for stage_result in result.stage_results:
        print(
            f"{stage_result.stage_name}: best_epoch={stage_result.best_epoch}, "
            f"best_val_loss={stage_result.best_val_loss:.6f}"
        )
    if result.train_loss is not None:
        print(f"Train loss: {result.train_loss:.6f}")
    print(f"Final validation loss: {result.final_val_loss:.6f}")
    if result.test_loss is not None:
        print(f"Test loss: {result.test_loss:.6f}")
    print(f"Best checkpoint saved to: {checkpoint_path}")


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
        denoiser=args.denoiser,
        source_distribution=args.source_distribution,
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
    parser = argparse.ArgumentParser(description="Train or tune the DNAzyme discrete flow matching model.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Run the 3-stage discrete flow matching training pipeline.")
    train_parser.add_argument("--best-checkpoint", type=str, required=True, help="Path where the best checkpoint will be saved.")
    train_parser.add_argument(
        "--params-json",
        type=Path,
        default=None,
        help="Optional JSON file with flat params or with a top-level 'best_params' field.",
    )
    train_parser.add_argument("--denoiser", type=str, choices=["cnn", "transformer"], default=None)
    train_parser.add_argument("--source-distribution", type=str, choices=["uniform", "mask"], default=None)
    train_parser.set_defaults(handler=run_train)

    tune_parser = subparsers.add_parser("tune", help="Run Optuna search for the 3-stage discrete flow matching pipeline.")
    tune_parser.add_argument("--n-trials", type=int, default=DEFAULT_OPTUNA_CONFIG.n_trials)
    tune_parser.add_argument("--timeout", type=int, default=DEFAULT_OPTUNA_CONFIG.timeout_seconds)
    tune_parser.add_argument("--warmup-steps", type=int, default=DEFAULT_OPTUNA_CONFIG.warmup_steps)
    tune_parser.add_argument("--best-params-out", type=Path, default=None, help="Optional JSON output for best params.")
    tune_parser.add_argument("--denoiser", type=str, choices=["cnn", "transformer"], default="cnn")
    tune_parser.add_argument("--source-distribution", type=str, choices=["uniform", "mask"], default="uniform")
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
