from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

from dnazymes.common import DEFAULT_OPTUNA_CONFIG, get_device, load_flat_params, project_root, set_seed
from ions_classifier.config import (
    DEFAULT_IONS_DATA_PATHS,
    DEFAULT_IONS_PARAMS,
    DEFAULT_IONS_SPLIT_CONFIG,
    DEFAULT_IONS_TRAINING_CONFIG,
    build_embedding_config_from_args,
    build_ions_configs_from_flat_params,
    build_ions_split_config_from_args,
    build_optuna_config_from_args,
)
from ions_classifier.data import load_prepared_ions_dataset, split_prepared_ions_dataset
from ions_classifier.embeddings import HyenaDNAEmbedder
from ions_classifier.optuna_search import run_optuna_search
from ions_classifier.training import run_ions_classifier_pipeline


def _resolve_data_paths(args: argparse.Namespace):
    root = project_root()
    return type(DEFAULT_IONS_DATA_PATHS)(
        sequencecraft_csv=args.sequencecraft_csv or (root / DEFAULT_IONS_DATA_PATHS.sequencecraft_csv.relative_to(root)),
        dnamoredb_csv=args.dnamoredb_csv or (root / DEFAULT_IONS_DATA_PATHS.dnamoredb_csv.relative_to(root)),
    )


def _print_split_context(prepared, split) -> None:
    print("Classes:", ", ".join(prepared.classes))
    print("Selected ions:", ", ".join(prepared.selected_ions))
    if prepared.other_ions and prepared.split_config.include_other_class:
        print("Collapsed into OTHER:", ", ".join(prepared.other_ions))
    if split.warnings:
        print("Split warnings:")
        for warning in split.warnings:
            print(f"  - {warning}")
    print("Split summary:")
    print(split.split_summary.to_string(index=False))


def run_train(args: argparse.Namespace) -> None:
    data_paths = _resolve_data_paths(args)
    split_config = build_ions_split_config_from_args(args)
    embedding_config = build_embedding_config_from_args(args)
    device = args.device or get_device()
    set_seed(args.seed)

    params = load_flat_params(args.params_json, DEFAULT_IONS_PARAMS)
    model_config, training_config, augmentation_config = build_ions_configs_from_flat_params(params)
    prepared = load_prepared_ions_dataset(data_paths, split_config)
    split = split_prepared_ions_dataset(prepared)
    _print_split_context(prepared, split)

    embedder = HyenaDNAEmbedder(embedding_config, device=device)
    checkpoint_path = Path(args.best_checkpoint)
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
        checkpoint_path=checkpoint_path,
        extra_payload={
            "data_paths": {
                "sequencecraft_csv": str(data_paths.sequencecraft_csv),
                "dnamoredb_csv": str(data_paths.dnamoredb_csv),
            },
            "split_config": asdict(split_config),
            "embedding_config": asdict(embedding_config),
            "flat_params": params,
            "classes": prepared.classes,
            "selected_ions": prepared.selected_ions,
            "other_ions": prepared.other_ions,
        },
        show_progress=not args.no_progress,
    )

    print(f"Device: {device}")
    print("Stage results:")
    for stage_result in result.stage_results:
        print(
            f"  {stage_result['stage_name']}: best_epoch={stage_result['best_epoch']}, "
            f"best_val_loss={stage_result['best_val_loss']:.6f}, lr={stage_result['learning_rate']:.6g}"
        )
    print(f"Best epoch: {result.best_epoch}")
    print(f"Best validation loss: {result.best_val_loss:.6f}")
    print("Summary table:")
    print(result.summary_table.to_string(index=False))
    print("Thresholds table:")
    print(result.thresholds_table.to_string(index=False))
    print("Per-class test table:")
    print(result.per_class_test_table.to_string(index=False))
    print("Empty-label test metrics:")
    for key, value in result.empty_test_metrics.items():
        print(f"  {key}: {value}")
    print(f"Checkpoint saved to: {checkpoint_path}")


def run_tune(args: argparse.Namespace) -> None:
    data_paths = _resolve_data_paths(args)
    split_config = build_ions_split_config_from_args(args)
    embedding_config = build_embedding_config_from_args(args)
    device = args.device or get_device()
    set_seed(args.seed)

    result, split_summary, leaderboard = run_optuna_search(
        data_paths=data_paths,
        split_config=split_config,
        embedding_config=embedding_config,
        device=device,
        optuna_config=build_optuna_config_from_args(args),
        seed=args.seed,
        best_params_output=args.best_params_out,
        show_progress=not args.no_progress,
    )

    print(f"Best validation micro-F1: {result.best_value:.6f}")
    print("Split summary:")
    print(split_summary.to_string(index=False))
    print("Top trials:")
    print(leaderboard.head(10).to_string(index=False))
    print("Best params:")
    for key, value in result.best_params.items():
        print(f"  {key}: {value}")
    if args.best_params_out is not None:
        print(f"Best params saved to: {args.best_params_out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train or tune the DNAzyme ions MLP classifier on frozen Hyena embeddings.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Run MLP ions classifier training.")
    train_parser.add_argument("--best-checkpoint", type=str, required=True, help="Path where the best checkpoint will be saved.")
    train_parser.add_argument("--params-json", type=Path, default=None, help="Optional JSON file with flat params or a top-level 'best_params' field.")
    train_parser.set_defaults(handler=run_train)

    tune_parser = subparsers.add_parser("tune", help="Run Optuna search for the MLP ions classifier.")
    tune_parser.add_argument("--n-trials", type=int, default=DEFAULT_OPTUNA_CONFIG.n_trials)
    tune_parser.add_argument("--timeout", type=int, default=DEFAULT_OPTUNA_CONFIG.timeout_seconds)
    tune_parser.add_argument("--warmup-steps", type=int, default=DEFAULT_OPTUNA_CONFIG.warmup_steps)
    tune_parser.add_argument("--best-params-out", type=Path, default=None, help="Optional JSON output for best params.")
    tune_parser.set_defaults(handler=run_tune)

    for subparser in (train_parser, tune_parser):
        subparser.add_argument("--device", type=str, default=None, help="Override device: cpu, cuda, or mps.")
        subparser.add_argument("--seed", type=int, default=DEFAULT_IONS_SPLIT_CONFIG.random_state)
        subparser.add_argument("--max-len", type=int, default=DEFAULT_IONS_SPLIT_CONFIG.max_len)
        subparser.add_argument("--val-size", type=float, default=DEFAULT_IONS_SPLIT_CONFIG.val_size)
        subparser.add_argument("--test-size", type=float, default=DEFAULT_IONS_SPLIT_CONFIG.test_size)
        subparser.add_argument("--min-val-per-class", type=int, default=DEFAULT_IONS_SPLIT_CONFIG.min_val_per_class)
        subparser.add_argument("--min-test-per-class", type=int, default=DEFAULT_IONS_SPLIT_CONFIG.min_test_per_class)
        subparser.add_argument("--top-k-ions", type=int, default=DEFAULT_IONS_SPLIT_CONFIG.top_k_ions)
        subparser.add_argument("--target-ions", nargs="*", default=None, help="Explicit list of ion labels to predict. Others can be merged into OTHER.")
        subparser.add_argument("--min-ion-count", type=int, default=DEFAULT_IONS_SPLIT_CONFIG.min_ion_count)
        subparser.add_argument("--other-label", type=str, default=DEFAULT_IONS_SPLIT_CONFIG.other_label)
        subparser.add_argument("--disable-other-class", action="store_true", help="Do not collapse non-selected ions into OTHER.")
        subparser.add_argument("--embedding-checkpoint", type=str, default="LongSafari/hyenadna-tiny-1k-seqlen-hf")
        subparser.add_argument("--embedding-batch-size", type=int, default=64)
        subparser.add_argument("--sequencecraft-csv", type=Path, default=None)
        subparser.add_argument("--dnamoredb-csv", type=Path, default=None)
        subparser.add_argument("--no-progress", action="store_true")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
