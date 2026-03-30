from __future__ import annotations

import argparse
from pathlib import Path
import sys
import types
from typing import Any

import torch
from tqdm.auto import tqdm

from dnazymes.common import get_device, load_flat_params, set_seed
from dnazymes.common.config import StageConfig, TrainingConfig, TrainingStages
from dnazymes.common.data.datasets import SequenceTokenizer
from dnazymes.common.sampling import sample_sequence
from dnazymes.lstm.config import NOTEBOOK_BEST_PARAMS, LSTMModelConfig, build_lstm_configs_from_flat_params
from dnazymes.lstm.model import LSTMLanguageModel


def _install_legacy_checkpoint_aliases() -> None:
    legacy_package = sys.modules.setdefault("dnazymes_lstm", types.ModuleType("dnazymes_lstm"))

    legacy_config = types.ModuleType("dnazymes_lstm.config")
    legacy_config.LSTMModelConfig = LSTMModelConfig
    legacy_config.StageConfig = StageConfig
    legacy_config.TrainingConfig = TrainingConfig
    legacy_config.TrainingStages = TrainingStages

    legacy_model = types.ModuleType("dnazymes_lstm.model")
    legacy_model.LSTMLanguageModel = LSTMLanguageModel

    sys.modules["dnazymes_lstm.config"] = legacy_config
    sys.modules["dnazymes_lstm.model"] = legacy_model
    legacy_package.config = legacy_config
    legacy_package.model = legacy_model


def _read_checkpoint_payload(checkpoint_path: Path) -> dict[str, Any]:
    _install_legacy_checkpoint_aliases()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        return payload
    raise TypeError(f"Unsupported checkpoint format in {checkpoint_path}.")


def _resolve_model_config(
    checkpoint_payload: dict[str, Any],
    *,
    params_json: Path | None,
) -> LSTMModelConfig:
    if params_json is not None:
        params = load_flat_params(params_json, NOTEBOOK_BEST_PARAMS)
        model_config, _, _ = build_lstm_configs_from_flat_params(params)
        return model_config

    raw_model_config = checkpoint_payload.get("model_config")
    if isinstance(raw_model_config, dict):
        return LSTMModelConfig(
            emb_dim=int(raw_model_config["emb_dim"]),
            hidden_dim=int(raw_model_config["hidden_dim"]),
            num_layers=int(raw_model_config["num_layers"]),
            dropout=float(raw_model_config["dropout"]),
        )

    params = load_flat_params(None, NOTEBOOK_BEST_PARAMS)
    model_config, _, _ = build_lstm_configs_from_flat_params(params)
    return model_config


def _resolve_state_dict(checkpoint_payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    state_dict = checkpoint_payload.get("model_state_dict")
    if isinstance(state_dict, dict):
        return state_dict
    if all(isinstance(key, str) for key in checkpoint_payload.keys()):
        return checkpoint_payload
    raise KeyError("Could not find 'model_state_dict' in checkpoint payload.")


def generate_sequences(args: argparse.Namespace) -> None:
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = args.device or get_device()
    set_seed(args.seed)

    checkpoint_payload = _read_checkpoint_payload(checkpoint_path)
    model_config = _resolve_model_config(checkpoint_payload, params_json=args.params_json)
    state_dict = _resolve_state_dict(checkpoint_payload)

    tokenizer = SequenceTokenizer()
    model = LSTMLanguageModel(tokenizer.vocab_size, model_config).to(device)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=True)
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            f"Checkpoint keys mismatch. Missing: {missing_keys}; Unexpected: {unexpected_keys}"
        )
    model.eval()

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    if args.params_json is not None:
        print(f"Params JSON: {args.params_json}")
    print(
        "Model config: "
        f"emb_dim={model_config.emb_dim}, hidden_dim={model_config.hidden_dim}, "
        f"num_layers={model_config.num_layers}, dropout={model_config.dropout}"
    )
    print(f"Generating {args.num_sequences} sequences -> {output_path}")

    buffer: list[str] = []
    with output_path.open("w", encoding="utf-8") as handle:
        iterator = range(args.num_sequences)
        progress = tqdm(iterator, total=args.num_sequences, disable=args.no_progress)
        for index in progress:
            sequence = sample_sequence(
                model,
                tokenizer,
                device=device,
                max_len=args.max_len,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            buffer.append(sequence)

            if args.print_samples > 0 and index < args.print_samples:
                print(f"sample_{index + 1}: {sequence} | len={len(sequence)}")

            if len(buffer) >= args.flush_every:
                handle.write("\n".join(buffer) + "\n")
                handle.flush()
                buffer.clear()

        if buffer:
            handle.write("\n".join(buffer) + "\n")
            handle.flush()

    print(f"Saved {args.num_sequences} sequences to: {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate sequences with a trained DNAzyme LSTM checkpoint.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the trained LSTM checkpoint (.pt).",
    )
    parser.add_argument(
        "--params-json",
        type=Path,
        default=None,
        help="Optional JSON file with flat params or top-level 'best_params'. If omitted, model_config is read from the checkpoint when available.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output text file where generated sequences will be saved, one per line.",
    )
    parser.add_argument(
        "--num-sequences",
        type=int,
        default=1000,
        help="How many sequences to generate.",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=125,
        help="Maximum number of generated tokens before stopping.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Top-k sampling cutoff. Use 0 to disable top-k.",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=1000,
        help="Write buffered sequences to disk every N samples.",
    )
    parser.add_argument(
        "--print-samples",
        type=int,
        default=0,
        help="Print the first N generated sequences to stdout.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device: cpu, cuda, or mps.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for sampling.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bar.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.num_sequences <= 0:
        raise ValueError("--num-sequences must be positive.")
    if args.flush_every <= 0:
        raise ValueError("--flush-every must be positive.")
    if args.top_k is not None and args.top_k <= 0:
        args.top_k = None
    generate_sequences(args)


if __name__ == "__main__":
    main()
