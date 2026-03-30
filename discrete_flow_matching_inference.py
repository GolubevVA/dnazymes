from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver
from flow_matching.utils.model_wrapper import ModelWrapper
from tqdm.auto import tqdm

from dnazymes.common import get_device, load_flat_params, set_seed
from dnazymes.common.config import DEFAULT_MAX_LEN
from dnazymes.common.data.datasets import SequenceTokenizer
from dnazymes.discrete_flow_matching.config import (
    DEFAULT_PARAMS,
    DiscreteFlowMatchingFlowConfig,
    DiscreteFlowMatchingModelConfig,
    build_configs_from_flat_params,
)
from dnazymes.discrete_flow_matching.model import build_denoiser


class SamplingProbabilityWrapper(ModelWrapper):
    def __init__(
        self,
        model: torch.nn.Module,
        *,
        temperature: float = 1.0,
        top_k: int | None = None,
    ):
        super().__init__(model)
        self.temperature = max(1e-6, float(temperature))
        self.top_k = top_k if top_k is None or top_k > 0 else None

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras) -> torch.Tensor:
        logits = self.model(x=x, t=t, **extras) / self.temperature
        if self.top_k is not None:
            k = min(self.top_k, logits.size(-1))
            top_values, top_indices = torch.topk(logits, k=k, dim=-1)
            filtered = torch.full_like(logits, float("-inf"))
            logits = filtered.scatter(-1, top_indices, top_values)
        return torch.softmax(logits, dim=-1)


def _read_checkpoint_payload(checkpoint_path: Path) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        return payload
    raise TypeError(f"Unsupported checkpoint format in {checkpoint_path}.")


def _resolve_model_and_flow_config(
    checkpoint_payload: dict[str, Any],
    *,
    params_json: Path | None,
) -> tuple[DiscreteFlowMatchingModelConfig, DiscreteFlowMatchingFlowConfig, int, float, int | None]:
    if params_json is not None:
        params = load_flat_params(params_json, DEFAULT_PARAMS)
        model_config, training_config, flow_config, _ = build_configs_from_flat_params(params)
        return (
            model_config,
            flow_config,
            int(training_config.sample_max_len),
            float(training_config.sample_temperature),
            training_config.sample_top_k,
        )

    raw_model_config = checkpoint_payload.get("model_config")
    raw_flow_config = checkpoint_payload.get("flow_config")
    raw_training_config = checkpoint_payload.get("training_config")
    if isinstance(raw_model_config, dict) and isinstance(raw_flow_config, dict):
        model_config = DiscreteFlowMatchingModelConfig(
            denoiser=str(raw_model_config.get("denoiser", DEFAULT_PARAMS["denoiser"])),
            dropout=float(raw_model_config.get("dropout", DEFAULT_PARAMS["dropout"])),
            cnn_hidden_dim=int(raw_model_config.get("cnn_hidden_dim", DEFAULT_PARAMS["cnn_hidden_dim"])),
            cnn_num_stacks=int(raw_model_config.get("cnn_num_stacks", DEFAULT_PARAMS["cnn_num_stacks"])),
            cnn_kernel_size=int(raw_model_config.get("cnn_kernel_size", DEFAULT_PARAMS["cnn_kernel_size"])),
            cnn_dilation_growth=int(
                raw_model_config.get("cnn_dilation_growth", DEFAULT_PARAMS["cnn_dilation_growth"])
            ),
            cnn_max_dilation=int(raw_model_config.get("cnn_max_dilation", DEFAULT_PARAMS["cnn_max_dilation"])),
            cnn_stochastic_depth_prob=float(
                raw_model_config.get("cnn_stochastic_depth_prob", DEFAULT_PARAMS["cnn_stochastic_depth_prob"])
            ),
            cnn_time_embed_scale=float(
                raw_model_config.get("cnn_time_embed_scale", DEFAULT_PARAMS["cnn_time_embed_scale"])
            ),
            transformer_hidden_size=int(
                raw_model_config.get("transformer_hidden_size", DEFAULT_PARAMS["transformer_hidden_size"])
            ),
            transformer_cond_dim=int(
                raw_model_config.get("transformer_cond_dim", DEFAULT_PARAMS["transformer_cond_dim"])
            ),
            transformer_n_heads=int(raw_model_config.get("transformer_n_heads", DEFAULT_PARAMS["transformer_n_heads"])),
            transformer_n_blocks=int(
                raw_model_config.get("transformer_n_blocks", DEFAULT_PARAMS["transformer_n_blocks"])
            ),
        )
        flow_config = DiscreteFlowMatchingFlowConfig(
            source_distribution=str(raw_flow_config.get("source_distribution", DEFAULT_PARAMS["source_distribution"])),
            epsilon=float(raw_flow_config.get("epsilon", DEFAULT_PARAMS["epsilon"])),
            warmup_steps=int(raw_flow_config.get("warmup_steps", DEFAULT_PARAMS["warmup_steps"])),
            scheduler_power=int(raw_flow_config.get("scheduler_power", DEFAULT_PARAMS["scheduler_power"])),
        )
        if isinstance(raw_training_config, dict):
            sample_max_len = int(raw_training_config.get("sample_max_len", DEFAULT_MAX_LEN))
            sample_temperature = float(raw_training_config.get("sample_temperature", 1.0))
            sample_top_k_raw = raw_training_config.get("sample_top_k", 10)
            sample_top_k = None if sample_top_k_raw is None else int(sample_top_k_raw)
        else:
            sample_max_len = DEFAULT_MAX_LEN
            sample_temperature = 1.0
            sample_top_k = 10
        return model_config, flow_config, sample_max_len, sample_temperature, sample_top_k

    params = load_flat_params(None, DEFAULT_PARAMS)
    model_config, training_config, flow_config, _ = build_configs_from_flat_params(params)
    return (
        model_config,
        flow_config,
        int(training_config.sample_max_len),
        float(training_config.sample_temperature),
        training_config.sample_top_k,
    )


def _resolve_state_dict(checkpoint_payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    state_dict = checkpoint_payload.get("model_state_dict")
    if isinstance(state_dict, dict):
        return state_dict
    if all(isinstance(key, str) for key in checkpoint_payload.keys()):
        return checkpoint_payload
    raise KeyError("Could not find 'model_state_dict' in checkpoint payload.")


def _build_source_tokens(
    *,
    batch_size: int,
    sample_len: int,
    vocabulary_size: int,
    source_distribution: str,
    mask_token_id: int | None,
    bos_token_id: int,
    device: str,
) -> torch.Tensor:
    if source_distribution == "uniform":
        x_init = torch.randint(low=0, high=vocabulary_size, size=(batch_size, sample_len), device=device)
    elif source_distribution == "mask":
        if mask_token_id is None:
            raise ValueError("mask_token_id must be provided for mask source distribution")
        x_init = torch.full((batch_size, sample_len), fill_value=mask_token_id, dtype=torch.long, device=device)
    else:
        raise ValueError(f"Unsupported source_distribution: {source_distribution}")
    x_init[:, 0] = bos_token_id
    return x_init


def _decode_sample(tokenizer: SequenceTokenizer, token_ids: list[int], *, mask_token_id: int | None) -> str:
    start_index = 0
    if tokenizer.bos_token_id in token_ids:
        start_index = token_ids.index(tokenizer.bos_token_id) + 1

    decoded_token_ids: list[int] = []
    for token_id in token_ids[start_index:]:
        if token_id in (tokenizer.eos_token_id, tokenizer.pad_token_id):
            break
        if mask_token_id is not None and token_id == mask_token_id:
            continue
        if token_id in tokenizer.vocabulary.stoi.values():
            decoded_token_ids.append(token_id)
    return tokenizer.decode(decoded_token_ids)


def generate_sequences(args: argparse.Namespace) -> None:
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    device = args.device or get_device()
    set_seed(args.seed)

    checkpoint_payload = _read_checkpoint_payload(checkpoint_path)
    model_config, flow_config, default_max_len, default_temperature, default_top_k = _resolve_model_and_flow_config(
        checkpoint_payload,
        params_json=args.params_json,
    )
    state_dict = _resolve_state_dict(checkpoint_payload)

    max_len = args.max_len if args.max_len is not None else default_max_len
    temperature = args.temperature if args.temperature is not None else default_temperature
    top_k = args.top_k if args.top_k is not None else default_top_k
    if top_k is not None and top_k <= 0:
        top_k = None

    tokenizer = SequenceTokenizer()
    bundle = build_denoiser(base_vocab_size=tokenizer.vocab_size, model_config=model_config, flow_config=flow_config)
    model = bundle.model.to(device)
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=True)
    if missing_keys or unexpected_keys:
        raise RuntimeError(
            f"Checkpoint keys mismatch. Missing: {missing_keys}; Unexpected: {unexpected_keys}"
        )
    model.eval()

    probability_wrapper = SamplingProbabilityWrapper(model, temperature=temperature, top_k=top_k)
    solver = MixtureDiscreteEulerSolver(
        model=probability_wrapper,
        path=MixtureDiscreteProbPath(scheduler=PolynomialConvexScheduler(n=flow_config.scheduler_power)),
        vocabulary_size=bundle.vocabulary_size,
    )

    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_path}")
    if args.params_json is not None:
        print(f"Params JSON: {args.params_json}")
    print(
        "Model config: "
        f"denoiser={model_config.denoiser}, dropout={model_config.dropout}, "
        f"source_distribution={flow_config.source_distribution}"
    )
    print(
        "Sampling config: "
        f"num_sequences={args.num_sequences}, batch_size={args.batch_size}, max_len={max_len}, "
        f"step_size={args.step_size}, temperature={temperature}, top_k={top_k}"
    )
    print(f"Generating {args.num_sequences} sequences -> {output_path}")

    buffer: list[str] = []
    generated = 0
    with output_path.open("w", encoding="utf-8") as handle:
        progress = tqdm(total=args.num_sequences, disable=args.no_progress)
        while generated < args.num_sequences:
            batch_size = min(args.batch_size, args.num_sequences - generated)
            x_init = _build_source_tokens(
                batch_size=batch_size,
                sample_len=max_len,
                vocabulary_size=bundle.vocabulary_size,
                source_distribution=flow_config.source_distribution,
                mask_token_id=bundle.mask_token_id,
                bos_token_id=tokenizer.bos_token_id,
                device=device,
            )
            sampled = solver.sample(x_init=x_init, step_size=args.step_size)
            sampled[:, 0] = tokenizer.bos_token_id

            for row_index, token_ids in enumerate(sampled.tolist(), start=1):
                sequence = _decode_sample(tokenizer, token_ids, mask_token_id=bundle.mask_token_id)
                buffer.append(sequence)

                absolute_index = generated + row_index - 1
                if args.print_samples > 0 and absolute_index < args.print_samples:
                    print(f"sample_{absolute_index + 1}: {sequence} | len={len(sequence)}")

                if len(buffer) >= args.flush_every:
                    handle.write("\n".join(buffer) + "\n")
                    handle.flush()
                    buffer.clear()

            generated += batch_size
            progress.update(batch_size)
        progress.close()

        if buffer:
            handle.write("\n".join(buffer) + "\n")
            handle.flush()

    print(f"Saved {args.num_sequences} sequences to: {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate sequences with a trained DNAzyme discrete flow matching checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to the trained discrete flow matching checkpoint (.pt).",
    )
    parser.add_argument(
        "--params-json",
        type=Path,
        default=None,
        help=(
            "Optional JSON file with flat params or top-level 'best_params'. If omitted, model_config and "
            "flow_config are read from the checkpoint when available."
        ),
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
        "--batch-size",
        type=int,
        default=64,
        help="How many sequences to sample per solver call.",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=None,
        help="Sample length used by the discrete flow solver. Defaults to checkpoint sample_max_len when available.",
    )
    parser.add_argument(
        "--step-size",
        type=float,
        default=0.01,
        help="Euler solver step size in continuous time.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature applied to denoiser logits before solver sampling.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Optional top-k filtering for denoiser logits. Use 0 to disable top-k.",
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
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive.")
    if args.flush_every <= 0:
        raise ValueError("--flush-every must be positive.")
    if args.max_len is not None and args.max_len <= 0:
        raise ValueError("--max-len must be positive when provided.")
    if args.step_size <= 0:
        raise ValueError("--step-size must be positive.")
    if args.temperature is not None and args.temperature <= 0:
        raise ValueError("--temperature must be positive when provided.")
    generate_sequences(args)


if __name__ == "__main__":
    main()
