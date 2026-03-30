from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset

from dnazymes.common.config import TrainingStages
from dnazymes.common.data.datasets import ExperimentSequences, SequenceTokenizer, normalize_sequence


class FlowMatchingSequenceDataset(Dataset[torch.Tensor]):
    def __init__(
        self,
        sequences: Sequence[str],
        tokenizer: SequenceTokenizer,
        *,
        max_len: int,
        augment_fn: Callable[[str], str] | None = None,
    ):
        self.sequences = list(sequences)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.augment_fn = augment_fn

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> torch.Tensor:
        sequence = self.sequences[index]
        if self.augment_fn is not None:
            augmented = self.augment_fn(sequence)
            normalized = normalize_sequence(augmented, replace_u_with_t=True)
            if normalized is not None:
                sequence = normalized
        token_ids = self.tokenizer.encode(sequence)
        if len(token_ids) < self.max_len:
            token_ids = token_ids + [self.tokenizer.pad_token_id] * (self.max_len - len(token_ids))
        else:
            token_ids = token_ids[: self.max_len]
            token_ids[-1] = self.tokenizer.eos_token_id
        return torch.tensor(token_ids, dtype=torch.long)


@dataclass(frozen=True)
class DiscreteFlowMatchingLoaders:
    train_loaders: dict[TrainingStages, DataLoader]
    val_loader: DataLoader
    test_loader: DataLoader


def _collate_batch(batch: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.stack(tuple(batch), dim=0)


def build_dataloader(
    sequences: Sequence[str],
    tokenizer: SequenceTokenizer,
    *,
    max_len: int,
    batch_size: int,
    shuffle: bool,
    augment_fn: Callable[[str], str] | None = None,
) -> DataLoader:
    dataset = FlowMatchingSequenceDataset(
        sequences=sequences,
        tokenizer=tokenizer,
        max_len=max_len,
        augment_fn=augment_fn,
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=_collate_batch)


def build_experiment_loaders(
    sequences: ExperimentSequences,
    tokenizer: SequenceTokenizer,
    *,
    max_len: int,
    batch_size: int,
    augment_fn: Callable[[str], str] | None = None,
) -> DiscreteFlowMatchingLoaders:
    train_loaders = {
        TrainingStages.ALL_DNAZYMES_PRETRAIN: build_dataloader(
            sequences.all_dnazyme_sequences,
            tokenizer,
            max_len=max_len,
            batch_size=batch_size,
            shuffle=True,
            augment_fn=augment_fn,
        ),
        TrainingStages.RNA_CLEAVING_DNAZYMES_AUG: build_dataloader(
            sequences.rna_train_sequences,
            tokenizer,
            max_len=max_len,
            batch_size=batch_size,
            shuffle=True,
            augment_fn=augment_fn,
        ),
        TrainingStages.FINE_TUNING: build_dataloader(
            sequences.rna_train_sequences,
            tokenizer,
            max_len=max_len,
            batch_size=batch_size,
            shuffle=True,
            augment_fn=None,
        ),
    }
    val_loader = build_dataloader(
        sequences.rna_val_sequences,
        tokenizer,
        max_len=max_len,
        batch_size=batch_size,
        shuffle=False,
        augment_fn=None,
    )
    test_loader = build_dataloader(
        sequences.rna_test_sequences,
        tokenizer,
        max_len=max_len,
        batch_size=batch_size,
        shuffle=False,
        augment_fn=None,
    )
    return DiscreteFlowMatchingLoaders(train_loaders=train_loaders, val_loader=val_loader, test_loader=test_loader)
