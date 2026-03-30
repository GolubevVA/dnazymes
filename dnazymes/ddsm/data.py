from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset

from dnazymes.common.config import TrainingStages
from dnazymes.common.data.datasets import ExperimentSequences, normalize_sequence

EOS_TOKEN = "[EOS]"
PAD_TOKEN = "[PAD]"
DDSM_VOCAB = ("A", "C", "G", "T", EOS_TOKEN, PAD_TOKEN)
TOKEN_TO_INDEX = {token: index for index, token in enumerate(DDSM_VOCAB)}


def encode_sequence_onehot(sequence: str, *, max_len: int) -> torch.Tensor:
    normalized = normalize_sequence(sequence, replace_u_with_t=True)
    if normalized is None:
        normalized = ""
    usable = list(normalized[: max(0, max_len - 1)])
    tokens = usable + [EOS_TOKEN]
    if len(tokens) < max_len:
        tokens.extend([PAD_TOKEN] * (max_len - len(tokens)))
    else:
        tokens = tokens[:max_len]
        tokens[-1] = EOS_TOKEN if tokens[-1] != PAD_TOKEN else tokens[-1]
    indices = torch.tensor([TOKEN_TO_INDEX[token] for token in tokens], dtype=torch.long)
    return torch.nn.functional.one_hot(indices, num_classes=len(DDSM_VOCAB)).to(torch.float32)


class DDSMSequenceDataset(Dataset[torch.Tensor]):
    def __init__(
        self,
        sequences: Sequence[str],
        *,
        max_len: int,
        augment_fn: Callable[[str], str] | None = None,
    ):
        self.sequences = list(sequences)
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
        return encode_sequence_onehot(sequence, max_len=self.max_len)


@dataclass(frozen=True)
class DDSMExperimentLoaders:
    train_loaders: dict[TrainingStages, DataLoader]
    val_loader: DataLoader
    test_loader: DataLoader


def _collate_ddsm_batch(batch: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.stack(tuple(batch), dim=0)


def build_ddsm_dataloader(
    sequences: Sequence[str],
    *,
    max_len: int,
    batch_size: int,
    shuffle: bool,
    augment_fn: Callable[[str], str] | None = None,
) -> DataLoader:
    dataset = DDSMSequenceDataset(sequences, max_len=max_len, augment_fn=augment_fn)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=_collate_ddsm_batch)


def build_ddsm_experiment_loaders(
    sequences: ExperimentSequences,
    *,
    max_len: int,
    batch_size: int,
    augment_fn: Callable[[str], str] | None = None,
) -> DDSMExperimentLoaders:
    train_loaders = {
        TrainingStages.ALL_DNAZYMES_PRETRAIN: build_ddsm_dataloader(
            sequences.all_dnazyme_sequences,
            max_len=max_len,
            batch_size=batch_size,
            shuffle=True,
            augment_fn=augment_fn,
        ),
        TrainingStages.RNA_CLEAVING_DNAZYMES_AUG: build_ddsm_dataloader(
            sequences.rna_train_sequences,
            max_len=max_len,
            batch_size=batch_size,
            shuffle=True,
            augment_fn=augment_fn,
        ),
        TrainingStages.FINE_TUNING: build_ddsm_dataloader(
            sequences.rna_train_sequences,
            max_len=max_len,
            batch_size=batch_size,
            shuffle=True,
            augment_fn=None,
        ),
    }
    val_loader = build_ddsm_dataloader(
        sequences.rna_val_sequences,
        max_len=max_len,
        batch_size=batch_size,
        shuffle=False,
        augment_fn=None,
    )
    test_loader = build_ddsm_dataloader(
        sequences.rna_test_sequences,
        max_len=max_len,
        batch_size=batch_size,
        shuffle=False,
        augment_fn=None,
    )
    return DDSMExperimentLoaders(train_loaders=train_loaders, val_loader=val_loader, test_loader=test_loader)
