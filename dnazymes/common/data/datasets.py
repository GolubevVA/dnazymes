from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from ..config import DNA_ALPHABET, DEFAULT_VOCAB, DataPaths, DataSplitConfig, TrainingStages, Vocabulary


def normalize_sequence(sequence: str, *, replace_u_with_t: bool = False) -> str | None:
    normalized = str(sequence).upper().strip()
    if replace_u_with_t:
        normalized = normalized.replace("U", "T")
    if not normalized:
        return None
    if any(ch not in DNA_ALPHABET for ch in normalized):
        return None
    return normalized


def read_sequences(
    path,
    *,
    deduplicate: bool = True,
    replace_u_with_t: bool = False,
) -> list[str]:
    sequences = [
        normalized
        for line in path.read_text().splitlines()
        if (normalized := normalize_sequence(line, replace_u_with_t=replace_u_with_t)) is not None
    ]
    return sorted(set(sequences)) if deduplicate else sequences


class SequenceTokenizer:
    def __init__(self, vocabulary: Vocabulary = DEFAULT_VOCAB):
        self.vocabulary = vocabulary

    @property
    def pad_token_id(self) -> int:
        return self.vocabulary.pad_token_id

    @property
    def bos_token_id(self) -> int:
        return self.vocabulary.bos_token_id

    @property
    def eos_token_id(self) -> int:
        return self.vocabulary.eos_token_id

    @property
    def vocab_size(self) -> int:
        return self.vocabulary.vocab_size

    def encode(self, sequence: str) -> list[int]:
        normalized = normalize_sequence(sequence, replace_u_with_t=True)
        if normalized is None:
            normalized = ""
        return [self.bos_token_id] + [self.vocabulary.stoi[ch] for ch in normalized] + [self.eos_token_id]

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(
            self.vocabulary.itos.get(int(token_id), "")
            for token_id in token_ids
            if int(token_id) not in (self.pad_token_id, self.bos_token_id, self.eos_token_id)
        )


@dataclass(frozen=True)
class ExperimentSequences:
    all_dnazyme_sequences: list[str]
    rna_train_sequences: list[str]
    rna_val_sequences: list[str]
    rna_test_sequences: list[str]


@dataclass(frozen=True)
class ExperimentLoaders:
    train_loaders: dict[TrainingStages, DataLoader]
    val_loader: DataLoader
    test_loader: DataLoader


class SequenceLanguageModelingDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        sequences: Sequence[str],
        tokenizer: SequenceTokenizer,
        max_len: int,
        augment_fn: Callable[[str], str] | None = None,
    ):
        self.sequences = list(sequences)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.augment_fn = augment_fn

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sequence = self.sequences[index]
        if self.augment_fn is not None:
            augmented = self.augment_fn(sequence)
            normalized = normalize_sequence(augmented, replace_u_with_t=True)
            if normalized is not None:
                sequence = normalized
        token_ids = self.tokenizer.encode(sequence)[: self.max_len]
        x = torch.tensor(token_ids[:-1], dtype=torch.long)
        y = torch.tensor(token_ids[1:], dtype=torch.long)
        return x, y


def collate_language_model_batch(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor]],
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = zip(*batch)
    max_time = max(x.size(0) for x in xs)
    x_batch = torch.full((len(xs), max_time), pad_token_id, dtype=torch.long)
    y_batch = torch.full((len(xs), max_time), pad_token_id, dtype=torch.long)
    for row_index, (x, y) in enumerate(zip(xs, ys, strict=True)):
        x_batch[row_index, : x.size(0)] = x
        y_batch[row_index, : y.size(0)] = y
    return x_batch, y_batch


def build_lm_dataloader(
    sequences: Sequence[str],
    tokenizer: SequenceTokenizer,
    *,
    max_len: int,
    batch_size: int,
    shuffle: bool,
    augment_fn: Callable[[str], str] | None = None,
) -> DataLoader:
    dataset = SequenceLanguageModelingDataset(
        sequences=sequences,
        tokenizer=tokenizer,
        max_len=max_len,
        augment_fn=augment_fn,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate_language_model_batch(batch, tokenizer.pad_token_id),
    )


def _split_sequences(sequences: Sequence[str], split_config: DataSplitConfig) -> tuple[list[str], list[str], list[str]]:
    holdout_size = split_config.val_size + split_config.test_size
    train_sequences, holdout_sequences = train_test_split(
        list(sequences),
        test_size=holdout_size,
        random_state=split_config.random_state,
    )
    test_fraction_within_holdout = split_config.test_size / holdout_size
    val_sequences, test_sequences = train_test_split(
        holdout_sequences,
        test_size=test_fraction_within_holdout,
        random_state=split_config.random_state,
    )
    return train_sequences, val_sequences, test_sequences


def load_experiment_sequences(data_paths: DataPaths, split_config: DataSplitConfig) -> ExperimentSequences:
    rna_sequences = read_sequences(data_paths.rna_cleaving_sequences, deduplicate=True, replace_u_with_t=False)
    all_dnazyme_sequences = read_sequences(data_paths.all_dnazyme_sequences, deduplicate=True, replace_u_with_t=False)
    rna_train_sequences, rna_val_sequences, rna_test_sequences = _split_sequences(rna_sequences, split_config)
    excluded_sequences = set(rna_val_sequences) | set(rna_test_sequences)
    filtered_all_dnazyme_sequences = [sequence for sequence in all_dnazyme_sequences if sequence not in excluded_sequences]
    return ExperimentSequences(
        all_dnazyme_sequences=filtered_all_dnazyme_sequences,
        rna_train_sequences=rna_train_sequences,
        rna_val_sequences=rna_val_sequences,
        rna_test_sequences=rna_test_sequences,
    )


def build_default_experiment_loaders(
    sequences: ExperimentSequences,
    tokenizer: SequenceTokenizer,
    *,
    max_len: int,
    batch_size: int,
    augment_fn: Callable[[str], str] | None = None,
) -> ExperimentLoaders:
    train_loaders = {
        TrainingStages.ALL_DNAZYMES_PRETRAIN: build_lm_dataloader(
            sequences.all_dnazyme_sequences,
            tokenizer,
            max_len=max_len,
            batch_size=batch_size,
            shuffle=True,
            augment_fn=augment_fn,
        ),
        TrainingStages.RNA_CLEAVING_DNAZYMES_AUG: build_lm_dataloader(
            sequences.rna_train_sequences,
            tokenizer,
            max_len=max_len,
            batch_size=batch_size,
            shuffle=True,
            augment_fn=augment_fn,
        ),
        TrainingStages.FINE_TUNING: build_lm_dataloader(
            sequences.rna_train_sequences,
            tokenizer,
            max_len=max_len,
            batch_size=batch_size,
            shuffle=True,
            augment_fn=None,
        ),
    }
    val_loader = build_lm_dataloader(
        sequences.rna_val_sequences,
        tokenizer,
        max_len=max_len,
        batch_size=batch_size,
        shuffle=False,
        augment_fn=None,
    )
    test_loader = build_lm_dataloader(
        sequences.rna_test_sequences,
        tokenizer,
        max_len=max_len,
        batch_size=batch_size,
        shuffle=False,
        augment_fn=None,
    )
    return ExperimentLoaders(train_loaders=train_loaders, val_loader=val_loader, test_loader=test_loader)
