from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from .config import DNA_ALPHABET

_BASE_TO_INDEX = {"A": 0, "C": 1, "G": 2, "T": 3}
_INDEX_TO_BASE = "ACGT"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_onehot(sequence: str) -> torch.Tensor:
    indices = torch.tensor([_BASE_TO_INDEX[ch] for ch in sequence], dtype=torch.long)
    onehot = torch.nn.functional.one_hot(indices, num_classes=4).to(torch.float32)
    return onehot.transpose(0, 1).contiguous().unsqueeze(0)


def from_onehot(x: torch.Tensor) -> str:
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.shape[1] != 4 and x.shape[-1] == 4:
        x = x.transpose(1, 2).contiguous()
    indices = x.argmax(dim=1).squeeze(0).detach().cpu().tolist()
    return "".join(_INDEX_TO_BASE[index] for index in indices)


def _can_apply_aug(augmentation: Any, length: int) -> bool:
    if length <= 0:
        return False

    augmentation_name = augmentation.__class__.__name__

    if augmentation_name == "RandomMutation":
        mutate_frac = float(getattr(augmentation, "mutate_frac", 0.0))
        return int(length * mutate_frac) > 0

    if augmentation_name == "RandomInversion":
        invert_min = int(getattr(augmentation, "invert_min", 0))
        invert_max = int(getattr(augmentation, "invert_max", 0))
        if invert_max <= 0 or invert_max < invert_min:
            return False
        return length >= invert_max and length >= max(1, invert_min)

    if augmentation_name == "RandomTranslocation":
        shift_min = int(getattr(augmentation, "shift_min", 0))
        shift_max = int(getattr(augmentation, "shift_max", 0))
        if shift_max <= 0 or shift_max < shift_min:
            return False
        return length > shift_max

    if augmentation_name == "RandomDeletion":
        delete_min = int(getattr(augmentation, "delete_min", 0))
        delete_max = int(getattr(augmentation, "delete_max", 0))
        if delete_max < delete_min:
            return False
        return length >= 2 and delete_min <= min(delete_max, length - 1)

    if augmentation_name == "RandomInsertion":
        return length >= 1

    return True


def _apply_aug_safe(augmentation: Any, x: torch.Tensor) -> torch.Tensor:
    length = int(x.shape[-1])
    if not _can_apply_aug(augmentation, length):
        return x

    try:
        y = augmentation(x)
        return y[0] if isinstance(y, (tuple, list)) else y
    except RuntimeError as exc:
        message = str(exc)
        if (
            "n_sample <= 0" in message
            or "n_samples <= 0" in message
            or "random_ expects 'from' to be less than 'to'" in message
        ):
            return x
        raise


def build_evoaug_augment_fn(
    rc_prob: float,
    mutate_frac: float,
    *,
    max_augs_per_seq: int = 2,
    hard_aug: bool = True,
    use_inversion: bool = False,
    invert_min: int = 1,
    invert_max: int = 0,
    use_shift: bool = False,
    shift_min: int = 1,
    shift_max: int = 0,
    use_deletion: bool = False,
    delete_min: int = 0,
    delete_max: int = 0,
    use_insertion: bool = False,
    insert_min: int = 0,
    insert_max: int = 0,
) -> Callable[[str], str]:
    try:
        import evoaug.augment as eaug
    except ImportError as exc:
        raise ImportError(
            "Package 'evoaug' is required for augmentation. Install it before running training with EvoAug."
        ) from exc

    augmentations: list[Any] = []
    if rc_prob > 0:
        augmentations.append(eaug.RandomRC(rc_prob=float(rc_prob)))
    if mutate_frac > 0:
        augmentations.append(eaug.RandomMutation(mutate_frac=float(mutate_frac)))
    if use_inversion and invert_max > 0:
        augmentations.append(eaug.RandomInversion(invert_min=int(invert_min), invert_max=int(invert_max)))
    if use_shift and shift_max > 0:
        augmentations.append(eaug.RandomTranslocation(shift_min=int(shift_min), shift_max=int(shift_max)))
    if use_deletion and delete_max > 0:
        augmentations.append(eaug.RandomDeletion(delete_min=int(delete_min), delete_max=int(delete_max)))
    if use_insertion and insert_max > 0:
        augmentations.append(eaug.RandomInsertion(insert_min=int(insert_min), insert_max=int(insert_max)))

    def augment_fn(sequence: str) -> str:
        normalized = str(sequence).upper().strip().replace("U", "T")
        normalized = "".join(ch for ch in normalized if ch in DNA_ALPHABET)
        if len(normalized) < 2:
            return normalized
        if max_augs_per_seq <= 0 or not augmentations:
            return normalized

        x = to_onehot(normalized)
        valid_augmentations = [augmentation for augmentation in augmentations if _can_apply_aug(augmentation, int(x.shape[-1]))]
        if not valid_augmentations:
            return normalized

        if hard_aug:
            selected_count = min(max_augs_per_seq, len(valid_augmentations))
        else:
            selected_count = random.randint(0, min(max_augs_per_seq, len(valid_augmentations)))

        if selected_count == 0:
            return normalized

        for augmentation in random.sample(valid_augmentations, k=selected_count):
            x = _apply_aug_safe(augmentation, x)

        augmented = from_onehot(x)
        augmented = "".join(ch for ch in augmented if ch in DNA_ALPHABET)
        return augmented or normalized

    return augment_fn
