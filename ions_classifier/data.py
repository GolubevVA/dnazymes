from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from dnazymes.common.data.datasets import normalize_sequence

from .config import IonsDataPaths, IonsSplitConfig

M2_INDEPENDENT_TOKEN = "M2+-independent"
NOT_REPORTED_TOKEN = "metal ion dependency not reported"


@dataclass(frozen=True)
class PreparedIonsDataset:
    dataframe: pd.DataFrame
    classes: list[str]
    selected_ions: list[str]
    other_ions: list[str]
    ion_counts: dict[str, int]
    split_config: IonsSplitConfig


@dataclass(frozen=True)
class SplitIonsDataset:
    train_sequences: list[str]
    val_sequences: list[str]
    test_sequences: list[str]
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    train_indices: list[int]
    val_indices: list[int]
    test_indices: list[int]
    split_summary: pd.DataFrame
    warnings: list[str]


def _parse_ions_cell(value: Any) -> list[str]:
    if value is None or pd.isna(value):
        return []
    if isinstance(value, list):
        items = value
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in {"nan", "none"}:
            return []
        try:
            parsed = ast.literal_eval(stripped)
        except Exception:
            parsed = [stripped]
        if parsed is None:
            return []
        if isinstance(parsed, (tuple, set)):
            items = list(parsed)
        elif isinstance(parsed, list):
            items = parsed
        else:
            items = [parsed]
    else:
        items = [value]

    ions = [str(item).strip() for item in items if str(item).strip()]
    return sorted(set(ions))


def _clean_ions_list(ions: list[str]) -> list[str] | None:
    if any(ion == NOT_REPORTED_TOKEN for ion in ions):
        return None
    if any(ion == M2_INDEPENDENT_TOKEN for ion in ions):
        return []
    return sorted(set(ions))


def _sequence_ions_dataframe(data_paths: IonsDataPaths) -> pd.DataFrame:
    df_sequencecraft = pd.read_csv(data_paths.sequencecraft_csv)
    df_dnamore = pd.read_csv(data_paths.dnamoredb_csv)

    df_sequencecraft = df_sequencecraft[["sequence", "metal_ions"]].copy()
    df_dnamore = df_dnamore[df_dnamore["reaction"] == "RNA cleavage"][["e", "metal_ions"]].rename(columns={"e": "sequence"})

    df_all = pd.concat([df_sequencecraft, df_dnamore], ignore_index=True)
    df_all["sequence"] = df_all["sequence"].apply(lambda value: normalize_sequence(value, replace_u_with_t=True))
    df_all = df_all[df_all["sequence"].notna()].copy()
    df_all["ions"] = df_all["metal_ions"].apply(_parse_ions_cell)

    df_grouped = (
        df_all.groupby("sequence", as_index=False)["ions"]
        .agg(lambda series: sorted(set().union(*series)))
        .sort_values("sequence")
        .reset_index(drop=True)
    )
    df_grouped["ions"] = df_grouped["ions"].apply(_clean_ions_list)
    df_grouped = df_grouped[df_grouped["ions"].notna()].reset_index(drop=True)
    return df_grouped


def _choose_target_ions(df_sequence_ions: pd.DataFrame, split_config: IonsSplitConfig) -> tuple[list[str], list[str], dict[str, int]]:
    counts = Counter()
    for ions in df_sequence_ions["ions"]:
        for ion in ions:
            if ion:
                counts[ion] += 1

    if split_config.target_ions:
        selected_ions = [ion for ion in split_config.target_ions if ion in counts]
    elif split_config.top_k_ions is not None:
        selected_ions = [ion for ion, _ in counts.most_common(split_config.top_k_ions)]
    else:
        selected_ions = [ion for ion, count in counts.most_common() if count >= split_config.min_ion_count]

    selected_set = set(selected_ions)
    other_ions = [ion for ion, _ in counts.most_common() if ion not in selected_set]
    return selected_ions, other_ions, dict(counts)


def load_prepared_ions_dataset(data_paths: IonsDataPaths, split_config: IonsSplitConfig) -> PreparedIonsDataset:
    df_sequence_ions = _sequence_ions_dataframe(data_paths)
    selected_ions, other_ions, ion_counts = _choose_target_ions(df_sequence_ions, split_config)

    selected_set = set(selected_ions)
    other_set = set(other_ions)

    def remap_ions(ions: list[str]) -> list[str]:
        kept = [ion for ion in ions if ion in selected_set]
        has_other = split_config.include_other_class and any(ion in other_set for ion in ions)
        if has_other:
            kept.append(split_config.other_label)
        return sorted(set(kept))

    df_model = df_sequence_ions.copy()
    df_model["ions"] = df_model["ions"].apply(remap_ions)

    classes = list(selected_ions)
    if split_config.include_other_class and other_ions:
        classes.append(split_config.other_label)

    class_to_idx = {class_name: index for index, class_name in enumerate(classes)}

    def labels_to_vector(ions: list[str]) -> np.ndarray:
        y = np.zeros(len(classes), dtype=np.float32)
        for ion in ions:
            index = class_to_idx.get(ion)
            if index is not None:
                y[index] = 1.0
        return y

    df_model["y"] = df_model["ions"].apply(labels_to_vector)
    return PreparedIonsDataset(
        dataframe=df_model,
        classes=classes,
        selected_ions=selected_ions,
        other_ions=other_ions,
        ion_counts=ion_counts,
        split_config=split_config,
    )


def _initial_split_indices(n_samples: int, split_config: IonsSplitConfig) -> tuple[list[int], list[int], list[int]]:
    rng = np.random.default_rng(split_config.random_state)
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    holdout_size = int(round(n_samples * (split_config.val_size + split_config.test_size)))
    holdout_size = min(max(2, holdout_size), max(2, n_samples - 1))
    train_indices = indices[:-holdout_size].tolist()
    holdout_indices = indices[-holdout_size:]

    test_fraction_within_holdout = split_config.test_size / max(split_config.val_size + split_config.test_size, 1e-8)
    test_size = int(round(len(holdout_indices) * test_fraction_within_holdout))
    test_size = min(max(1, test_size), max(1, len(holdout_indices) - 1))

    val_indices = holdout_indices[:-test_size].tolist()
    test_indices = holdout_indices[-test_size:].tolist()
    return train_indices, val_indices, test_indices


def _rebalance_split(
    train_indices: list[int],
    target_indices: list[int],
    y: np.ndarray,
    *,
    min_count: int,
    rng: np.random.Generator,
    label_names: list[str],
    split_name: str,
) -> list[str]:
    warnings: list[str] = []
    while True:
        bad_class = None
        for class_index, class_name in enumerate(label_names):
            target_count = int(y[target_indices, class_index].sum()) if target_indices else 0
            if target_count < min_count:
                bad_class = (class_index, class_name)
                break
        if bad_class is None:
            break

        class_index, class_name = bad_class
        candidates = [index for index in train_indices if int(y[index, class_index]) == 1]
        if not candidates:
            warnings.append(
                f"Cannot satisfy {split_name} minimum for class '{class_name}': no training samples remain to move."
            )
            break

        move_index = int(rng.choice(np.asarray(candidates, dtype=np.int64)))
        train_indices.remove(move_index)
        target_indices.append(move_index)

    return warnings


def build_ions_split_summary_table(classes: list[str], y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    rows = []
    for class_index, class_name in enumerate(classes):
        rows.append(
            {
                "ion": class_name,
                "train": int(y_train[:, class_index].sum()) if len(y_train) else 0,
                "val": int(y_val[:, class_index].sum()) if len(y_val) else 0,
                "test": int(y_test[:, class_index].sum()) if len(y_test) else 0,
            }
        )
    return pd.DataFrame(rows).sort_values(["train", "val", "test", "ion"], ascending=[False, False, False, True]).reset_index(drop=True)


def split_prepared_ions_dataset(prepared: PreparedIonsDataset) -> SplitIonsDataset:
    y = np.stack(prepared.dataframe["y"].to_numpy()) if len(prepared.dataframe) else np.zeros((0, len(prepared.classes)), dtype=np.float32)
    sequences = prepared.dataframe["sequence"].tolist()
    train_indices, val_indices, test_indices = _initial_split_indices(len(sequences), prepared.split_config)
    rng = np.random.default_rng(prepared.split_config.random_state)

    warnings = []
    warnings.extend(
        _rebalance_split(
            train_indices,
            val_indices,
            y,
            min_count=prepared.split_config.min_val_per_class,
            rng=rng,
            label_names=prepared.classes,
            split_name="val",
        )
    )
    warnings.extend(
        _rebalance_split(
            train_indices,
            test_indices,
            y,
            min_count=prepared.split_config.min_test_per_class,
            rng=rng,
            label_names=prepared.classes,
            split_name="test",
        )
    )

    y_train = y[np.asarray(train_indices, dtype=np.int64)] if train_indices else np.zeros((0, y.shape[1]), dtype=np.float32)
    y_val = y[np.asarray(val_indices, dtype=np.int64)] if val_indices else np.zeros((0, y.shape[1]), dtype=np.float32)
    y_test = y[np.asarray(test_indices, dtype=np.int64)] if test_indices else np.zeros((0, y.shape[1]), dtype=np.float32)
    split_summary = build_ions_split_summary_table(prepared.classes, y_train, y_val, y_test)

    return SplitIonsDataset(
        train_sequences=[sequences[index] for index in train_indices],
        val_sequences=[sequences[index] for index in val_indices],
        test_sequences=[sequences[index] for index in test_indices],
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,
        split_summary=split_summary,
        warnings=warnings,
    )
