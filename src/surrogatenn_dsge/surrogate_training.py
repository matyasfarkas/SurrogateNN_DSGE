from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import jax
import jax.numpy as jnp

from .surrogate import (
    FrozenMLP,
    FrozenResNet,
    NormStats,
    ResBlock,
    SurrogateValidationResult,
    normalize_training_dtype,
    predict_frozen_batch,
    resolve_jax_device,
    scale_frozen_output,
    train_mlp,
    train_resnet,
    validate_surrogate,
)
from .surrogate_dataset import (
    BatchedSurrogateRolloutArrays,
    PredictTupleFn,
    SurrogateDataset,
    build_surrogate_residual_arrays_from_batched_sep_jax,
    build_surrogate_residual_dataset,
    summarize_batched_surrogate_arrays,
    summarize_surrogate_dataset,
)
from .sep import BatchedSEPSolution


SURROGATE_BUNDLE_VERSION = 2
SURROGATE_ARRAY_CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class SurrogateTrainValidationSplit:
    train_idx: np.ndarray
    val_idx: np.ndarray
    split_by_theta: bool
    validation_fraction: float
    only_full_success: bool
    train_theta_ids: Optional[np.ndarray] = None
    val_theta_ids: Optional[np.ndarray] = None
    test_idx: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    test_fraction: float = 0.0
    test_theta_ids: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        train_idx = np.asarray(self.train_idx, dtype=np.int64).reshape(-1)
        val_idx = np.asarray(self.val_idx, dtype=np.int64).reshape(-1)
        test_idx = np.asarray(self.test_idx, dtype=np.int64).reshape(-1)
        if train_idx.size < 1:
            raise ValueError("train_idx must contain at least one sample.")
        if np.intersect1d(train_idx, val_idx).size:
            raise ValueError("train_idx and val_idx must be disjoint.")
        if np.intersect1d(train_idx, test_idx).size or np.intersect1d(val_idx, test_idx).size:
            raise ValueError("train_idx, val_idx, and test_idx must be pairwise disjoint.")
        object.__setattr__(self, "train_idx", train_idx)
        object.__setattr__(self, "val_idx", val_idx)
        object.__setattr__(self, "test_idx", test_idx)
        object.__setattr__(self, "split_by_theta", bool(self.split_by_theta))
        object.__setattr__(self, "validation_fraction", float(self.validation_fraction))
        object.__setattr__(self, "test_fraction", float(self.test_fraction))
        object.__setattr__(self, "only_full_success", bool(self.only_full_success))
        if self.train_theta_ids is not None:
            object.__setattr__(self, "train_theta_ids", np.asarray(self.train_theta_ids, dtype=np.int64).reshape(-1))
        if self.val_theta_ids is not None:
            object.__setattr__(self, "val_theta_ids", np.asarray(self.val_theta_ids, dtype=np.int64).reshape(-1))
        if self.test_theta_ids is not None:
            object.__setattr__(self, "test_theta_ids", np.asarray(self.test_theta_ids, dtype=np.int64).reshape(-1))

    @property
    def train_size(self) -> int:
        return int(self.train_idx.size)

    @property
    def val_size(self) -> int:
        return int(self.val_idx.size)

    @property
    def test_size(self) -> int:
        return int(self.test_idx.size)


@dataclass(frozen=True)
class SurrogateTrainingResult:
    frozen: FrozenMLP | FrozenResNet
    architecture: str
    split: SurrogateTrainValidationSplit
    validation: Optional[SurrogateValidationResult]
    validation_rmse: Optional[np.ndarray]
    validation_rmse_residual: Optional[np.ndarray]
    validation_rmse_rom: Optional[np.ndarray]
    validation_improvement: Optional[np.ndarray]
    target_is_residual: bool
    output_indices: Optional[np.ndarray]
    metadata: dict[str, object]
    test_rmse: Optional[np.ndarray] = None
    test_rmse_residual: Optional[np.ndarray] = None
    test_rmse_rom: Optional[np.ndarray] = None
    test_improvement: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "architecture", str(self.architecture).lower())
        object.__setattr__(self, "target_is_residual", bool(self.target_is_residual))
        for metric_field in (
            "validation_rmse",
            "validation_rmse_residual",
            "validation_rmse_rom",
            "validation_improvement",
            "test_rmse",
            "test_rmse_residual",
            "test_rmse_rom",
            "test_improvement",
        ):
            values = getattr(self, metric_field)
            if values is not None:
                array = np.asarray(values, dtype=np.float64).reshape(-1)
                object.__setattr__(self, metric_field, array)
        if self.output_indices is not None:
            object.__setattr__(self, "output_indices", np.asarray(self.output_indices, dtype=np.int64).reshape(-1))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def train_size(self) -> int:
        return self.split.train_size

    @property
    def val_size(self) -> int:
        return self.split.val_size

    @property
    def test_size(self) -> int:
        return self.split.test_size


@dataclass(frozen=True)
class SurrogateBundle:
    path: Optional[str]
    frozen: FrozenMLP | FrozenResNet
    metadata: dict[str, object]
    validation_rmse: Optional[np.ndarray] = None
    validation_rmse_residual: Optional[np.ndarray] = None
    validation_rmse_rom: Optional[np.ndarray] = None
    validation_improvement: Optional[np.ndarray] = None
    train_idx: Optional[np.ndarray] = None
    val_idx: Optional[np.ndarray] = None
    train_theta_ids: Optional[np.ndarray] = None
    val_theta_ids: Optional[np.ndarray] = None
    test_rmse: Optional[np.ndarray] = None
    test_rmse_residual: Optional[np.ndarray] = None
    test_rmse_rom: Optional[np.ndarray] = None
    test_improvement: Optional[np.ndarray] = None
    test_idx: Optional[np.ndarray] = None
    test_theta_ids: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", dict(self.metadata))
        for field in (
            "validation_rmse",
            "validation_rmse_residual",
            "validation_rmse_rom",
            "validation_improvement",
            "train_idx",
            "val_idx",
            "train_theta_ids",
            "val_theta_ids",
            "test_rmse",
            "test_rmse_residual",
            "test_rmse_rom",
            "test_improvement",
            "test_idx",
            "test_theta_ids",
        ):
            values = getattr(self, field)
            if values is None:
                continue
            dtype = np.int64 if field in {
                "train_idx", "val_idx", "test_idx", "train_theta_ids", "val_theta_ids", "test_theta_ids"
            } else np.float64
            object.__setattr__(self, field, np.asarray(values, dtype=dtype).reshape(-1))


@dataclass(frozen=True)
class SurrogatePipelineResult:
    dataset: SurrogateDataset
    dataset_summary: dict[str, object]
    training: SurrogateTrainingResult
    bundle_path: Optional[Path] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset_summary", dict(self.dataset_summary))
        if self.bundle_path is not None:
            object.__setattr__(self, "bundle_path", Path(self.bundle_path))


@dataclass(frozen=True)
class BatchedSurrogatePipelineResult:
    arrays: BatchedSurrogateRolloutArrays
    array_summary: dict[str, object]
    training: SurrogateTrainingResult
    bundle_path: Optional[Path] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "array_summary", dict(self.array_summary))
        if self.bundle_path is not None:
            object.__setattr__(self, "bundle_path", Path(self.bundle_path))


@dataclass(frozen=True)
class BatchedSurrogateArraysCheckpoint:
    path: Optional[str]
    arrays: BatchedSurrogateRolloutArrays
    metadata: dict[str, object]
    array_summary: dict[str, object]

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", dict(self.metadata))
        object.__setattr__(self, "array_summary", dict(self.array_summary))


def _split_train_calibration_test_indices(
    sample_idx: np.ndarray,
    sample_theta_ids: np.ndarray,
    *,
    validation_fraction: float,
    test_fraction: float,
    split_by_theta: bool,
    only_full_success: bool,
    seed: int,
) -> SurrogateTrainValidationSplit:
    """Create disjoint training, calibration, and untouched-test partitions."""

    val_frac = float(validation_fraction)
    test_frac = float(test_fraction)
    if val_frac < 0.0 or test_frac < 0.0 or val_frac + test_frac >= 1.0:
        raise ValueError(
            "validation_fraction and test_fraction must be nonnegative and sum to less than one; "
            f"got {validation_fraction} and {test_fraction}."
        )
    sample_idx = np.asarray(sample_idx, dtype=np.int64).reshape(-1)
    sample_theta_ids = np.asarray(sample_theta_ids, dtype=np.int64).reshape(-1)
    if sample_idx.size != sample_theta_ids.size:
        raise ValueError("sample_idx and sample_theta_ids must have identical lengths.")
    if sample_idx.size < 1:
        raise ValueError("At least one sample is required for splitting.")

    rng = np.random.default_rng(int(seed))
    partition_units = np.unique(sample_theta_ids) if split_by_theta else sample_idx
    positive_holdouts = int(val_frac > 0.0) + int(test_frac > 0.0)
    if positive_holdouts == 0:
        return SurrogateTrainValidationSplit(
            train_idx=sample_idx,
            val_idx=np.zeros((0,), dtype=np.int64),
            test_idx=np.zeros((0,), dtype=np.int64),
            split_by_theta=split_by_theta,
            validation_fraction=val_frac,
            test_fraction=test_frac,
            only_full_success=only_full_success,
            train_theta_ids=np.unique(sample_theta_ids),
            val_theta_ids=np.zeros((0,), dtype=np.int64),
            test_theta_ids=np.zeros((0,), dtype=np.int64),
        )
    if partition_units.size <= positive_holdouts:
        unit = "theta groups" if split_by_theta else "samples"
        raise ValueError(
            f"Requested calibration/test fractions require at least {positive_holdouts + 1} {unit}; "
            f"got {partition_units.size}."
        )

    def holdout_count(fraction: float) -> int:
        return 0 if fraction <= 0.0 else max(1, int(np.rint(fraction * partition_units.size)))

    n_val = holdout_count(val_frac)
    n_test = holdout_count(test_frac)
    minimum_val = int(val_frac > 0.0)
    minimum_test = int(test_frac > 0.0)
    while n_val + n_test >= partition_units.size:
        if n_val - minimum_val >= n_test - minimum_test and n_val > minimum_val:
            n_val -= 1
        elif n_test > minimum_test:
            n_test -= 1
        else:
            raise ValueError("Unable to preserve a nonempty training partition for the requested split.")

    shuffled = np.asarray(rng.permutation(partition_units), dtype=np.int64)
    val_units = shuffled[:n_val]
    test_units = shuffled[n_val : n_val + n_test]
    train_units = shuffled[n_val + n_test :]
    if split_by_theta:
        val_mask = np.isin(sample_theta_ids, val_units)
        test_mask = np.isin(sample_theta_ids, test_units)
        train_idx = sample_idx[~(val_mask | test_mask)]
        val_idx = sample_idx[val_mask]
        test_idx = sample_idx[test_mask]
        train_theta_ids = train_units
        val_theta_ids = val_units
        test_theta_ids = test_units
    else:
        train_idx = train_units
        val_idx = val_units
        test_idx = test_units
        theta_by_sample = {int(idx): int(theta_id) for idx, theta_id in zip(sample_idx, sample_theta_ids)}
        train_theta_ids = np.unique([theta_by_sample[int(idx)] for idx in train_idx])
        val_theta_ids = np.unique([theta_by_sample[int(idx)] for idx in val_idx]) if val_idx.size else np.zeros((0,), dtype=np.int64)
        test_theta_ids = np.unique([theta_by_sample[int(idx)] for idx in test_idx]) if test_idx.size else np.zeros((0,), dtype=np.int64)

    return SurrogateTrainValidationSplit(
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        split_by_theta=split_by_theta,
        validation_fraction=val_frac,
        test_fraction=test_frac,
        only_full_success=only_full_success,
        train_theta_ids=train_theta_ids,
        val_theta_ids=val_theta_ids,
        test_theta_ids=test_theta_ids,
    )


def split_surrogate_dataset(
    dataset: SurrogateDataset,
    *,
    validation_fraction: float = 0.10,
    test_fraction: float = 0.0,
    split_by_theta: bool = False,
    only_full_success: bool = False,
    seed: int = 1,
) -> SurrogateTrainValidationSplit:
    """Split a surrogate residual dataset into train/validation columns.

    `split_by_theta=True` mirrors the Julia training script's held-out-parameter
    validation mode: all samples from selected parameter draws are held out.
    """

    sample_idx = np.arange(dataset.n_samples, dtype=np.int64)
    if only_full_success:
        keep_mask = dataset.theta_success[dataset.theta_ids]
        sample_idx = sample_idx[keep_mask]
        if sample_idx.size == 0:
            raise ValueError("No samples remain after filtering to fully successful theta paths.")

    sample_theta_ids = dataset.theta_ids[sample_idx]
    return _split_train_calibration_test_indices(
        sample_idx,
        sample_theta_ids,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        split_by_theta=split_by_theta,
        only_full_success=only_full_success,
        seed=seed,
    )


def split_batched_surrogate_arrays(
    arrays: BatchedSurrogateRolloutArrays,
    *,
    validation_fraction: float = 0.10,
    test_fraction: float = 0.0,
    split_by_theta: bool = False,
    only_full_success: bool = False,
    seed: int = 1,
) -> SurrogateTrainValidationSplit:
    """Split fixed-shape JAX rollout arrays while preserving GPU array shape.

    The split is represented by indices into the fixed arrays. Training can keep
    the full tensors on device and assign zero weight to held-out or invalid
    samples, while validation is evaluated on ``val_idx`` after fitting.
    """

    n_samples_total = int(arrays.X.shape[1])
    mask = np.array(arrays.sample_mask, dtype=bool, copy=True).reshape(-1)
    theta_ids = np.asarray(arrays.theta_ids, dtype=np.int64).reshape(-1)
    if mask.shape[0] != n_samples_total or theta_ids.shape[0] != n_samples_total:
        raise ValueError("Batched rollout sample_mask/theta_ids length must match the sample count.")
    if only_full_success:
        theta_success = np.asarray(arrays.theta_success, dtype=bool).reshape(-1)
        if theta_success.shape[0] != int(arrays.theta.shape[1]):
            raise ValueError("Batched rollout theta_success must have one entry per theta draw.")
        mask &= theta_success[theta_ids]
    sample_idx = np.flatnonzero(mask).astype(np.int64)
    if sample_idx.size < 1:
        raise ValueError("No positive-weight samples remain after applying the batched rollout mask.")

    sample_theta_ids = theta_ids[sample_idx]
    return _split_train_calibration_test_indices(
        sample_idx,
        sample_theta_ids,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        split_by_theta=split_by_theta,
        only_full_success=only_full_success,
        seed=seed,
    )


def surrogate_sample_weights_from_residuals(
    sep_residuals: Any,
    *,
    epsilon_floor: float = 1e-8,
    clip_min: float = 0.1,
    clip_max: float = 10.0,
) -> np.ndarray:
    """Compute Julia-style inverse-SEP-residual sample weights.

    Lower SEP residuals receive larger weights. Invalid residuals fall back to
    unit raw weight, and the final vector is normalized to mean one.
    """

    residuals = np.asarray(sep_residuals, dtype=np.float64).reshape(-1)
    if residuals.size < 1:
        raise ValueError("sep_residuals must contain at least one value.")
    if epsilon_floor <= 0.0:
        raise ValueError(f"epsilon_floor must be positive, got {epsilon_floor}.")
    if clip_min <= 0.0 or clip_max < clip_min:
        raise ValueError(f"Invalid clip bounds: clip_min={clip_min}, clip_max={clip_max}.")
    valid = np.isfinite(residuals) & (residuals > 0.0)
    if not np.any(valid):
        return np.ones_like(residuals, dtype=np.float64)
    raw = np.ones_like(residuals, dtype=np.float64)
    raw[valid] = 1.0 / (residuals[valid] + float(epsilon_floor))
    raw /= float(np.mean(raw))
    raw = np.clip(raw, float(clip_min), float(clip_max))
    raw /= float(np.mean(raw))
    return raw


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _array_or_none(value: Optional[Any], *, dtype: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    return np.asarray(value, dtype=dtype).reshape(-1)


def _put_loaded_array(npz: Any, key: str, device: Optional[jax.Device]) -> jax.Array:
    value = jnp.asarray(np.asarray(npz[key]), dtype=jnp.float64)
    return value if device is None else jax.device_put(value, device)


def _norm_from_npz(npz: Any, device: Optional[jax.Device]) -> NormStats:
    return NormStats(
        mu_x=_put_loaded_array(npz, "norm_mu_x", device),
        sigma_x=_put_loaded_array(npz, "norm_sigma_x", device),
        mu_y=_put_loaded_array(npz, "norm_mu_y", device),
        sigma_y=_put_loaded_array(npz, "norm_sigma_y", device),
    )


def _frozen_arrays_and_meta(frozen: FrozenMLP | FrozenResNet) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    arrays: dict[str, np.ndarray] = {
        "norm_mu_x": np.asarray(frozen.norm.mu_x, dtype=np.float64),
        "norm_sigma_x": np.asarray(frozen.norm.sigma_x, dtype=np.float64),
        "norm_mu_y": np.asarray(frozen.norm.mu_y, dtype=np.float64),
        "norm_sigma_y": np.asarray(frozen.norm.sigma_y, dtype=np.float64),
    }
    if isinstance(frozen, FrozenMLP):
        arrays.update(
            {
                "mlp_W1": np.asarray(frozen.W1, dtype=np.float64),
                "mlp_b1": np.asarray(frozen.b1, dtype=np.float64),
                "mlp_W2": np.asarray(frozen.W2, dtype=np.float64),
                "mlp_b2": np.asarray(frozen.b2, dtype=np.float64),
            }
        )
        has_second_hidden = frozen.W3 is not None
        if has_second_hidden:
            assert frozen.W3 is not None and frozen.b3 is not None
            arrays["mlp_W3"] = np.asarray(frozen.W3, dtype=np.float64)
            arrays["mlp_b3"] = np.asarray(frozen.b3, dtype=np.float64)
        return arrays, {
            "frozen_type": "mlp",
            "d_in": frozen.d_in,
            "d_out": frozen.d_out,
            "activation": frozen.activation,
            "has_second_hidden": has_second_hidden,
        }

    arrays.update(
        {
            "resnet_W_embed": np.asarray(frozen.W_embed, dtype=np.float64),
            "resnet_b_embed": np.asarray(frozen.b_embed, dtype=np.float64),
            "resnet_W_gamma": np.asarray(frozen.W_gamma, dtype=np.float64),
            "resnet_b_gamma": np.asarray(frozen.b_gamma, dtype=np.float64),
            "resnet_W_beta": np.asarray(frozen.W_beta, dtype=np.float64),
            "resnet_b_beta": np.asarray(frozen.b_beta, dtype=np.float64),
            "resnet_W_out": np.asarray(frozen.W_out, dtype=np.float64),
            "resnet_b_out": np.asarray(frozen.b_out, dtype=np.float64),
        }
    )
    for idx, block in enumerate(frozen.blocks):
        arrays[f"resnet_block_{idx}_W1"] = np.asarray(block.W1, dtype=np.float64)
        arrays[f"resnet_block_{idx}_b1"] = np.asarray(block.b1, dtype=np.float64)
        arrays[f"resnet_block_{idx}_W2"] = np.asarray(block.W2, dtype=np.float64)
        arrays[f"resnet_block_{idx}_b2"] = np.asarray(block.b2, dtype=np.float64)
    return arrays, {
        "frozen_type": "resnet",
        "d_in": frozen.d_in,
        "d_out": frozen.d_out,
        "d_theta": frozen.d_theta,
        "n_blocks": len(frozen.blocks),
    }


def _frozen_from_npz(npz: Any, metadata: dict[str, object], device: Optional[jax.Device]) -> FrozenMLP | FrozenResNet:
    frozen_meta = metadata.get("frozen", {})
    if not isinstance(frozen_meta, dict):
        raise ValueError("Surrogate bundle metadata field 'frozen' must be a mapping.")
    frozen_type = str(frozen_meta.get("frozen_type", "")).lower()
    norm = _norm_from_npz(npz, device)
    if frozen_type == "mlp":
        has_second_hidden = bool(frozen_meta.get("has_second_hidden", False))
        return FrozenMLP(
            W1=_put_loaded_array(npz, "mlp_W1", device),
            b1=_put_loaded_array(npz, "mlp_b1", device),
            W2=_put_loaded_array(npz, "mlp_W2", device),
            b2=_put_loaded_array(npz, "mlp_b2", device),
            W3=_put_loaded_array(npz, "mlp_W3", device) if has_second_hidden else None,
            b3=_put_loaded_array(npz, "mlp_b3", device) if has_second_hidden else None,
            norm=norm,
            d_in=int(frozen_meta["d_in"]),
            d_out=int(frozen_meta["d_out"]),
            activation=str(frozen_meta.get("activation", "tanh")),
        )
    if frozen_type == "resnet":
        n_blocks = int(frozen_meta["n_blocks"])
        blocks = tuple(
            ResBlock(
                W1=_put_loaded_array(npz, f"resnet_block_{idx}_W1", device),
                b1=_put_loaded_array(npz, f"resnet_block_{idx}_b1", device),
                W2=_put_loaded_array(npz, f"resnet_block_{idx}_W2", device),
                b2=_put_loaded_array(npz, f"resnet_block_{idx}_b2", device),
            )
            for idx in range(n_blocks)
        )
        return FrozenResNet(
            W_embed=_put_loaded_array(npz, "resnet_W_embed", device),
            b_embed=_put_loaded_array(npz, "resnet_b_embed", device),
            d_theta=int(frozen_meta["d_theta"]),
            W_gamma=_put_loaded_array(npz, "resnet_W_gamma", device),
            b_gamma=_put_loaded_array(npz, "resnet_b_gamma", device),
            W_beta=_put_loaded_array(npz, "resnet_W_beta", device),
            b_beta=_put_loaded_array(npz, "resnet_b_beta", device),
            blocks=blocks,
            W_out=_put_loaded_array(npz, "resnet_W_out", device),
            b_out=_put_loaded_array(npz, "resnet_b_out", device),
            norm=norm,
            d_in=int(frozen_meta["d_in"]),
            d_out=int(frozen_meta["d_out"]),
        )
    raise ValueError(f"Unsupported frozen surrogate type in bundle: {frozen_type!r}.")


def save_surrogate_bundle(
    path: str | Path,
    result_or_frozen: SurrogateTrainingResult | FrozenMLP | FrozenResNet,
    *,
    metadata: Optional[dict[str, object]] = None,
    validation_rmse: Optional[Any] = None,
    validation_rmse_residual: Optional[Any] = None,
    validation_rmse_rom: Optional[Any] = None,
    validation_improvement: Optional[Any] = None,
    train_idx: Optional[Any] = None,
    val_idx: Optional[Any] = None,
    train_theta_ids: Optional[Any] = None,
    val_theta_ids: Optional[Any] = None,
    test_rmse: Optional[Any] = None,
    test_rmse_residual: Optional[Any] = None,
    test_rmse_rom: Optional[Any] = None,
    test_improvement: Optional[Any] = None,
    test_idx: Optional[Any] = None,
    test_theta_ids: Optional[Any] = None,
) -> Path:
    """Save a frozen surrogate bundle in a portable Python-native NPZ format."""

    if isinstance(result_or_frozen, SurrogateTrainingResult):
        result = result_or_frozen
        frozen = result.frozen
        bundle_metadata = dict(result.metadata)
        if metadata is not None:
            bundle_metadata.update(metadata)
        validation_rmse = result.validation_rmse if validation_rmse is None else validation_rmse
        validation_rmse_residual = (
            result.validation_rmse_residual if validation_rmse_residual is None else validation_rmse_residual
        )
        validation_rmse_rom = result.validation_rmse_rom if validation_rmse_rom is None else validation_rmse_rom
        validation_improvement = result.validation_improvement if validation_improvement is None else validation_improvement
        train_idx = result.split.train_idx if train_idx is None else train_idx
        val_idx = result.split.val_idx if val_idx is None else val_idx
        train_theta_ids = result.split.train_theta_ids if train_theta_ids is None else train_theta_ids
        val_theta_ids = result.split.val_theta_ids if val_theta_ids is None else val_theta_ids
        test_rmse = result.test_rmse if test_rmse is None else test_rmse
        test_rmse_residual = result.test_rmse_residual if test_rmse_residual is None else test_rmse_residual
        test_rmse_rom = result.test_rmse_rom if test_rmse_rom is None else test_rmse_rom
        test_improvement = result.test_improvement if test_improvement is None else test_improvement
        test_idx = result.split.test_idx if test_idx is None else test_idx
        test_theta_ids = result.split.test_theta_ids if test_theta_ids is None else test_theta_ids
    else:
        frozen = result_or_frozen
        if not isinstance(frozen, (FrozenMLP, FrozenResNet)):
            raise TypeError("result_or_frozen must be a SurrogateTrainingResult, FrozenMLP, or FrozenResNet.")
        bundle_metadata = {} if metadata is None else dict(metadata)

    arrays, frozen_meta = _frozen_arrays_and_meta(frozen)
    optional_arrays = {
        "validation_rmse": _array_or_none(validation_rmse, dtype=np.float64),
        "validation_rmse_residual": _array_or_none(validation_rmse_residual, dtype=np.float64),
        "validation_rmse_rom": _array_or_none(validation_rmse_rom, dtype=np.float64),
        "validation_improvement": _array_or_none(validation_improvement, dtype=np.float64),
        "train_idx": _array_or_none(train_idx, dtype=np.int64),
        "val_idx": _array_or_none(val_idx, dtype=np.int64),
        "train_theta_ids": _array_or_none(train_theta_ids, dtype=np.int64),
        "val_theta_ids": _array_or_none(val_theta_ids, dtype=np.int64),
        "test_rmse": _array_or_none(test_rmse, dtype=np.float64),
        "test_rmse_residual": _array_or_none(test_rmse_residual, dtype=np.float64),
        "test_rmse_rom": _array_or_none(test_rmse_rom, dtype=np.float64),
        "test_improvement": _array_or_none(test_improvement, dtype=np.float64),
        "test_idx": _array_or_none(test_idx, dtype=np.int64),
        "test_theta_ids": _array_or_none(test_theta_ids, dtype=np.int64),
    }
    present_optional = [name for name, values in optional_arrays.items() if values is not None]
    arrays.update({name: values for name, values in optional_arrays.items() if values is not None})
    metadata_payload = {
        "bundle_version": SURROGATE_BUNDLE_VERSION,
        "format": "surrogatenn_dsge_surrogate_bundle_npz",
        "frozen": frozen_meta,
        "metadata": _json_safe(bundle_metadata),
        "optional_arrays": present_optional,
    }
    arrays["metadata_json"] = np.asarray(json.dumps(metadata_payload, sort_keys=True))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with tmp_path.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp_path.replace(out_path)
    return out_path


def load_surrogate_bundle(path: str | Path, *, device: Optional[Any] = None) -> SurrogateBundle:
    """Load a Python-native surrogate bundle saved by `save_surrogate_bundle`."""

    bundle_path = Path(path)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Surrogate bundle not found: {bundle_path}")
    target_device = resolve_jax_device(device)
    with np.load(bundle_path, allow_pickle=False) as npz:
        if "metadata_json" not in npz:
            raise ValueError("Surrogate bundle is missing metadata_json.")
        metadata_payload = json.loads(str(np.asarray(npz["metadata_json"]).item()))
        if int(metadata_payload.get("bundle_version", 0)) > SURROGATE_BUNDLE_VERSION:
            raise ValueError(
                "Surrogate bundle was saved by a newer format version "
                f"{metadata_payload.get('bundle_version')}."
            )
        optional_names = set(metadata_payload.get("optional_arrays", []))
        frozen = _frozen_from_npz(npz, metadata_payload, target_device)

        def optional_array(name: str, dtype: Any) -> Optional[np.ndarray]:
            if name not in optional_names:
                return None
            return np.asarray(npz[name], dtype=dtype).reshape(-1)

        return SurrogateBundle(
            path=str(bundle_path),
            frozen=frozen,
            metadata=dict(metadata_payload.get("metadata", {})),
            validation_rmse=optional_array("validation_rmse", np.float64),
            validation_rmse_residual=optional_array("validation_rmse_residual", np.float64),
            validation_rmse_rom=optional_array("validation_rmse_rom", np.float64),
            validation_improvement=optional_array("validation_improvement", np.float64),
            train_idx=optional_array("train_idx", np.int64),
            val_idx=optional_array("val_idx", np.int64),
            train_theta_ids=optional_array("train_theta_ids", np.int64),
            val_theta_ids=optional_array("val_theta_ids", np.int64),
            test_rmse=optional_array("test_rmse", np.float64),
            test_rmse_residual=optional_array("test_rmse_residual", np.float64),
            test_rmse_rom=optional_array("test_rmse_rom", np.float64),
            test_improvement=optional_array("test_improvement", np.float64),
            test_idx=optional_array("test_idx", np.int64),
            test_theta_ids=optional_array("test_theta_ids", np.int64),
        )


def _checkpoint_array(value: Any, *, dtype: Optional[Any] = None) -> np.ndarray:
    array = np.asarray(value if dtype is None else np.asarray(value, dtype=dtype))
    return np.array(array, copy=True)


def save_batched_surrogate_arrays_checkpoint(
    path: str | Path,
    arrays: BatchedSurrogateRolloutArrays,
    *,
    metadata: Optional[dict[str, object]] = None,
) -> Path:
    """Save fixed-shape SEP/ROM surrogate targets before expensive NN training.

    The checkpoint is intentionally independent of the trained surrogate bundle:
    if training, likelihood evaluation, or HMC fails, the costly SEP targets can be
    loaded and reused without rebuilding the sparse-tree target grid.
    """

    array_summary = summarize_batched_surrogate_arrays(arrays)
    payload = {
        "X": _checkpoint_array(arrays.X),
        "Y": _checkpoint_array(arrays.Y),
        "Y_rom": _checkpoint_array(arrays.Y_rom),
        "theta": _checkpoint_array(arrays.theta),
        "theta_ids": _checkpoint_array(arrays.theta_ids, dtype=np.int64),
        "period_ids": _checkpoint_array(arrays.period_ids, dtype=np.int64),
        "sample_mask": _checkpoint_array(arrays.sample_mask, dtype=bool),
        "theta_success": _checkpoint_array(arrays.theta_success, dtype=bool),
        "theta_stable_periods": _checkpoint_array(arrays.theta_stable_periods, dtype=np.int64),
    }
    metadata_payload = {
        "checkpoint_version": SURROGATE_ARRAY_CHECKPOINT_VERSION,
        "format": "surrogatenn_dsge_batched_surrogate_arrays_npz",
        "metadata": _json_safe({} if metadata is None else metadata),
        "array_summary": _json_safe(array_summary),
    }
    payload["metadata_json"] = np.asarray(json.dumps(metadata_payload, sort_keys=True))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    with tmp_path.open("wb") as handle:
        np.savez_compressed(handle, **payload)
    tmp_path.replace(out_path)
    return out_path


def load_batched_surrogate_arrays_checkpoint(
    path: str | Path,
    *,
    device: Optional[Any] = None,
) -> BatchedSurrogateArraysCheckpoint:
    """Load fixed-shape surrogate target arrays saved by
    :func:`save_batched_surrogate_arrays_checkpoint`.
    """

    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Batched surrogate arrays checkpoint not found: {checkpoint_path}")
    target_device = resolve_jax_device(device)

    def put(array: np.ndarray) -> jax.Array:
        value = jnp.asarray(array)
        return value if target_device is None else jax.device_put(value, target_device)

    required = (
        "X",
        "Y",
        "Y_rom",
        "theta",
        "theta_ids",
        "period_ids",
        "sample_mask",
        "theta_success",
        "theta_stable_periods",
    )
    with np.load(checkpoint_path, allow_pickle=False) as npz:
        missing = [name for name in required if name not in npz]
        if missing:
            raise ValueError(
                "Batched surrogate arrays checkpoint is missing required arrays: "
                + ", ".join(missing)
            )
        if "metadata_json" not in npz:
            raise ValueError("Batched surrogate arrays checkpoint is missing metadata_json.")
        metadata_payload = json.loads(str(np.asarray(npz["metadata_json"]).item()))
        if int(metadata_payload.get("checkpoint_version", 0)) > SURROGATE_ARRAY_CHECKPOINT_VERSION:
            raise ValueError(
                "Batched surrogate arrays checkpoint was saved by a newer format version "
                f"{metadata_payload.get('checkpoint_version')}."
            )
        arrays = BatchedSurrogateRolloutArrays(
            X=put(np.asarray(npz["X"])),
            Y=put(np.asarray(npz["Y"])),
            Y_rom=put(np.asarray(npz["Y_rom"])),
            theta=put(np.asarray(npz["theta"])),
            theta_ids=put(np.asarray(npz["theta_ids"], dtype=np.int64)),
            period_ids=put(np.asarray(npz["period_ids"], dtype=np.int64)),
            sample_mask=put(np.asarray(npz["sample_mask"], dtype=bool)),
            theta_success=put(np.asarray(npz["theta_success"], dtype=bool)),
            theta_stable_periods=put(np.asarray(npz["theta_stable_periods"], dtype=np.int64)),
        )
    summary_payload = metadata_payload.get("array_summary")
    array_summary = dict(summary_payload) if isinstance(summary_payload, dict) else summarize_batched_surrogate_arrays(arrays)
    return BatchedSurrogateArraysCheckpoint(
        path=str(checkpoint_path),
        arrays=arrays,
        metadata=dict(metadata_payload.get("metadata", {})),
        array_summary=array_summary,
    )


def _output_index_array(output_indices: Optional[Sequence[int] | np.ndarray], d_out: int) -> Optional[np.ndarray]:
    if output_indices is None:
        return None
    idx = np.asarray(output_indices, dtype=np.int64).reshape(-1)
    if idx.size < 1:
        raise ValueError("output_indices must contain at least one output row when provided.")
    if np.unique(idx).size != idx.size:
        raise ValueError("output_indices must not contain duplicates.")
    if np.any(idx < 0) or np.any(idx >= d_out):
        raise ValueError(f"output_indices must be zero-based rows in [0, {d_out}), got {idx}.")
    return idx


def _validate_sample_weights(sample_weights: Optional[Any], n_samples: int) -> Optional[np.ndarray]:
    if sample_weights is None:
        return None
    weights = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
    if weights.shape[0] != n_samples:
        raise ValueError(f"sample_weights length mismatch: {weights.shape[0]} vs {n_samples}.")
    if not np.isfinite(weights).all() or np.any(weights < 0.0) or not np.sum(weights) > 0.0:
        raise ValueError("sample_weights must be finite, nonnegative, and have positive sum.")
    return weights


def _rmse_per_dim(error: np.ndarray) -> np.ndarray:
    if error.shape[1] == 0:
        return np.zeros((error.shape[0],), dtype=np.float64)
    return np.sqrt(np.mean(error**2, axis=1))


def _improvement_vs_baseline(model_rmse: np.ndarray, baseline_rmse: np.ndarray) -> np.ndarray:
    improvement = np.full(model_rmse.shape, np.nan, dtype=np.float64)
    nonzero = baseline_rmse > np.sqrt(np.finfo(np.float64).eps)
    improvement[nonzero] = 1.0 - model_rmse[nonzero] / baseline_rmse[nonzero]
    return improvement


def residual_shrinkage_factors(
    predicted_residual: Any,
    target_residual: Any,
    *,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
) -> np.ndarray:
    """Closed-form validation shrinkage for a residual correction.

    For each output row this solves ``min_alpha ||alpha * predicted - target||``
    and clips the result to ``[clip_min, clip_max]``. Because ``alpha=0`` is in
    the default interval, the calibration objective can always recover the ROM
    baseline; a bad correction is shrunk back toward zero.
    """

    pred = np.asarray(predicted_residual, dtype=np.float64)
    target = np.asarray(target_residual, dtype=np.float64)
    if pred.ndim != 2 or target.ndim != 2:
        raise ValueError("predicted_residual and target_residual must be rank-2 arrays.")
    if pred.shape != target.shape:
        raise ValueError(f"Residual shape mismatch: {pred.shape} vs {target.shape}.")
    if pred.shape[1] < 1:
        raise ValueError("At least one calibration sample is required.")
    if not np.isfinite(pred).all() or not np.isfinite(target).all():
        raise ValueError("Residual calibration arrays must be finite.")
    lower = float(clip_min)
    upper = float(clip_max)
    if not np.isfinite(lower) or not np.isfinite(upper) or lower < 0.0 or upper < lower:
        raise ValueError(f"Invalid shrinkage clipping interval [{clip_min}, {clip_max}].")

    denom = np.sum(pred * pred, axis=1)
    numer = np.sum(pred * target, axis=1)
    eps = np.sqrt(np.finfo(np.float64).eps)
    raw = np.zeros((pred.shape[0],), dtype=np.float64)
    active = denom > eps
    raw[active] = numer[active] / denom[active]
    return np.clip(raw, lower, upper)


def train_surrogate_from_dataset(
    dataset: SurrogateDataset,
    *,
    architecture: str = "resnet",
    rom_residual: bool = False,
    calibrate_residual_shrinkage: bool = True,
    output_indices: Optional[Sequence[int] | np.ndarray] = None,
    validation_fraction: float = 0.10,
    test_fraction: float = 0.0,
    split_by_theta: bool = False,
    only_full_success: bool = False,
    seed: int = 1,
    sample_weights: Optional[Any] = None,
    d_hidden: int = 128,
    d_hidden2: Optional[int] = 64,
    n_blocks: int = 3,
    nepoch: Optional[int] = None,
    eta_init: float = 1e-3,
    batch_size: Optional[int] = None,
    weight_decay: float = 1e-5,
    clip_norm: float = 5.0,
    activation: str = "silu",
    device: Optional[Any] = None,
    train_dtype: Any = np.float64,
) -> SurrogateTrainingResult:
    """Train an MLP or ResNet surrogate from a `SurrogateDataset`.

    If `rom_residual=True`, training targets are `dataset.Y - dataset.Y_rom` and
    validation reports both residual RMSE and reconstructed full-output RMSE. If
    validation samples are available, the deployed residual is calibrated by a
    per-output shrinkage factor in ``[0, 1]`` by default; zero shrinkage exactly
    recovers the ROM baseline.
    """

    arch = str(architecture).strip().lower()
    if arch not in {"mlp", "resnet"}:
        raise ValueError(f"architecture must be 'mlp' or 'resnet', got {architecture!r}.")
    if rom_residual and dataset.Y_rom is None:
        raise ValueError("rom_residual=True requires dataset.Y_rom.")

    out_idx = _output_index_array(output_indices, dataset.Y.shape[0])
    Y_full = dataset.Y if out_idx is None else dataset.Y[out_idx, :]
    Y_rom = None if dataset.Y_rom is None else (dataset.Y_rom if out_idx is None else dataset.Y_rom[out_idx, :])
    Y_target = Y_full - Y_rom if rom_residual else Y_full
    if not np.isfinite(Y_target).all():
        raise ValueError("Training targets contain non-finite values after preprocessing.")

    split = split_surrogate_dataset(
        dataset,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        split_by_theta=split_by_theta,
        only_full_success=only_full_success,
        seed=seed,
    )
    weights = _validate_sample_weights(sample_weights, dataset.n_samples)
    train_weights = None if weights is None else weights[split.train_idx]
    epochs = int(nepoch) if nepoch is not None else (600 if arch == "resnet" else 400)
    target_device = resolve_jax_device(device)
    training_dtype = normalize_training_dtype(train_dtype)

    X_train = dataset.X[:, split.train_idx]
    Y_train = Y_target[:, split.train_idx]
    effective_batch_size = min(
        int(batch_size) if batch_size is not None else min(512, max(32, split.train_size // 20)),
        split.train_size,
    )
    training_loop = "full_batch_scan" if effective_batch_size >= split.train_size else "epoch_scan"
    if arch == "resnet":
        d_theta = int(dataset.theta.shape[0])
        if d_theta <= 0:
            raise ValueError("ResNet architecture requires at least one theta parameter.")
        frozen: FrozenMLP | FrozenResNet = train_resnet(
            X_train,
            Y_train,
            d_theta=d_theta,
            d_hidden=d_hidden,
            n_blocks=n_blocks,
            nepoch=epochs,
            eta_init=eta_init,
            batch_size=batch_size,
            seed=seed,
            weight_decay=weight_decay,
            clip_norm=clip_norm,
            sample_weights=train_weights,
            device=target_device,
            train_dtype=training_dtype,
        )
    else:
        frozen = train_mlp(
            X_train,
            Y_train,
            d_hidden=d_hidden,
            d_hidden2=d_hidden2,
            nepoch=epochs,
            eta_init=eta_init,
            batch_size=batch_size,
            seed=seed,
            weight_decay=weight_decay,
            clip_norm=clip_norm,
            activation=activation,
            sample_weights=train_weights,
            device=target_device,
            train_dtype=training_dtype,
        )

    validation: Optional[SurrogateValidationResult] = None
    validation_rmse: Optional[np.ndarray] = None
    validation_rmse_residual: Optional[np.ndarray] = None
    validation_rmse_rom: Optional[np.ndarray] = None
    validation_improvement: Optional[np.ndarray] = None
    residual_shrinkage: Optional[np.ndarray] = None
    if split.val_idx.size:
        X_val = dataset.X[:, split.val_idx]
        Y_val_target = Y_target[:, split.val_idx]
        Y_pred_target = np.asarray(predict_frozen_batch(frozen, X_val), dtype=np.float64)
        if rom_residual and bool(calibrate_residual_shrinkage):
            residual_shrinkage = residual_shrinkage_factors(Y_pred_target, Y_val_target)
            frozen = scale_frozen_output(frozen, residual_shrinkage)
            Y_pred_target = np.asarray(predict_frozen_batch(frozen, X_val), dtype=np.float64)
        validation_rmse_residual = _rmse_per_dim(Y_pred_target - Y_val_target)
        if rom_residual:
            assert Y_rom is not None
            Y_rom_val = Y_rom[:, split.val_idx]
            Y_full_val = Y_full[:, split.val_idx]
            validation_rmse = _rmse_per_dim(Y_pred_target + Y_rom_val - Y_full_val)
            validation_rmse_rom = _rmse_per_dim(Y_rom_val - Y_full_val)
            validation_improvement = _improvement_vs_baseline(validation_rmse, validation_rmse_rom)
            validation = validate_surrogate(frozen, X_val, Y_val_target, Y_rom=np.zeros_like(Y_val_target))
        else:
            validation_rmse = validation_rmse_residual
            if Y_rom is None:
                validation = validate_surrogate(frozen, X_val, Y_val_target)
            else:
                Y_rom_val = Y_rom[:, split.val_idx]
                Y_full_val = Y_full[:, split.val_idx]
                validation_rmse_rom = _rmse_per_dim(Y_rom_val - Y_full_val)
                validation_improvement = _improvement_vs_baseline(validation_rmse, validation_rmse_rom)
                validation = validate_surrogate(frozen, X_val, Y_val_target, Y_rom=Y_rom_val)

    test_rmse: Optional[np.ndarray] = None
    test_rmse_residual: Optional[np.ndarray] = None
    test_rmse_rom: Optional[np.ndarray] = None
    test_improvement: Optional[np.ndarray] = None
    if split.test_idx.size:
        X_test = dataset.X[:, split.test_idx]
        Y_test_target = Y_target[:, split.test_idx]
        Y_test_pred = np.asarray(predict_frozen_batch(frozen, X_test), dtype=np.float64)
        test_rmse_residual = _rmse_per_dim(Y_test_pred - Y_test_target)
        if rom_residual:
            assert Y_rom is not None
            Y_rom_test = Y_rom[:, split.test_idx]
            Y_full_test = Y_full[:, split.test_idx]
            test_rmse = _rmse_per_dim(Y_test_pred + Y_rom_test - Y_full_test)
            test_rmse_rom = _rmse_per_dim(Y_rom_test - Y_full_test)
            test_improvement = _improvement_vs_baseline(test_rmse, test_rmse_rom)
        else:
            test_rmse = test_rmse_residual
            if Y_rom is not None:
                Y_rom_test = Y_rom[:, split.test_idx]
                Y_full_test = Y_full[:, split.test_idx]
                test_rmse_rom = _rmse_per_dim(Y_rom_test - Y_full_test)
                test_improvement = _improvement_vs_baseline(test_rmse, test_rmse_rom)

    metadata: dict[str, object] = {
        "architecture": arch,
        "target_mode": dataset.target_mode,
        "rom_residual": bool(rom_residual),
        "validation_split": "held-out parameter vectors" if split_by_theta else "random samples",
        "train_size": split.train_size,
        "val_size": split.val_size,
        "test_size": split.test_size,
        "test_split": "untouched held-out parameter vectors" if split_by_theta else "untouched random samples",
        "train_theta_ids": (
            None if split.train_theta_ids is None else split.train_theta_ids.tolist()
        ),
        "val_theta_ids": None if split.val_theta_ids is None else split.val_theta_ids.tolist(),
        "test_theta_ids": (
            None if split.test_theta_ids is None else split.test_theta_ids.tolist()
        ),
        "jax_backend": jax.default_backend(),
        "jax_device": None if target_device is None else str(target_device),
        "jax_device_platform": None if target_device is None else str(target_device.platform),
        "train_dtype": str(np.dtype(training_dtype)),
        "training_loop": training_loop,
        "training_batch_size": int(effective_batch_size),
        "theta_names": dataset.theta_names,
        "output_indices": None if out_idx is None else out_idx.copy(),
        "residual_shrinkage_calibrated": bool(rom_residual and residual_shrinkage is not None),
        "residual_shrinkage": None if residual_shrinkage is None else residual_shrinkage.copy(),
    }
    if arch == "resnet":
        metadata["d_theta"] = int(dataset.theta.shape[0])
        metadata["n_blocks"] = int(n_blocks)
    return SurrogateTrainingResult(
        frozen=frozen,
        architecture=arch,
        split=split,
        validation=validation,
        validation_rmse=validation_rmse,
        validation_rmse_residual=validation_rmse_residual,
        validation_rmse_rom=validation_rmse_rom,
        validation_improvement=validation_improvement,
        target_is_residual=bool(rom_residual),
        output_indices=out_idx,
        metadata=metadata,
        test_rmse=test_rmse,
        test_rmse_residual=test_rmse_residual,
        test_rmse_rom=test_rmse_rom,
        test_improvement=test_improvement,
    )


def train_surrogate_from_batched_arrays_jax(
    arrays: BatchedSurrogateRolloutArrays,
    *,
    architecture: str = "resnet",
    rom_residual: bool = False,
    calibrate_residual_shrinkage: bool = True,
    output_indices: Optional[Sequence[int] | np.ndarray] = None,
    only_full_success: bool = False,
    validation_fraction: float = 0.0,
    test_fraction: float = 0.0,
    split_by_theta: bool = False,
    seed: int = 1,
    sample_weights: Optional[Any] = None,
    d_hidden: int = 128,
    d_hidden2: Optional[int] = 64,
    n_blocks: int = 3,
    nepoch: Optional[int] = None,
    eta_init: float = 1e-3,
    batch_size: Optional[int] = None,
    weight_decay: float = 1e-5,
    clip_norm: float = 5.0,
    activation: str = "silu",
    device: Optional[Any] = None,
    train_dtype: Any = np.float64,
) -> SurrogateTrainingResult:
    """Train directly from fixed-shape JAX rollout arrays.

    Failed SEP branches are represented by ``arrays.sample_mask=False`` and are
    assigned zero weight. Held-out validation samples are also assigned zero
    training weight, so the tensors can stay fixed-shape on the selected JAX
    device while still producing validation RMSE/improvement diagnostics.
    """

    arch = str(architecture).strip().lower()
    if arch not in {"mlp", "resnet"}:
        raise ValueError(f"architecture must be 'mlp' or 'resnet', got {architecture!r}.")

    n_samples_total = int(arrays.X.shape[1])
    if int(arrays.Y.shape[1]) != n_samples_total or int(arrays.Y_rom.shape[1]) != n_samples_total:
        raise ValueError("Batched rollout X/Y/Y_rom arrays must have the same sample count.")
    if int(arrays.sample_mask.shape[0]) != n_samples_total:
        raise ValueError("Batched rollout sample_mask must have one entry per sample.")
    if int(arrays.theta_ids.shape[0]) != n_samples_total or int(arrays.period_ids.shape[0]) != n_samples_total:
        raise ValueError("Batched rollout theta_ids and period_ids must have one entry per sample.")

    out_idx = _output_index_array(output_indices, int(arrays.Y.shape[0]))
    y_full = arrays.Y if out_idx is None else jnp.take(arrays.Y, jnp.asarray(out_idx, dtype=jnp.int32), axis=0)
    y_rom = arrays.Y_rom if out_idx is None else jnp.take(arrays.Y_rom, jnp.asarray(out_idx, dtype=jnp.int32), axis=0)
    y_target = y_full - y_rom if rom_residual else y_full

    theta_ids = np.asarray(arrays.theta_ids, dtype=np.int64).reshape(-1)
    split = split_batched_surrogate_arrays(
        arrays,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        split_by_theta=split_by_theta,
        only_full_success=only_full_success,
        seed=seed,
    )
    weights = np.zeros((n_samples_total,), dtype=np.float64)
    weights[split.train_idx] = 1.0
    if sample_weights is not None:
        weights *= _validate_sample_weights(sample_weights, n_samples_total)
    if not np.sum(weights) > 0.0:
        raise ValueError("No positive-weight samples remain after applying the batched rollout mask/split.")

    epochs = int(nepoch) if nepoch is not None else (600 if arch == "resnet" else 400)
    target_device = resolve_jax_device(device)
    training_dtype = normalize_training_dtype(train_dtype)
    effective_batch_size = min(
        int(batch_size) if batch_size is not None else min(512, max(32, split.train_size // 20)),
        n_samples_total,
    )
    training_loop = "full_batch_scan" if effective_batch_size >= n_samples_total else "epoch_scan"
    if arch == "resnet":
        d_theta = int(arrays.theta.shape[0])
        if d_theta <= 0:
            raise ValueError("ResNet architecture requires at least one theta parameter.")
        frozen: FrozenMLP | FrozenResNet = train_resnet(
            arrays.X,
            y_target,
            d_theta=d_theta,
            d_hidden=d_hidden,
            n_blocks=n_blocks,
            nepoch=epochs,
            eta_init=eta_init,
            batch_size=batch_size,
            seed=seed,
            weight_decay=weight_decay,
            clip_norm=clip_norm,
            sample_weights=weights,
            device=target_device,
            train_dtype=training_dtype,
        )
    else:
        frozen = train_mlp(
            arrays.X,
            y_target,
            d_hidden=d_hidden,
            d_hidden2=d_hidden2,
            nepoch=epochs,
            eta_init=eta_init,
            batch_size=batch_size,
            seed=seed,
            weight_decay=weight_decay,
            clip_norm=clip_norm,
            activation=activation,
            sample_weights=weights,
            device=target_device,
            train_dtype=training_dtype,
        )

    validation: Optional[SurrogateValidationResult] = None
    validation_rmse: Optional[np.ndarray] = None
    validation_rmse_residual: Optional[np.ndarray] = None
    validation_rmse_rom: Optional[np.ndarray] = None
    validation_improvement: Optional[np.ndarray] = None
    residual_shrinkage: Optional[np.ndarray] = None
    if split.val_idx.size:
        X_val = arrays.X[:, split.val_idx]
        Y_val_target = np.asarray(y_target[:, split.val_idx], dtype=np.float64)
        Y_pred_target = np.asarray(predict_frozen_batch(frozen, X_val), dtype=np.float64)
        if rom_residual and bool(calibrate_residual_shrinkage):
            residual_shrinkage = residual_shrinkage_factors(Y_pred_target, Y_val_target)
            frozen = scale_frozen_output(frozen, residual_shrinkage)
            Y_pred_target = np.asarray(predict_frozen_batch(frozen, X_val), dtype=np.float64)
        validation_rmse_residual = _rmse_per_dim(Y_pred_target - Y_val_target)
        if rom_residual:
            Y_rom_val = np.asarray(y_rom[:, split.val_idx], dtype=np.float64)
            Y_full_val = np.asarray(y_full[:, split.val_idx], dtype=np.float64)
            validation_rmse = _rmse_per_dim(Y_pred_target + Y_rom_val - Y_full_val)
            validation_rmse_rom = _rmse_per_dim(Y_rom_val - Y_full_val)
            validation_improvement = _improvement_vs_baseline(validation_rmse, validation_rmse_rom)
            validation = validate_surrogate(frozen, X_val, Y_val_target, Y_rom=np.zeros_like(Y_val_target))
        else:
            validation_rmse = validation_rmse_residual
            validation = validate_surrogate(frozen, X_val, Y_val_target)

    test_rmse: Optional[np.ndarray] = None
    test_rmse_residual: Optional[np.ndarray] = None
    test_rmse_rom: Optional[np.ndarray] = None
    test_improvement: Optional[np.ndarray] = None
    if split.test_idx.size:
        X_test = arrays.X[:, split.test_idx]
        Y_test_target = np.asarray(y_target[:, split.test_idx], dtype=np.float64)
        Y_test_pred = np.asarray(predict_frozen_batch(frozen, X_test), dtype=np.float64)
        test_rmse_residual = _rmse_per_dim(Y_test_pred - Y_test_target)
        if rom_residual:
            Y_rom_test = np.asarray(y_rom[:, split.test_idx], dtype=np.float64)
            Y_full_test = np.asarray(y_full[:, split.test_idx], dtype=np.float64)
            test_rmse = _rmse_per_dim(Y_test_pred + Y_rom_test - Y_full_test)
            test_rmse_rom = _rmse_per_dim(Y_rom_test - Y_full_test)
            test_improvement = _improvement_vs_baseline(test_rmse, test_rmse_rom)
        else:
            test_rmse = test_rmse_residual

    metadata: dict[str, object] = {
        "architecture": arch,
        "target_mode": "batched_jax",
        "rom_residual": bool(rom_residual),
        "validation_split": "held-out parameter vectors" if split_by_theta else "random samples",
        "train_size": split.train_size,
        "val_size": split.val_size,
        "test_size": split.test_size,
        "test_split": "untouched held-out parameter vectors" if split_by_theta else "untouched random samples",
        "train_theta_ids": (
            None if split.train_theta_ids is None else split.train_theta_ids.tolist()
        ),
        "val_theta_ids": None if split.val_theta_ids is None else split.val_theta_ids.tolist(),
        "test_theta_ids": (
            None if split.test_theta_ids is None else split.test_theta_ids.tolist()
        ),
        "n_samples_total": n_samples_total,
        "masked_sample_count": int(np.count_nonzero(weights <= 0.0)),
        "jax_backend": jax.default_backend(),
        "jax_device": None if target_device is None else str(target_device),
        "jax_device_platform": None if target_device is None else str(target_device.platform),
        "train_dtype": str(np.dtype(training_dtype)),
        "training_loop": training_loop,
        "training_batch_size": int(effective_batch_size),
        "output_indices": None if out_idx is None else out_idx.copy(),
        "residual_shrinkage_calibrated": bool(rom_residual and residual_shrinkage is not None),
        "residual_shrinkage": None if residual_shrinkage is None else residual_shrinkage.copy(),
    }
    if arch == "resnet":
        metadata["d_theta"] = int(arrays.theta.shape[0])
        metadata["n_blocks"] = int(n_blocks)

    return SurrogateTrainingResult(
        frozen=frozen,
        architecture=arch,
        split=split,
        validation=validation,
        validation_rmse=validation_rmse,
        validation_rmse_residual=validation_rmse_residual,
        validation_rmse_rom=validation_rmse_rom,
        validation_improvement=validation_improvement,
        target_is_residual=bool(rom_residual),
        output_indices=out_idx,
        metadata=metadata,
        test_rmse=test_rmse,
        test_rmse_residual=test_rmse_residual,
        test_rmse_rom=test_rmse_rom,
        test_improvement=test_improvement,
    )


def fit_surrogate_pipeline_from_batched_arrays_jax(
    arrays: BatchedSurrogateRolloutArrays,
    *,
    architecture: str = "resnet",
    rom_residual: bool = True,
    calibrate_residual_shrinkage: bool = True,
    output_indices: Optional[Sequence[int] | np.ndarray] = None,
    only_full_success: bool = False,
    validation_fraction: float = 0.0,
    test_fraction: float = 0.0,
    split_by_theta: bool = False,
    train_seed: int = 1,
    sample_weights: Optional[Any] = None,
    d_hidden: int = 128,
    d_hidden2: Optional[int] = 64,
    n_blocks: int = 3,
    nepoch: Optional[int] = None,
    eta_init: float = 1e-3,
    batch_size: Optional[int] = None,
    weight_decay: float = 1e-5,
    clip_norm: float = 5.0,
    activation: str = "silu",
    device: Optional[Any] = None,
    train_dtype: Any = np.float64,
    bundle_path: Optional[str | Path] = None,
    bundle_metadata: Optional[dict[str, object]] = None,
) -> BatchedSurrogatePipelineResult:
    """Train a surrogate from fixed-shape JAX arrays without CPU compaction."""

    array_summary = summarize_batched_surrogate_arrays(arrays)
    training = train_surrogate_from_batched_arrays_jax(
        arrays,
        architecture=architecture,
        rom_residual=rom_residual,
        calibrate_residual_shrinkage=calibrate_residual_shrinkage,
        output_indices=output_indices,
        only_full_success=only_full_success,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        split_by_theta=split_by_theta,
        seed=train_seed,
        sample_weights=sample_weights,
        d_hidden=d_hidden,
        d_hidden2=d_hidden2,
        n_blocks=n_blocks,
        nepoch=nepoch,
        eta_init=eta_init,
        batch_size=batch_size,
        weight_decay=weight_decay,
        clip_norm=clip_norm,
        activation=activation,
        device=device,
        train_dtype=train_dtype,
    )
    saved_path: Optional[Path] = None
    if bundle_path is not None:
        metadata = {
            "pipeline": "fit_surrogate_pipeline_from_batched_arrays_jax",
            "array_summary": array_summary,
        }
        if bundle_metadata is not None:
            metadata.update(bundle_metadata)
        saved_path = save_surrogate_bundle(bundle_path, training, metadata=metadata)
    return BatchedSurrogatePipelineResult(
        arrays=arrays,
        array_summary=array_summary,
        training=training,
        bundle_path=saved_path,
    )


def fit_surrogate_pipeline_from_batched_sep_jax(
    states: Any,
    shocks: Any,
    theta_design: Any,
    rom_obs: Any,
    rom_state_next: Any,
    sep_solution: BatchedSEPSolution,
    observable_indices: Sequence[int],
    *,
    target_mode: str = "fom_full",
    min_stable_periods: int = 1,
    require_accepted: bool = True,
    architecture: str = "resnet",
    rom_residual: bool = True,
    calibrate_residual_shrinkage: bool = True,
    output_indices: Optional[Sequence[int] | np.ndarray] = None,
    only_full_success: bool = False,
    validation_fraction: float = 0.0,
    test_fraction: float = 0.0,
    split_by_theta: bool = False,
    train_seed: int = 1,
    sample_weights: Optional[Any] = None,
    d_hidden: int = 128,
    d_hidden2: Optional[int] = 64,
    n_blocks: int = 3,
    nepoch: Optional[int] = None,
    eta_init: float = 1e-3,
    batch_size: Optional[int] = None,
    weight_decay: float = 1e-5,
    clip_norm: float = 5.0,
    activation: str = "silu",
    device: Optional[Any] = None,
    train_dtype: Any = np.float64,
    bundle_path: Optional[str | Path] = None,
    bundle_metadata: Optional[dict[str, object]] = None,
) -> BatchedSurrogatePipelineResult:
    """Build SEP FOM targets and train a surrogate on a JAX device.

    This is the GPU-oriented pipeline for fixed-shape batched SEP output. It
    does not compact valid samples to a host ``SurrogateDataset``; rejected SEP
    draws and non-finite stable suffixes remain represented by masks.
    """

    arrays = build_surrogate_residual_arrays_from_batched_sep_jax(
        states,
        shocks,
        theta_design,
        rom_obs,
        rom_state_next,
        sep_solution,
        observable_indices,
        target_mode=target_mode,
        min_stable_periods=min_stable_periods,
        require_accepted=require_accepted,
    )
    return fit_surrogate_pipeline_from_batched_arrays_jax(
        arrays,
        architecture=architecture,
        rom_residual=rom_residual,
        calibrate_residual_shrinkage=calibrate_residual_shrinkage,
        output_indices=output_indices,
        only_full_success=only_full_success,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        split_by_theta=split_by_theta,
        train_seed=train_seed,
        sample_weights=sample_weights,
        d_hidden=d_hidden,
        d_hidden2=d_hidden2,
        n_blocks=n_blocks,
        nepoch=nepoch,
        eta_init=eta_init,
        batch_size=batch_size,
        weight_decay=weight_decay,
        clip_norm=clip_norm,
        activation=activation,
        device=device,
        train_dtype=train_dtype,
        bundle_path=bundle_path,
        bundle_metadata=bundle_metadata,
    )


def fit_surrogate_pipeline(
    rom_predict: PredictTupleFn,
    fom_predict: PredictTupleFn,
    initial_state: Any,
    shocks: Any,
    theta_design: Any,
    *,
    target_mode: str = "fom_obs",
    samples_per_theta: Optional[int] = None,
    sample_replace: bool = True,
    dataset_seed: int = 0,
    min_stable_periods: int = 1,
    input_names: Sequence[str] = (),
    output_names: Sequence[str] = (),
    architecture: str = "resnet",
    rom_residual: bool = True,
    output_indices: Optional[Sequence[int] | np.ndarray] = None,
    validation_fraction: float = 0.10,
    test_fraction: float = 0.0,
    split_by_theta: bool = False,
    only_full_success: bool = False,
    train_seed: int = 1,
    sample_weights: Optional[Any] = None,
    d_hidden: int = 128,
    d_hidden2: Optional[int] = 64,
    n_blocks: int = 3,
    nepoch: Optional[int] = None,
    eta_init: float = 1e-3,
    batch_size: Optional[int] = None,
    weight_decay: float = 1e-5,
    clip_norm: float = 5.0,
    activation: str = "silu",
    device: Optional[Any] = None,
    train_dtype: Any = np.float64,
    bundle_path: Optional[str | Path] = None,
    bundle_metadata: Optional[dict[str, object]] = None,
) -> SurrogatePipelineResult:
    """Build a ROM/FOM dataset, train a surrogate, and optionally save it.

    This is the supervised-learning counterpart to the SEP/switching pipeline:
    the expensive FOM callback supplies targets, the ROM callback supplies the
    baseline path, and the resulting frozen JAX surrogate can be placed on CPU
    or GPU through `device`.
    """

    dataset = build_surrogate_residual_dataset(
        rom_predict,
        fom_predict,
        initial_state,
        shocks,
        theta_design,
        target_mode=target_mode,
        samples_per_theta=samples_per_theta,
        sample_replace=sample_replace,
        seed=dataset_seed,
        min_stable_periods=min_stable_periods,
        input_names=input_names,
        output_names=output_names,
    )
    dataset_summary = summarize_surrogate_dataset(dataset)
    training = train_surrogate_from_dataset(
        dataset,
        architecture=architecture,
        rom_residual=rom_residual,
        output_indices=output_indices,
        validation_fraction=validation_fraction,
        test_fraction=test_fraction,
        split_by_theta=split_by_theta,
        only_full_success=only_full_success,
        seed=train_seed,
        sample_weights=sample_weights,
        d_hidden=d_hidden,
        d_hidden2=d_hidden2,
        n_blocks=n_blocks,
        nepoch=nepoch,
        eta_init=eta_init,
        batch_size=batch_size,
        weight_decay=weight_decay,
        clip_norm=clip_norm,
        activation=activation,
        device=device,
        train_dtype=train_dtype,
    )
    saved_path: Optional[Path] = None
    if bundle_path is not None:
        metadata = {
            "pipeline": "fit_surrogate_pipeline",
            "dataset_summary": dataset_summary,
        }
        if bundle_metadata is not None:
            metadata.update(bundle_metadata)
        saved_path = save_surrogate_bundle(bundle_path, training, metadata=metadata)
    return SurrogatePipelineResult(
        dataset=dataset,
        dataset_summary=dataset_summary,
        training=training,
        bundle_path=saved_path,
    )
