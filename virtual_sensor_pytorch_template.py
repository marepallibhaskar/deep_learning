"""Auxiliary-only virtual exhaust-pressure sensor; training is opt-in."""

# %% Imports
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


# %% Configuration
FEATURES = ("exhaust_temp", "nox", "o2", "hc", "engine_load", "exhaust_flow")
TARGET = "exhaust_pressure"
MODEL_ORDER = (
    "res_mlp", "mlp", "tiny_cnn", "ridge", "tcn", "gru", "hybrid_residual", "lstm",
    "lstm_attention", "bilstm", "cnn", "cnn_bilstm_attention", "dlinear", "tsmixer",
    "temporal_res_mlp", "compact_tcn",
)
NEURAL_STUDY_MODELS = ("mlp", "temporal_res_mlp", "gru", "lstm", "compact_tcn")
NEURAL_STUDY_FEATURES = ("raw", "compact_temporal")
NON_NEURAL_MODELS = ("ridge", "hybrid_residual", "dlinear")
PROFILES = {
    "tiny": {"preferred": ("res_mlp", "mlp", "tiny_cnn", "ridge"), "window": 3, "width": 4, "epochs": 20, "batch": 8,
             "temporal_windows": (3, 5, 8)},
    "medium": {"preferred": ("tcn", "gru"), "window": 15, "width": 16, "epochs": 75, "batch": 64,
               "temporal_windows": (15, 30)},
    "large": {"preferred": ("lstm_attention", "tcn", "gru", "cnn_bilstm_attention"),
              "window": 30, "width": 32, "epochs": 100, "batch": 128, "temporal_windows": (30, 60)},
}
TEMPORAL_MODELS = ("gru", "tcn")
TEMPORAL_KINDS = ("delta", "roll_mean", "roll_std")
OPTIMIZERS = ("adamw", "adam", "rmsprop", "sgd")
LAGGED_SENSORS = ("engine_load", "exhaust_flow", "exhaust_temp", "exhaust_flow_sq")
FEATURE_SETS = ("legacy", "compare", "raw", "physics", "smoothed_physics",
                "rates", "multi_ema", "lagged_physics", "dynamic_physics", "compact_temporal")
RIDGE_ALPHA_GRID = (0.1, 1.0, 10.0, 100.0)
PROFILE_ROW_LIMITS = {"tiny": 1_000, "medium": 10_000}


def profile_for_rows(row_count):
    """Choose a conservative architecture family from the actual CSV row count."""
    if type(row_count) is not int or row_count < 1:
        raise ValueError("Row count must be a positive integer.")
    if row_count < PROFILE_ROW_LIMITS["tiny"]:
        return "tiny"
    if row_count < PROFILE_ROW_LIMITS["medium"]:
        return "medium"
    return "large"


@dataclass(frozen=True)
class Config:
    profile: str = "auto"
    model_type: str | None = None
    model_subset: tuple[str, ...] | None = None
    compare_all: bool = False
    neural_only: bool = False
    run_training: bool = False
    fine_tune: bool = False
    temporal: bool = False
    physics_features: bool = False
    lag_features: bool = False
    lag_steps: tuple[int, ...] = (1, 2, 3)
    feature_set: str = "legacy"
    tune_ridge_alpha: bool = False
    ridge_alpha: float = 10.0
    seed_repeats: tuple[int, ...] = (42,)
    search: str = "compact"
    optimizer: str = "adamw"
    lr_schedule: str = "none"
    temporal_windows: tuple[int, ...] | None = None
    rolling_window: int = 3
    data_path: str | None = None
    row_limit: int | None = 51
    csv_is_simulated: bool = True
    window_size: int | None = None
    minimum_lookback: int = 0
    hidden_dim: int | None = None
    epochs: int | None = None
    batch_size: int | None = None
    horizons: tuple[int, ...] = (0,)
    selection_horizon: int = 0
    sample_seconds: int = 20
    timestamp_timezone: str = "UTC"
    recording_column: str | None = None
    dropout: float = 0.25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    patience: int = 4
    seed: int = 42
    ridge_design_budget_mb: float = 256
    output_root: str = "artifacts"

    def __post_init__(self):
        if self.profile not in (*PROFILES, "auto") or (self.model_type is not None and self.model_type not in MODEL_ORDER):
            raise ValueError("Choose an implemented profile/backbone; TabPFN, PatchTST and TFT are mention-only.")
        if self.model_type is not None and self.model_subset is not None:
            raise ValueError("Choose model_type or model_subset, not both.")
        if self.model_subset is not None and (not self.model_subset or any(
                name not in MODEL_ORDER for name in self.model_subset)):
            raise ValueError("Model subset must contain implemented model names.")
        if self.neural_only and (self.tune_ridge_alpha or any(
                name in NON_NEURAL_MODELS for name in (self.model_subset or (self.model_type,)))):
            raise ValueError("Neural-only experiments cannot select linear or Ridge-hybrid models or tune Ridge.")
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(f"Feature set must be one of {FEATURE_SETS}.")
        if self.feature_set != "legacy" and not self.temporal:
            raise ValueError("Named feature sets require temporal=True.")
        if self.feature_set != "legacy" and (self.physics_features or self.lag_features):
            raise ValueError("Named feature sets cannot be combined with legacy feature flags.")
        if type(self.tune_ridge_alpha) is not bool or not np.isfinite(self.ridge_alpha) or self.ridge_alpha <= 0:
            raise ValueError("Ridge alpha must be positive and tune_ridge_alpha must be boolean.")
        if not self.seed_repeats or len(set(self.seed_repeats)) != len(self.seed_repeats) or any(
                type(seed) is not int or not 0 <= seed < 2**32 for seed in self.seed_repeats):
            raise ValueError("Seed repeats must be unique nonnegative 32-bit integers.")
        if not self.horizons or self.horizons[0] != 0 or tuple(sorted(set(self.horizons))) != self.horizons:
            raise ValueError("Horizons must include current pressure first and be sorted and unique.")
        if any(type(h) is not int or h < 0 for h in self.horizons):
            raise ValueError("Horizons are nonnegative integer sample offsets.")
        if type(self.selection_horizon) is not int or self.selection_horizon not in self.horizons:
            raise ValueError("The selection horizon must be one of the configured forecast horizons.")
        if any(type(v) is not int or v < 1 for v in (self.window, self.width, self.epoch_budget, self.batch, self.patience, self.sample_seconds)):
            raise ValueError("Context, widths, budgets and sampling interval must be positive integers.")
        if type(self.minimum_lookback) is not int or self.minimum_lookback < 0:
            raise ValueError("Minimum lookback must be a nonnegative integer.")
        if not 0 <= self.dropout < 1 or not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Invalid dropout or learning rate.")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0 or type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Invalid weight decay or seed.")
        if not np.isfinite(self.ridge_design_budget_mb) or self.ridge_design_budget_mb <= 0:
            raise ValueError("Ridge design-memory budget must be positive and finite.")
        if self.row_limit is not None and (type(self.row_limit) is not int or self.row_limit < 1):
            raise ValueError("Row limit must be a positive integer or None.")
        if type(self.rolling_window) is not int or self.rolling_window < 2:
            raise ValueError("Rolling window must be an integer of at least 2 samples.")
        if self.search not in ("compact", "balanced", "extended") or self.optimizer not in OPTIMIZERS \
                or self.lr_schedule not in ("none", "cosine"):
            raise ValueError(f"search: compact/balanced/extended; optimizer: {OPTIMIZERS}; lr_schedule: none/cosine.")
        if self.physics_features and not self.temporal:
            raise ValueError("Physics/EMA features require temporal=True.")
        if self.lag_features and not self.physics_features:
            raise ValueError("Lagged system features require physics_features=True.")
        if not self.lag_steps or tuple(sorted(set(self.lag_steps))) != self.lag_steps or any(
                type(step) is not int or step < 1 for step in self.lag_steps):
            raise ValueError("Lag steps must be sorted, unique positive integers.")
        if self.temporal_windows is not None and (not self.temporal_windows or any(
                type(w) is not int or w < 1 for w in self.temporal_windows)):
            raise ValueError("Temporal windows must be a nonempty tuple of positive integers or None.")

    @property
    def history_rows(self):
        """Extra past rows required by the causal delta/rolling features."""
        if not self.temporal:
            return 0
        if self.feature_set in ("lagged_physics", "dynamic_physics", "compact_temporal"):
            return 2
        if self.feature_set == "rates":
            return 1
        if self.feature_set != "legacy":
            return 0
        rows = [self.rolling_window - 1]
        if self.lag_features:
            rows.append(max(self.lag_steps))
        return max(rows)

    @property
    def lookback(self):
        """First usable origin: window history plus temporal-feature history."""
        return max(self.window - 1 + self.history_rows, self.minimum_lookback)

    @property
    def window_candidates(self):
        if not self.temporal:
            return (self.window,)
        profile = "tiny" if self.profile == "auto" else self.profile
        extra = PROFILES[profile]["temporal_windows"] if self.temporal_windows is None else self.temporal_windows
        return tuple(dict.fromkeys((self.window, *extra)))

    @property
    def window(self):
        profile = "tiny" if self.profile == "auto" else self.profile
        return PROFILES[profile]["window"] if self.window_size is None else self.window_size

    @property
    def width(self):
        profile = "tiny" if self.profile == "auto" else self.profile
        return PROFILES[profile]["width"] if self.hidden_dim is None else self.hidden_dim

    @property
    def epoch_budget(self):
        profile = "tiny" if self.profile == "auto" else self.profile
        return PROFILES[profile]["epochs"] if self.epochs is None else self.epochs

    @property
    def batch(self):
        profile = "tiny" if self.profile == "auto" else self.profile
        return PROFILES[profile]["batch"] if self.batch_size is None else self.batch_size

    @property
    def models(self):
        if self.model_type is not None:
            candidates = (self.model_type,)
        elif self.model_subset is not None:
            candidates = self.model_subset
        else:
            profile = "tiny" if self.profile == "auto" else self.profile
            preferred = PROFILES[profile]["preferred"]
            candidates = (*preferred, *MODEL_ORDER) if self.compare_all else preferred
            if self.temporal:
                candidates = (*candidates, *TEMPORAL_MODELS)
        if self.neural_only:
            return tuple(dict.fromkeys(name for name in candidates if name not in NON_NEURAL_MODELS))
        return tuple(dict.fromkeys((*candidates, "ridge")))


def resolve_config(config, row_count):
    """Resolve the automatic profile before accessing its window or capacity."""
    return replace(config, profile=profile_for_rows(row_count)) if config.profile == "auto" else config


# %% Data and preprocessing
def generate_sample_data(n_rows=50, seed=42):
    """Simulated original schema, not measured automotive validation."""
    if type(n_rows) is not int or n_rows < 1:
        raise ValueError("Sample row count must be a positive integer.")
    rng = np.random.default_rng(seed)
    step = np.arange(n_rows)
    load = 55 + 17 * np.sin(2 * np.pi * step / 150) + 5 * np.sin(2 * np.pi * step / 61)
    load += rng.normal(0, 0.6, n_rows)
    flow = 12 + 0.55 * load + rng.normal(0, 0.35, n_rows)
    temp = 300 + 2.2 * load + rng.normal(0, 1.5, n_rows)
    nox = 70 + 1.5 * load + rng.normal(0, 1.2, n_rows)
    oxygen = 14 - 0.065 * load + rng.normal(0, 0.05, n_rows)
    hc = 4 + 0.10 * load + rng.normal(0, 0.15, n_rows)
    desired = 0.6 + 0.025 * load + 0.0007 * flow**2
    pressure = np.empty(n_rows)
    pressure[0] = desired[0]
    for i in range(1, n_rows):
        pressure[i] = 0.75 * pressure[i - 1] + 0.25 * desired[i] + rng.normal(0, 0.025)
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-06-24 06:59:32", periods=n_rows, freq="20s", tz="UTC"),
        "exhaust_temp": temp, "nox": nox, "o2": oxygen, "hc": hc,
        "engine_load": load, "exhaust_flow": flow, TARGET: pressure,
    })


def data_audit(frame):
    if frame.empty or "timestamp" not in frame:
        raise ValueError("A nonempty CSV with timestamps is required.")
    stamps = pd.to_datetime(frame.timestamp, errors="raise")
    return {
        "rows": len(frame), "columns": list(frame.columns),
        "first_timestamp": str(frame.timestamp.iloc[0]), "last_timestamp": str(frame.timestamp.iloc[-1]),
        "interval_counts_seconds": stamps.diff().dropna().dt.total_seconds().value_counts().to_dict(),
    }


def validate_frame(frame, config, training=True):
    required = {"timestamp", *FEATURES, *([TARGET] if training else [])}
    if frame.empty or frame.columns.duplicated().any() or not required.issubset(frame.columns):
        raise ValueError(f"Require a nonempty, unambiguous CSV with columns {sorted(required)}.")
    result = frame.copy().reset_index(drop=True)
    stamps = pd.to_datetime(result.timestamp, errors="raise")
    if stamps.dt.tz is None:
        stamps = stamps.dt.tz_localize(config.timestamp_timezone, ambiguous="raise", nonexistent="raise")
    result["timestamp"] = stamps.dt.tz_convert("UTC")
    if result.timestamp.isna().any() or not result.timestamp.is_monotonic_increasing or result.timestamp.duplicated().any():
        raise ValueError("Timestamps must be present, unique and increasing; no rows are reordered.")
    same_recording = pd.Series(True, index=result.index)
    if config.recording_column is not None:
        if config.recording_column not in result or result[config.recording_column].isna().any():
            raise ValueError("Declared recording IDs must exist and be complete.")
        same_recording = result[config.recording_column].eq(result[config.recording_column].shift())
    gaps = result.timestamp.diff().dt.total_seconds()
    if not gaps.iloc[1:][same_recording.iloc[1:]].eq(config.sample_seconds).all():
        raise ValueError("Within-recording cadence differs from the declaration. Retain rows and investigate; no interpolation is performed.")
    for column in (*FEATURES, *([TARGET] if training else [])):
        result[column] = pd.to_numeric(result[column], errors="raise")
        if not np.isfinite(result[column]).all():
            raise ValueError(f"{column} has missing/nonfinite values.")
    return result


def physical_columns(smoothed):
    base = [*FEATURES, "exhaust_flow_sq", "flow_sq_temp", "load_flow"]
    if not smoothed:
        return base
    return [*base, *(f"{name}_ema_a{alpha_key}" for alpha_key in ("020", "035", "050")
                     for name in ("engine_load", "exhaust_flow", "exhaust_flow_sq"))]


def input_columns(config):
    if config.feature_set == "compare":
        raise ValueError("The compare feature set is a study mode, not a model input mode.")
    if config.feature_set == "raw":
        return list(FEATURES)
    if config.feature_set in ("physics", "smoothed_physics"):
        return physical_columns(config.feature_set == "smoothed_physics")
    if config.feature_set == "rates":
        return [*FEATURES, "engine_load_delta", "exhaust_temp_delta", "exhaust_flow_delta"]
    if config.feature_set == "multi_ema":
        return ["engine_load", "exhaust_temp", "exhaust_flow",
                "exhaust_flow_sq_ema_a020", "exhaust_flow_sq_ema_a050",
                "engine_load_ema_a020", "engine_load_ema_a050"]
    if config.feature_set == "lagged_physics":
        return ["engine_load", "exhaust_temp", "exhaust_flow_sq", "flow_sq_temp",
                "exhaust_flow_sq_lag1", "exhaust_flow_sq_lag2",
                "flow_sq_temp_lag1", "flow_sq_temp_lag2"]
    if config.feature_set == "compact_temporal":
        return [*FEATURES, "engine_load_delta", "exhaust_flow_sq_ema_a020",
                "exhaust_flow_sq_ema_a050", "exhaust_flow_sq_lag1", "flow_sq_temp_lag2"]
    if config.feature_set == "dynamic_physics":
        return [
            *FEATURES, "engine_load_delta", "exhaust_temp_delta", "exhaust_flow_delta",
            "exhaust_flow_sq_ema_a020", "exhaust_flow_sq_ema_a050",
            "engine_load_ema_a020", "engine_load_ema_a050",
            "exhaust_flow_sq_lag1", "exhaust_flow_sq_lag2",
            "flow_sq_temp_lag1", "flow_sq_temp_lag2",
        ]
    if not config.temporal:
        return list(FEATURES)
    if config.physics_features:
        columns = physical_columns(smoothed=True)
        if config.lag_features:
            columns.extend(f"{name}_lag{lag}" for name in LAGGED_SENSORS for lag in config.lag_steps)
        return columns
    return [*FEATURES, *(f"{column}_{kind}" for kind in TEMPORAL_KINDS for column in FEATURES)]


def engineer_inputs(frame, config):
    """Causal temporal features from auxiliary sensors only; row t never uses rows after t or pressure."""
    if config.feature_set == "compare":
        raise ValueError("The compare feature set is a study mode, not a model input mode.")
    base = frame[list(FEATURES)].astype(np.float64)
    if config.feature_set == "raw":
        return base
    if config.feature_set in ("rates", "multi_ema", "lagged_physics"):
        keys = (frame[config.recording_column].to_numpy() if config.recording_column is not None
                else np.zeros(len(frame), dtype=int))
        flow_sq = base.exhaust_flow.pow(2)
        flow_sq_temp = flow_sq * base.exhaust_temp
        if config.feature_set == "rates":
            differences = base[["engine_load", "exhaust_temp", "exhaust_flow"]].groupby(
                keys, sort=False).diff()
            differences.columns = ["engine_load_delta", "exhaust_temp_delta", "exhaust_flow_delta"]
            return pd.concat([base, differences], axis=1)[input_columns(config)]
        if config.feature_set == "multi_ema":
            features = base[["engine_load", "exhaust_temp", "exhaust_flow"]].copy()
            for alpha_key, alpha in (("020", 0.2), ("050", 0.5)):
                features[f"exhaust_flow_sq_ema_a{alpha_key}"] = flow_sq.groupby(
                    keys, sort=False).transform(lambda values: values.ewm(alpha=alpha, adjust=False).mean())
                features[f"engine_load_ema_a{alpha_key}"] = base.engine_load.groupby(
                    keys, sort=False).transform(lambda values: values.ewm(alpha=alpha, adjust=False).mean())
            return features[input_columns(config)]
        features = pd.DataFrame({
            "engine_load": base.engine_load, "exhaust_temp": base.exhaust_temp,
            "exhaust_flow_sq": flow_sq, "flow_sq_temp": flow_sq_temp,
        }, index=base.index)
        for name, series in (("exhaust_flow_sq", flow_sq), ("flow_sq_temp", flow_sq_temp)):
            for lag in (1, 2):
                features[f"{name}_lag{lag}"] = series.groupby(keys, sort=False).shift(lag)
        return features[input_columns(config)]
    if config.feature_set in ("dynamic_physics", "compact_temporal"):
        keys = (frame[config.recording_column].to_numpy() if config.recording_column is not None
                else np.zeros(len(frame), dtype=int))
        flow_sq = base.exhaust_flow.pow(2)
        flow_sq_temp = flow_sq * base.exhaust_temp
        parts = [
            base,
            base[["engine_load", "exhaust_temp", "exhaust_flow"]]
            .groupby(keys, sort=False).diff().set_axis(
                ["engine_load_delta", "exhaust_temp_delta", "exhaust_flow_delta"], axis=1),
        ]
        dynamics = pd.DataFrame(index=base.index)
        for alpha_key, alpha in (("020", 0.2), ("050", 0.5)):
            dynamics[f"exhaust_flow_sq_ema_a{alpha_key}"] = flow_sq.groupby(
                keys, sort=False).transform(lambda values: values.ewm(alpha=alpha, adjust=False).mean())
            dynamics[f"engine_load_ema_a{alpha_key}"] = base.engine_load.groupby(
                keys, sort=False).transform(lambda values: values.ewm(alpha=alpha, adjust=False).mean())
        for name, series in (("exhaust_flow_sq", flow_sq), ("flow_sq_temp", flow_sq_temp)):
            for lag in (1, 2):
                dynamics[f"{name}_lag{lag}"] = series.groupby(keys, sort=False).shift(lag)
        return pd.concat([*parts, dynamics], axis=1)[input_columns(config)]
    if config.feature_set in ("physics", "smoothed_physics"):
        keys = (frame[config.recording_column].to_numpy() if config.recording_column is not None
                else np.zeros(len(frame), dtype=int))
        flow_sq = base.exhaust_flow.pow(2).rename("exhaust_flow_sq")
        physical = pd.DataFrame({
            "exhaust_flow_sq": flow_sq,
            "flow_sq_temp": flow_sq * base.exhaust_temp,
            "load_flow": base.engine_load * base.exhaust_flow,
        }, index=base.index)
        if config.feature_set == "smoothed_physics":
            for alpha_key, alpha in (("020", 0.2), ("035", 0.35), ("050", 0.5)):
                for name, series in (("engine_load", base.engine_load),
                                     ("exhaust_flow", base.exhaust_flow),
                                     ("exhaust_flow_sq", flow_sq)):
                    physical[f"{name}_ema_a{alpha_key}"] = series.groupby(
                        keys, sort=False).transform(
                            lambda values: values.ewm(alpha=alpha, adjust=False).mean())
        return pd.concat([base, physical], axis=1)[input_columns(config)]
    if not config.temporal:
        return base
    keys = (frame[config.recording_column].to_numpy() if config.recording_column is not None
            else np.zeros(len(frame), dtype=int))
    grouped = base.groupby(keys, sort=False)
    if config.physics_features:
        flow_sq = base.exhaust_flow.pow(2).rename("exhaust_flow_sq")
        physical = pd.DataFrame({
            "exhaust_flow_sq": flow_sq,
            "flow_sq_temp": flow_sq * base.exhaust_temp,
            "load_flow": base.engine_load * base.exhaust_flow,
        }, index=base.index)
        alphas = {"020": 0.2, "035": 0.35, "050": 0.5}
        for alpha_key, alpha in alphas.items():
            for name, series in (("engine_load", base.engine_load),
                                 ("exhaust_flow", base.exhaust_flow),
                                 ("exhaust_flow_sq", flow_sq)):
                physical[f"{name}_ema_a{alpha_key}"] = series.groupby(keys, sort=False).transform(
                    lambda values: values.ewm(alpha=alpha, adjust=False).mean())
        if config.lag_features:
            lag_sources = {
                "engine_load": base.engine_load,
                "exhaust_flow": base.exhaust_flow,
                "exhaust_temp": base.exhaust_temp,
                "exhaust_flow_sq": flow_sq,
            }
            for name, series in lag_sources.items():
                for lag in config.lag_steps:
                    physical[f"{name}_lag{lag}"] = series.groupby(keys, sort=False).shift(lag)
        return pd.concat([base, physical], axis=1)[input_columns(config)]
    k = config.rolling_window
    parts = [base, grouped.diff().add_suffix("_delta"),
             grouped.transform(lambda s: s.rolling(k).mean()).add_suffix("_roll_mean"),
             grouped.transform(lambda s: s.rolling(k).std(ddof=0)).add_suffix("_roll_std")]
    return pd.concat(parts, axis=1)[input_columns(config)]


def forecast_origins(frame, config, labelled=True):
    stop = len(frame) - (max(config.horizons) if labelled else 0)
    origins = np.arange(config.lookback, stop, dtype=int)
    if config.recording_column is not None:
        groups = frame[config.recording_column].to_numpy()
        extra = max(config.horizons) if labelled else 0
        origins = np.asarray([o for o in origins if np.all(
            groups[o - config.lookback:o + extra + 1] == groups[o])], dtype=int)
    if not len(origins):
        raise ValueError("Insufficient within-recording history and labels.")
    return origins


class WindowDataset(Dataset):
    """Construct histories on demand instead of copying an N x window x sensors tensor."""

    def __init__(self, values, origins, window, targets=None, horizons=(0,)):
        values, origins = np.asarray(values, dtype=np.float32), np.asarray(origins)
        horizons = np.asarray(horizons)
        if values.ndim != 2 or values.shape[1] < len(FEATURES):
            raise ValueError("Window data must contain the six auxiliary sensors (plus optional temporal features).")
        if type(window) is not int or window < 1:
            raise ValueError("Window size must be a positive integer.")
        if origins.ndim != 1 or not len(origins) or not np.issubdtype(origins.dtype, np.integer):
            raise ValueError("Window origins must be a nonempty integer vector.")
        if origins.min() < window - 1 or origins.max() >= len(values):
            raise ValueError("Window origins fall outside available history.")
        if horizons.ndim != 1 or not len(horizons) or not np.issubdtype(horizons.dtype, np.integer) or horizons.min() < 0:
            raise ValueError("Horizons must be nonnegative integer sample offsets.")
        if targets is not None:
            targets = np.asarray(targets, dtype=np.float32)
            if targets.shape != (len(values), 1) or origins.max() + horizons.max() >= len(targets):
                raise ValueError("Target rows must align with available forecast labels.")
        self.values, self.origins, self.window = values, origins, window
        self.targets, self.horizons = targets, horizons

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        origin = int(self.origins[index])
        history = torch.from_numpy(self.values[origin - self.window + 1:origin + 1])
        if not torch.isfinite(history).all():
            raise ValueError("Window history lacks the past rows required by temporal features.")
        if self.targets is None:
            return history, origin
        return history, torch.from_numpy(self.targets[origin + self.horizons, 0]), origin


def fit_scalers(frame, origins, config):
    if not len(origins):
        raise ValueError("Scaler fitting requires training origins.")
    input_rows = np.zeros(len(frame), dtype=bool)
    target_rows = np.zeros(len(frame), dtype=bool)
    for origin in origins:
        input_rows[origin - config.window + 1:origin + 1] = True
    for horizon in config.horizons:
        target_rows[origins + horizon] = True
    return (StandardScaler().fit(engineer_inputs(frame, config).loc[input_rows]),
            StandardScaler().fit(frame.loc[target_rows, [TARGET]].to_numpy()))


def make_loader(frame, origins, config, x_scaler, y_scaler=None):
    values = x_scaler.transform(engineer_inputs(frame, config)).astype(np.float32)
    targets = None if y_scaler is None else y_scaler.transform(frame[[TARGET]].to_numpy()).astype(np.float32)
    dataset = WindowDataset(values, origins, config.window, targets, config.horizons)
    return DataLoader(dataset, batch_size=config.batch, shuffle=False, num_workers=0)


# %% Model factory
class ResidualMLP(nn.Module):
    def __init__(self, window, sensors, width, outputs, dropout):
        super().__init__()
        self.linear_skip = nn.Linear(window * sensors, outputs)
        self.nonlinear = nn.Sequential(nn.Linear(window * sensors, width), nn.ELU(),
                                       nn.Dropout(dropout), nn.Linear(width, outputs))
        nn.init.zeros_(self.nonlinear[-1].weight)
        nn.init.zeros_(self.nonlinear[-1].bias)

    def forward(self, x):
        flat = x.flatten(1)
        return self.linear_skip(flat) + self.nonlinear(flat)


class TinyMLP(nn.Module):
    def __init__(self, sensors, width, outputs, dropout):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(sensors, width), nn.ELU(),
                                     nn.Dropout(dropout), nn.Linear(width, outputs))

    def forward(self, x):
        return self.network(x[:, -1])


class TemporalResidualMLP(nn.Module):
    def __init__(self, window: int, sensors: int, width: int, outputs: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(window * sensors, width), nn.ELU())
        self.residual = nn.Sequential(nn.Linear(width, width), nn.ELU(), nn.Dropout(dropout))
        self.head = nn.Linear(width, outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(x.flatten(1))
        return self.head(encoded + self.residual(encoded))


class CausalConv(nn.Module):
    def __init__(self, inputs, outputs, kernel=3, dilation=1):
        super().__init__()
        self.left_padding = (kernel - 1) * dilation
        self.conv = nn.Conv1d(inputs, outputs, kernel, dilation=dilation)

    def forward(self, x):
        return self.conv(F.pad(x, (self.left_padding, 0)))


class CausalBlock(nn.Module):
    def __init__(self, inputs, width, kernel, dilation, dropout, residual):
        super().__init__()
        layers = [CausalConv(inputs, width, kernel, dilation), nn.ELU(), nn.Dropout(dropout)]
        if residual:
            layers += [CausalConv(width, width, kernel, dilation), nn.ELU(), nn.Dropout(dropout)]
        self.network = nn.Sequential(*layers)
        self.skip = nn.Conv1d(inputs, width, 1) if residual else None

    def forward(self, x):
        result = self.network(x)
        return result if self.skip is None else result + self.skip(x)


class TemporalCNN(nn.Module):
    def __init__(self, sensors, width, outputs, dropout, kind):
        super().__init__()
        dilations = (1, 2, 4) if kind == "tcn" else ((1,) if kind in ("tiny_cnn", "compact_tcn") else (1, 1))
        kernel = 2 if kind in ("tiny_cnn", "compact_tcn") else 3
        layers = []
        for i, dilation in enumerate(dilations):
            layers.append(CausalBlock(sensors if i == 0 else width, width,
                                      kernel, dilation, dropout, kind in ("tcn", "compact_tcn")))
        self.network = nn.Sequential(*layers)
        self.head = nn.Linear(width, outputs)

    def forward(self, x):
        return self.head(self.network(x.transpose(1, 2))[:, :, -1])


class RecurrentSensor(nn.Module):
    def __init__(self, sensors, width, outputs, dropout, kind):
        super().__init__()
        self.front = CausalConv(sensors, width) if kind == "cnn_bilstm_attention" else None
        self.bidirectional = kind in ("bilstm", "cnn_bilstm_attention")
        recurrent = nn.GRU if kind == "gru" else nn.LSTM
        self.recurrent = recurrent(width if self.front is not None else sensors, width,
                                   batch_first=True, bidirectional=self.bidirectional)
        channels = width * (2 if self.bidirectional else 1)
        self.attention = nn.Linear(channels, 1) if kind in ("lstm_attention", "cnn_bilstm_attention") else None
        self.head = nn.Sequential(nn.ELU(), nn.Dropout(dropout), nn.Linear(channels, outputs))

    def forward(self, x):
        if self.front is not None:
            x = self.front(x.transpose(1, 2)).transpose(1, 2)
        sequence, state = self.recurrent(x)
        hidden = state[0] if isinstance(state, tuple) else state
        if self.attention is not None:
            weights = torch.softmax(self.attention(sequence), dim=1)
            context = (weights * sequence).sum(dim=1)
        elif self.bidirectional:
            context = torch.cat([hidden[-2], hidden[-1]], dim=1)
        else:
            context = hidden[-1]
        return self.head(context)


class DLinear(nn.Module):
    def __init__(self, window, sensors, outputs):
        super().__init__()
        self.moving = min(3, window)
        self.trend = nn.Linear(window, outputs)
        self.residual = nn.Linear(window, outputs)
        self.sensors = nn.Linear(sensors, 1)

    def forward(self, x):
        values = x.transpose(1, 2)
        trend = F.avg_pool1d(F.pad(values, (self.moving - 1, 0), mode="replicate"), self.moving, stride=1)
        output = self.trend(trend) + self.residual(values - trend)
        return self.sensors(output.transpose(1, 2)).squeeze(-1)


class MixerBlock(nn.Module):
    def __init__(self, window, width, dropout):
        super().__init__()
        self.time_norm, self.sensor_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.time_mlp = nn.Sequential(nn.Linear(window, width), nn.ELU(),
                                      nn.Linear(width, window), nn.Dropout(dropout))
        self.sensor_mlp = nn.Sequential(nn.Linear(width, width), nn.ELU(),
                                        nn.Linear(width, width), nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.time_mlp(self.time_norm(x).transpose(1, 2)).transpose(1, 2)
        return x + self.sensor_mlp(self.sensor_norm(x))


class TSMixer(nn.Module):
    def __init__(self, window, sensors, width, outputs, dropout):
        super().__init__()
        self.project = nn.Linear(sensors, width)
        self.blocks = nn.Sequential(MixerBlock(window, width, dropout), MixerBlock(window, width, dropout))
        self.head = nn.Linear(width, outputs)

    def forward(self, x):
        return self.head(self.blocks(self.project(x)).mean(dim=1))


def build_model(name, config):
    width, outputs, sensors = config.width, len(config.horizons), len(input_columns(config))
    if name == "ridge":
        return Ridge(alpha=config.ridge_alpha)
    if name in ("res_mlp", "hybrid_residual"):
        return ResidualMLP(config.window, sensors, width, outputs, config.dropout)
    if name == "mlp":
        return TinyMLP(sensors, width, outputs, config.dropout)
    if name == "temporal_res_mlp":
        return TemporalResidualMLP(config.window, sensors, width, outputs, config.dropout)
    if name in ("tiny_cnn", "cnn", "tcn", "compact_tcn"):
        return TemporalCNN(sensors, width, outputs, config.dropout, name)
    if name in ("gru", "lstm", "bilstm", "lstm_attention", "cnn_bilstm_attention"):
        return RecurrentSensor(sensors, width, outputs, config.dropout, name)
    if name == "dlinear":
        return DLinear(config.window, sensors, outputs)
    if name == "tsmixer":
        return TSMixer(config.window, sensors, width, outputs, config.dropout)
    raise ValueError(f"Unsupported backbone: {name}")


# %% Training and validation
def weighted_huber(predicted, actual, primary_index=0):
    if predicted.ndim != 2 or predicted.shape != actual.shape:
        raise ValueError("Loss requires matching [samples, horizons] tensors.")
    weights = predicted.new_full((predicted.shape[1],), 0.25)
    if type(primary_index) is not int or not 0 <= primary_index < predicted.shape[1]:
        raise ValueError("Primary horizon index falls outside the prediction outputs.")
    weights[primary_index] = 1
    losses = F.huber_loss(predicted, actual, reduction="none", delta=1)
    return (losses * weights).sum(dim=1).mean() / weights.sum()


def development_splits(frame, config):
    origins = forecast_origins(frame, config)
    test_boundary = int(len(frame) * 0.8)
    test = origins[origins >= test_boundary]
    development = origins[origins + max(config.horizons) < test_boundary]
    groups = None if config.recording_column is None else frame[config.recording_column].to_numpy()
    if groups is not None:
        development = development[~np.isin(groups[development], groups[test])]
    if max(config.horizons) > 0:
        cuts = np.linspace(int(test_boundary * 0.6), test_boundary, 3, dtype=int)
    else:
        cuts = np.linspace(int(test_boundary * 0.6), test_boundary, 4, dtype=int)
    folds = []
    for start, stop in zip(cuts[:-1], cuts[1:]):
        train = development[development + max(config.horizons) < start]
        validation = development[(development >= start) & (development + max(config.horizons) < stop)]
        if groups is not None:
            train = train[~np.isin(groups[train], groups[validation])]
        if len(train) < 12 or len(validation) < 4:
            raise ValueError("Insufficient development histories/independent groups; collect more recordings.")
        folds.append((train, validation))
    if len(test) < 4:
        raise ValueError("Insufficient final test origins.")
    return folds, development, test


def train_epoch(model, loader, optimizer=None, primary_index=0):
    model.train(optimizer is not None)
    total, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y, _ in loader:
            if optimizer is not None:
                optimizer.zero_grad()
            loss = weighted_huber(model(x), y, primary_index)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training/validation loss.")
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(x)
            count += len(x)
    if not count:
        raise ValueError("Empty training/validation loader.")
    return total / count


def make_optimizer(model, config):
    """Adam/RMSprop/SGD add weight decay as a classic L2 gradient term; AdamW decouples it."""
    parameters, lr, decay = model.parameters(), config.learning_rate, config.weight_decay
    if config.optimizer == "adamw":
        optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=decay)
    elif config.optimizer == "adam":
        optimizer = torch.optim.Adam(parameters, lr=lr, weight_decay=decay)
    elif config.optimizer == "rmsprop":
        optimizer = torch.optim.RMSprop(parameters, lr=lr, weight_decay=decay)
    else:
        optimizer = torch.optim.SGD(parameters, lr=lr, momentum=0.9, nesterov=True, weight_decay=decay)
    # The cosine horizon is the epoch budget in both the stopping fit and the refit,
    # so the refit replays the exact learning-rate path up to the selected epoch.
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epoch_budget)
                 if config.lr_schedule == "cosine" else None)
    return optimizer, scheduler


def _window_arrays(frame, origins, config, x_scaler, y_scaler):
    values = x_scaler.transform(engineer_inputs(frame, config)).astype(np.float32)
    labels = y_scaler.transform(frame[[TARGET]].to_numpy()).astype(np.float32)
    x = np.stack([values[o - config.window + 1:o + 1] for o in origins])
    y = labels[np.asarray(origins)[:, None] + np.asarray(config.horizons)].reshape(
        len(origins), len(config.horizons))
    return x, y


def _fit_ridge_arrays(x, y, config):
    design_mb = x.shape[0] * x.shape[1] * x.shape[2] * 4 / 1024**2
    if design_mb > config.ridge_design_budget_mb:
        raise MemoryError("Ridge design exceeds its memory budget; select neural backbones or a batched linear baseline.")
    baseline = Ridge(alpha=config.ridge_alpha)
    baseline.fit(x.reshape(len(x), -1), y)
    return baseline


def _train_residual_epoch(model, x, residuals, config, optimizer):
    order = np.arange(len(x))
    model.train()
    for start in range(0, len(order), config.batch):
        batch = order[start:start + config.batch]
        batch_x = torch.from_numpy(x[batch])
        batch_y = torch.from_numpy(residuals[batch])
        optimizer.zero_grad()
        loss = weighted_huber(model(batch_x), batch_y, config.horizons.index(config.selection_horizon))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite Ridge-residual training loss.")
        loss.backward()
        optimizer.step()


def _fit_hybrid_residual(frame, training_origins, config):
    stop_count = max(4, int(np.ceil(len(training_origins) * 0.2)))
    boundary = training_origins[-stop_count]
    inner = training_origins[training_origins + max(config.horizons) < boundary]
    stopping = training_origins[training_origins >= boundary]
    if config.recording_column is not None:
        groups = frame[config.recording_column].to_numpy()
        inner = inner[~np.isin(groups[inner], groups[stopping])]
    if len(inner) < 8:
        raise ValueError("Insufficient internal training history for Ridge-residual MLP.")

    x_scaler, y_scaler = fit_scalers(frame, inner, config)
    train_x, train_y = _window_arrays(frame, inner, config, x_scaler, y_scaler)
    stop_x, stop_y = _window_arrays(frame, stopping, config, x_scaler, y_scaler)
    stop_ridge = _fit_ridge_arrays(train_x, train_y, config)
    train_residual = train_y - stop_ridge.predict(train_x.reshape(len(train_x), -1))
    torch.manual_seed(config.seed)
    stopping_model = ResidualMLP(config.window, train_x.shape[2], config.width,
                                 len(config.horizons), config.dropout)
    optimizer, scheduler = make_optimizer(stopping_model, config)
    best_loss, epochs, bad_epochs = float("inf"), 0, 0
    for epoch in range(config.epoch_budget):
        _train_residual_epoch(stopping_model, train_x, train_residual, config, optimizer)
        if scheduler is not None:
            scheduler.step()
        stopping_model.eval()
        with torch.no_grad():
            baseline = stop_ridge.predict(stop_x.reshape(len(stop_x), -1))
            validation_loss = weighted_huber(
                stopping_model(torch.from_numpy(stop_x)) + torch.as_tensor(baseline),
                torch.from_numpy(stop_y), config.horizons.index(config.selection_horizon)).item()
        if not np.isfinite(validation_loss):
            raise ValueError("Nonfinite Ridge-residual validation loss.")
        if validation_loss < best_loss:
            best_loss, epochs, bad_epochs = validation_loss, epoch + 1, 0
        else:
            bad_epochs += 1
        if bad_epochs >= config.patience:
            break
    if epochs < 1:
        raise ValueError("No finite Ridge-residual early-stopping checkpoint.")

    x_scaler, y_scaler = fit_scalers(frame, training_origins, config)
    train_x, train_y = _window_arrays(frame, training_origins, config, x_scaler, y_scaler)
    baseline = _fit_ridge_arrays(train_x, train_y, config)
    residuals = train_y - baseline.predict(train_x.reshape(len(train_x), -1))
    torch.manual_seed(config.seed)
    model = ResidualMLP(config.window, train_x.shape[2], config.width,
                        len(config.horizons), config.dropout)
    optimizer, scheduler = make_optimizer(model, config)
    for _ in range(epochs):
        _train_residual_epoch(model, train_x, residuals, config, optimizer)
        if scheduler is not None:
            scheduler.step()
    return {"name": "hybrid_residual", "model": model, "baseline": baseline,
            "config": config, "x_scaler": x_scaler, "y_scaler": y_scaler,
            "epochs": epochs, "history": []}


def fit_model(name, frame, training_origins, config):
    """Internal early stopping, then refit; outer validation and test labels are excluded."""
    training_origins = np.asarray(training_origins)
    minimum = 1 if name == "ridge" else 12
    if training_origins.ndim != 1 or len(training_origins) < minimum or not np.issubdtype(training_origins.dtype, np.integer):
        raise ValueError(f"Training requires at least {minimum} integer origins.")
    if not np.all(np.diff(training_origins) > 0):
        raise ValueError("Training origins must be unique and chronologically ordered.")
    if training_origins.min() < config.lookback or training_origins.max() + max(config.horizons) >= len(frame):
        raise ValueError("Training origins fall outside available history and labels.")
    if name == "hybrid_residual":
        return _fit_hybrid_residual(frame, training_origins, config)
    history, epochs = [], 0
    primary_index = config.horizons.index(config.selection_horizon)
    if name != "ridge":
        stop_count = max(4, int(np.ceil(len(training_origins) * 0.2)))
        boundary = training_origins[-stop_count]
        inner = training_origins[training_origins + max(config.horizons) < boundary]
        stopping = training_origins[training_origins >= boundary]
        if config.recording_column is not None:
            groups = frame[config.recording_column].to_numpy()
            inner = inner[~np.isin(groups[inner], groups[stopping])]
        if len(inner) < 8:
            raise ValueError("Insufficient internal training history.")
        torch.manual_seed(config.seed)
        x_scaler, y_scaler = fit_scalers(frame, inner, config)
        train_loader = make_loader(frame, inner, config, x_scaler, y_scaler)
        val_loader = make_loader(frame, stopping, config, x_scaler, y_scaler)
        model = build_model(name, config)
        optimizer, scheduler = make_optimizer(model, config)
        best_loss, bad_epochs = float("inf"), 0
        for epoch in range(config.epoch_budget):
            train_loss = train_epoch(model, train_loader, optimizer, primary_index)
            if scheduler is not None:
                scheduler.step()
            validation_loss = train_epoch(model, val_loader, primary_index=primary_index)
            history.append({"epoch": epoch + 1, "phase": "inner_selection",
                            "loss": train_loss, "validation_loss": validation_loss})
            if validation_loss < best_loss:
                best_loss, epochs, bad_epochs = validation_loss, epoch + 1, 0
            else:
                bad_epochs += 1
            if bad_epochs >= config.patience:
                break
        if epochs < 1:
            raise ValueError("No finite early-stopping checkpoint.")
    x_scaler, y_scaler = fit_scalers(frame, training_origins, config)
    loader = make_loader(frame, training_origins, config, x_scaler, y_scaler)
    torch.manual_seed(config.seed)
    model = build_model(name, config)
    if name == "ridge":
        sensors = len(input_columns(config))
        design_mb = len(training_origins) * config.window * sensors * 4 / 1024**2
        if design_mb > config.ridge_design_budget_mb:
            raise MemoryError("Ridge design exceeds its memory budget; select neural backbones or a batched linear baseline.")
        x = np.empty((len(training_origins), config.window * sensors), dtype=np.float32)
        y = np.empty((len(training_origins), len(config.horizons)), dtype=np.float32)
        offset = 0
        for batch_x, batch_y, _ in loader:
            stop = offset + len(batch_x)
            x[offset:stop] = batch_x.numpy().reshape(len(batch_x), -1)
            y[offset:stop] = batch_y.numpy()
            offset = stop
        model.fit(x, y)
    else:
        optimizer, scheduler = make_optimizer(model, config)
        for epoch in range(epochs):
            loss = train_epoch(model, loader, optimizer, primary_index)
            if scheduler is not None:
                scheduler.step()
            history.append({"epoch": epoch + 1, "phase": "training_refit",
                            "loss": loss, "validation_loss": None})
    return {"name": name, "model": model, "config": config, "x_scaler": x_scaler,
            "y_scaler": y_scaler, "epochs": epochs, "history": history}


def predict_package(package, sensor_frame, origins=None):
    if TARGET in sensor_frame:
        raise ValueError("Inference must receive auxiliary sensors only, not pressure labels.")
    config = package["config"]
    clean = validate_frame(sensor_frame, config, training=False)
    origins = forecast_origins(clean, config, labelled=False) if origins is None else np.asarray(origins)
    if origins.ndim != 1 or not len(origins) or not np.issubdtype(origins.dtype, np.integer):
        raise ValueError("Inference origins must be a nonempty integer vector.")
    if origins.min() < config.lookback or origins.max() >= len(clean):
        raise ValueError("Inference origins fall outside available history.")
    if config.recording_column is not None:
        groups = clean[config.recording_column].to_numpy()
        if any(not np.all(groups[o - config.lookback:o + 1] == groups[o]) for o in origins):
            raise ValueError("Inference history crosses recording boundaries.")
    loader = make_loader(clean, origins, config, package["x_scaler"])
    predictions = []
    model = package["model"]
    if package["name"] != "ridge":
        model.eval()
    with torch.no_grad():
        for x, _ in loader:
            if package["name"] == "ridge":
                predicted = model.predict(x.numpy().reshape(len(x), -1))
            elif package["name"] == "hybrid_residual":
                predicted = (package["baseline"].predict(x.numpy().reshape(len(x), -1))
                             + model(x).numpy())
            else:
                predicted = model(x).numpy()
            predictions.append(np.asarray(predicted).reshape(len(x), -1))
    scaled = np.concatenate(predictions)
    values = package["y_scaler"].inverse_transform(scaled.reshape(-1, 1)).reshape(scaled.shape)
    if not np.isfinite(values).all():
        raise ValueError("Model produced nonfinite predictions.")
    return values


def regression_metrics(actual, predicted, horizons):
    if actual.ndim != 2 or actual.shape != predicted.shape or actual.shape[1] != len(horizons) or not len(actual):
        raise ValueError("Metrics require matching nonempty [samples, horizons] arrays.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics require matching finite arrays.")
    return pd.DataFrame([{
        "horizon_samples": h, "RMSE": np.sqrt(mean_squared_error(actual[:, i], predicted[:, i])),
        "MAE": mean_absolute_error(actual[:, i], predicted[:, i]),
        "MaxAE": np.max(np.abs(actual[:, i] - predicted[:, i])),
        "R2": r2_score(actual[:, i], predicted[:, i]) if len(actual) > 1 and np.var(actual[:, i]) > 0 else None,
    } for i, h in enumerate(horizons)])


def model_latency(package, frame, origin):
    config = package["config"]
    values = package["x_scaler"].transform(engineer_inputs(frame, config)).astype(np.float32)
    x = torch.from_numpy(values[origin - config.window + 1:origin + 1][None])
    model = package["model"]
    if package["name"] != "ridge":
        model.eval()
    elapsed = []
    with torch.no_grad():
        for repetition in range(7):
            started = time.perf_counter()
            if package["name"] == "ridge":
                model.predict(x.numpy().reshape(1, -1))
            elif package["name"] == "hybrid_residual":
                package["baseline"].predict(x.numpy().reshape(1, -1))
                model(x).numpy()
            else:
                model(x).numpy()
            if repetition >= 2:
                elapsed.append((time.perf_counter() - started) * 1000)
    return float(np.median(elapsed))


def candidate_splits(frame, candidate, cache, reference):
    """Per-lookback folds; validation and test origins must match the reference exactly."""
    key = candidate.lookback
    if key not in cache:
        folds, final_training, test = development_splits(frame, candidate)
        ref_folds, ref_test = reference
        if not np.array_equal(test, ref_test) or len(folds) != len(ref_folds) or not all(
                np.array_equal(v, rv) for (_, v), (_, rv) in zip(folds, ref_folds)):
            raise ValueError("Window candidates must share identical validation and test origins.")
        cache[key] = (folds, final_training)
    return cache[key]


def run_experiment(frame, config):
    config = resolve_config(config, len(frame))
    frame = validate_frame(frame, config)
    reference_folds, _, test = development_splits(frame, config)
    reference = (reference_folds, test)
    inputs = frame.drop(columns=[TARGET])
    fold_rows, histories, comparison, predictions, packages = [], [], [], [], {}
    recipes, splits = {}, {}
    for name in config.models:
        print("Development model:", name, flush=True)
        recipes[name] = tuning_candidates(name, config)
        for recipe, candidate in list(recipes[name].items()):
            try:
                folds, final_training = candidate_splits(frame, candidate, splits, reference)
                if name != "ridge":
                    for training, _ in (*folds, (final_training, test)):
                        stop_count = max(4, int(np.ceil(len(training) * 0.2)))
                        boundary = training[-stop_count]
                        inner = training[training + max(candidate.horizons) < boundary]
                        if len(inner) < 8:
                            raise ValueError("Insufficient internal training history for early stopping.")
            except ValueError as error:
                if recipe == "original":
                    raise
                print(f"  Skipping {recipe}: {error}", flush=True)
                del recipes[name][recipe]
        for recipe_index, (recipe, candidate) in enumerate(recipes[name].items()):
            print("  Recipe:", recipe, flush=True)
            folds, _ = splits[candidate.lookback]
            for fold, (training, validation) in enumerate(folds):
                package = fit_model(name, frame, training, candidate)
                predicted = predict_package(package, inputs, validation)
                actual = frame[TARGET].to_numpy()[validation[:, None] + np.asarray(config.horizons)]
                metrics = regression_metrics(actual, predicted, config.horizons)
                fold_rows.extend({"model": name, "recipe": recipe, "recipe_index": recipe_index,
                                  "fold": fold, "training_n": len(training),
                                  "validation_n": len(validation), **row}
                                 for row in metrics.to_dict("records"))
                histories.extend({"model": name, "recipe": recipe, "stage": "development",
                                  "fold": fold, **row} for row in package["history"])
    fold_metrics = pd.DataFrame(fold_rows)
    selection_folds = fold_metrics.loc[fold_metrics.horizon_samples.eq(config.selection_horizon)]
    trials = selection_folds.groupby(
        ["model", "recipe", "recipe_index"], sort=False).RMSE.agg(["mean", "std"]).reset_index()
    settings = pd.DataFrame([{"model": name, "recipe": recipe, "window_size": candidate.window,
                              "feature_set": candidate.feature_set, "ridge_alpha": candidate.ridge_alpha,
                              "temporal_features": candidate.temporal, "optimizer": candidate.optimizer,
                              "lr_schedule": candidate.lr_schedule, "hidden_dim": candidate.width,
                              "dropout": candidate.dropout, "learning_rate": candidate.learning_rate,
                              "weight_decay": candidate.weight_decay, "epoch_budget": candidate.epoch_budget,
                              "patience": candidate.patience}
                             for name, candidates in recipes.items() for recipe, candidate in candidates.items()])
    trials = trials.merge(settings, on=["model", "recipe"], validate="one_to_one")
    before_ranking = trials.loc[trials.recipe.eq("original")].sort_values(["mean", "model"])
    ranking = (trials.sort_values(["model", "mean", "recipe_index"])
               .groupby("model", sort=False).head(1).sort_values(["mean", "model"]))
    before_selected = before_ranking.iloc[0].model
    selected = ranking.iloc[0].model
    deep = ranking.loc[~ranking.model.isin(NON_NEURAL_MODELS)]
    selected_deep = None if deep.empty else deep.iloc[0].model
    # Freeze every architecture and recipe before evaluating the reused test block.
    chosen = dict(zip(ranking.model, ranking.recipe))
    stages = ("before", "after") if config.fine_tune else ("before",)
    for name in config.models:
        fitted = {}
        for stage in stages:
            recipe = "original" if stage == "before" else chosen[name]
            if recipe not in fitted:
                candidate = recipes[name][recipe]
                fitted[recipe] = fit_model(name, frame, splits[candidate.lookback][1], candidate)
                histories.extend({"model": name, "recipe": recipe, "stage": stage,
                                  "fold": "final", **row} for row in fitted[recipe]["history"])
            package = fitted[recipe]
            key = f"{stage}__{name}" if config.fine_tune else name
            packages[key] = package
            predicted = predict_package(package, inputs, test)
            actual = frame[TARGET].to_numpy()[test[:, None] + np.asarray(config.horizons)]
            report = regression_metrics(actual, predicted, config.horizons)
            parameters = (package["model"].coef_.size + package["model"].intercept_.size
                          if name == "ridge" else
                          sum(p.numel() for p in package["model"].parameters() if p.requires_grad))
            if name == "hybrid_residual":
                parameters += package["baseline"].coef_.size + package["baseline"].intercept_.size
            report = report.assign(model=name, stage=stage, recipe=recipe, test_n=len(test),
                                   feature_set=package["config"].feature_set,
                                   ridge_alpha=package["config"].ridge_alpha,
                                   window_size=package["config"].window,
                                   temporal_features=package["config"].temporal,
                                   physics_features=package["config"].physics_features,
                                   parameters=parameters, fitted_epochs=package["epochs"],
                                   validation_selected=name == (before_selected if stage == "before" else selected),
                                   model_ms=model_latency(package, frame, int(test[0])))
            comparison.extend(report.to_dict("records"))
            for i, horizon in enumerate(config.horizons):
                predictions.append(pd.DataFrame({"model": name, "stage": stage, "recipe": recipe,
                    "origin_index": test, "forecast_origin": frame.timestamp.iloc[test].to_numpy(),
                    "horizon_samples": horizon,
                    "target_timestamp": frame.timestamp.iloc[test].to_numpy() + pd.to_timedelta(horizon * config.sample_seconds, unit="s"),
                    "actual": actual[:, i], "predicted": predicted[:, i]}))
    comparison = pd.DataFrame(comparison)
    return {"selected": selected, "before_selected": before_selected,
            "selected_deep": selected_deep, "ranking": ranking, "before_ranking": before_ranking,
            "selection_horizon": config.selection_horizon, "horizons": config.horizons,
            "sample_seconds": config.sample_seconds,
            "tuning_trials": trials, "fine_tuned": config.fine_tune,
            "before_after": compare_before_after(comparison) if config.fine_tune else pd.DataFrame(),
            "selected_comparison": comparison.loc[comparison.validation_selected].copy(),
            "fold_metrics": fold_metrics, "comparison": pd.DataFrame(comparison),
            "predictions": pd.concat(predictions, ignore_index=True),
            "history": pd.DataFrame(histories, columns=["model", "recipe", "stage", "fold", "epoch",
                                                       "phase", "loss", "validation_loss"]),
            "packages": packages}


def tuning_candidates(name, config):
    """A fixed, small development-only search. Temporal mode also varies the window;
    validation and test origins are asserted identical for every candidate."""
    windows = config.window_candidates if config.fine_tune else (config.window,)
    budget = max(150, config.epoch_budget)
    patience = max(15, config.patience)
    candidates = {}
    for window in windows:
        base = config if window == config.window else replace(config, window_size=window)
        prefix = "" if window == config.window else f"w{window}_"
        candidates[f"{prefix}original"] = base
        if not config.fine_tune:
            continue
        if name == "ridge":
            if config.tune_ridge_alpha:
                for alpha in RIDGE_ALPHA_GRID:
                    if alpha != base.ridge_alpha:
                        candidates[f"{prefix}alpha_{alpha:g}"] = replace(base, ridge_alpha=alpha)
            continue
        candidates[f"{prefix}fast_compact"] = replace(base, dropout=0.0, learning_rate=1e-2,
                                                      epochs=budget, patience=patience)
        candidates[f"{prefix}regularized"] = replace(base, hidden_dim=max(8, base.width), dropout=0.1,
                                                     learning_rate=3e-3, epochs=budget, patience=patience)
        candidates[f"{prefix}low_dropout"] = replace(base, hidden_dim=max(8, base.width), dropout=0.0,
                                                     learning_rate=3e-3, weight_decay=1e-4,
                                                     epochs=budget, patience=patience)
        if config.search == "balanced":
            settings = (
                ("adamw", 1e-3, 1e-2), ("adamw", 3e-3, 1e-4),
                ("adam", 1e-3, 1e-3), ("adam", 3e-3, 1e-4),
                ("rmsprop", 1e-3, 1e-3), ("sgd", 3e-3, 1e-4),
            )
            for optimizer, rate, decay in settings:
                candidates[f"{prefix}{optimizer}_lr{rate:g}_wd{decay:g}"] = replace(
                    base, optimizer=optimizer, learning_rate=rate, weight_decay=decay,
                    hidden_dim=max(8, base.width), dropout=0.1,
                    epochs=budget, patience=patience)
        if config.search == "extended":
            # Optimizer x learning rate with a cosine schedule and a longer epoch budget.
            for optimizer in OPTIMIZERS:
                rates = (1e-2, 3e-2) if optimizer == "sgd" else (3e-3, 1e-2)
                for rate in rates:
                    candidates[f"{prefix}{optimizer}_lr{rate:g}_cos"] = replace(
                        base, optimizer=optimizer, learning_rate=rate, lr_schedule="cosine",
                        hidden_dim=max(8, base.width), dropout=0.0, weight_decay=1e-4,
                        epochs=max(300, budget), patience=max(30, patience))
    return candidates


def compare_before_after(comparison):
    keys = ["model", "horizon_samples"]
    fields = ["recipe", "test_n", "RMSE", "MAE", "MaxAE", "R2"]
    before = comparison.loc[comparison.stage.eq("before"), keys + fields]
    after = comparison.loc[comparison.stage.eq("after"), keys + fields]
    paired = before.merge(after, on=keys, suffixes=("_before", "_after"),
                          how="outer", validate="one_to_one", indicator=True)
    if not paired["_merge"].eq("both").all() or not paired.test_n_before.eq(paired.test_n_after).all():
        raise ValueError("Before/after metrics must cover identical models, horizons and test counts.")
    paired = paired.drop(columns="_merge")
    for metric in ("RMSE", "MAE", "MaxAE", "R2"):
        paired[f"{metric}_change"] = paired[f"{metric}_after"] - paired[f"{metric}_before"]
    denominator = paired.RMSE_before.where(paired.RMSE_before.ne(0))
    paired["RMSE_improvement_pct"] = 100 * (paired.RMSE_before - paired.RMSE_after) / denominator
    return paired


def tuned_summary(results):
    """Final-stage (tuned when fine-tuning) scores joined to development RMSE."""
    stage = "after" if results["fine_tuned"] else "before"
    scores = results["comparison"].loc[
        results["comparison"].stage.eq(stage),
        ["model", "horizon_samples", "recipe", "window_size", "test_n", "RMSE", "MAE", "R2",
         "validation_selected"]]
    development = results["fold_metrics"].groupby(
        ["model", "recipe", "horizon_samples"], as_index=False, sort=False).RMSE.mean()
    development = development.rename(columns={"RMSE": "dev_RMSE"})
    return scores.merge(development, on=["model", "recipe", "horizon_samples"],
                        how="left", validate="one_to_one")


def compare_static_temporal(static, temporal):
    paired = tuned_summary(static).merge(tuned_summary(temporal), on=["model", "horizon_samples"], how="outer",
                                         suffixes=("_static", "_temporal"), validate="one_to_one")
    both = paired.test_n_static.notna() & paired.test_n_temporal.notna()
    if not paired.loc[both, "test_n_static"].eq(paired.loc[both, "test_n_temporal"]).all():
        raise ValueError("Static and temporal scores must use identical test origins.")
    paired["status"] = np.where(paired.test_n_static.isna(), "temporal-only model", "shared model")
    paired["dev_RMSE_change"] = paired.dev_RMSE_temporal - paired.dev_RMSE_static
    denominator = paired.RMSE_static.where(paired.RMSE_static.ne(0))
    paired["test_RMSE_improvement_pct"] = 100 * (paired.RMSE_static - paired.RMSE_temporal) / denominator
    ridge = paired.loc[paired.model.eq("ridge"), ["horizon_samples", "RMSE_static"]].rename(
        columns={"RMSE_static": "static_ridge_RMSE"})
    paired = paired.merge(ridge, on="horizon_samples", how="left", validate="many_to_one")
    paired["vs_static_ridge_pct"] = 100 * (
        paired.static_ridge_RMSE - paired.RMSE_temporal) / paired.static_ridge_RMSE
    return paired


def compare_temporal_features(standard, physics):
    """Compare tuned feature sets by model, verifying exactly matching test timestamps."""
    standard_predictions = standard["predictions"]
    physics_predictions = physics["predictions"]
    for model in set(standard_predictions.model) & set(physics_predictions.model):
        for horizon in set(standard_predictions.horizon_samples) & set(physics_predictions.horizon_samples):
            left = standard_predictions.loc[
                standard_predictions.model.eq(model) & standard_predictions.stage.eq("after")
                & standard_predictions.horizon_samples.eq(horizon), "origin_index"].to_numpy()
            right = physics_predictions.loc[
                physics_predictions.model.eq(model) & physics_predictions.stage.eq("after")
                & physics_predictions.horizon_samples.eq(horizon), "origin_index"].to_numpy()
            if not np.array_equal(left, right):
                raise ValueError(
                    f"Feature-set comparison for {model} at horizon {horizon} must use identical test origins.")
    paired = tuned_summary(standard).merge(
        tuned_summary(physics), on=["model", "horizon_samples"], how="outer",
        suffixes=("_standard", "_physics"),
        validate="one_to_one")
    both = paired.test_n_standard.notna() & paired.test_n_physics.notna()
    if not paired.loc[both, "test_n_standard"].eq(paired.loc[both, "test_n_physics"]).all():
        raise ValueError("Feature-set comparisons must use equal test counts.")
    paired["test_RMSE_change"] = paired.RMSE_physics - paired.RMSE_standard
    paired["dev_RMSE_change"] = paired.dev_RMSE_physics - paired.dev_RMSE_standard
    denominator = paired.RMSE_standard.where(paired.RMSE_standard.ne(0))
    paired["test_RMSE_improvement_pct"] = 100 * (
        paired.RMSE_standard - paired.RMSE_physics) / denominator
    return paired


# %% Persistence and plots
def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def study_data_digest(frame):
    rows = frame[["timestamp", *FEATURES, TARGET]].to_csv(index=False)
    return hashlib.sha256(rows.encode("utf-8")).hexdigest()


def save_package(package, directory):
    directory.mkdir(parents=True, exist_ok=False)
    model_path = directory / ("ridge.joblib" if package["name"] == "ridge" else "weights.pt")
    if package["name"] == "ridge":
        joblib.dump(package["model"], model_path)
    else:
        torch.save(package["model"].state_dict(), model_path)
    if package["name"] == "hybrid_residual":
        joblib.dump(package["baseline"], directory / "baseline.joblib")
    joblib.dump({"x": package["x_scaler"], "y": package["y_scaler"]}, directory / "scalers.joblib")
    metadata = {"model": package["name"], "config": asdict(package["config"]), "features": list(FEATURES),
                "engineered_inputs": input_columns(package["config"]),
                "target": TARGET, "epochs": package["epochs"],
                "sha256": {p.name: digest(p) for p in directory.iterdir() if p.is_file()}}
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_package(directory):
    """Load only trusted packages; integrity hashes do not authenticate a producer."""
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata["features"] != list(FEATURES) or metadata["target"] != TARGET:
        raise ValueError("Package sensor schema differs from this template.")
    for name, expected in metadata["sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Package integrity mismatch: {name}")
    values = metadata["config"]
    values["horizons"] = tuple(values["horizons"])
    values["lag_steps"] = tuple(values["lag_steps"])
    if values.get("model_subset") is not None:
        values["model_subset"] = tuple(values["model_subset"])
    values["seed_repeats"] = tuple(values["seed_repeats"])
    if values.get("temporal_windows") is not None:
        values["temporal_windows"] = tuple(values["temporal_windows"])
    config = Config(**values)
    model = build_model(metadata["model"], config)
    if metadata["model"] == "ridge":
        model = joblib.load(directory / "ridge.joblib")
    else:
        model.load_state_dict(torch.load(directory / "weights.pt", map_location="cpu", weights_only=True))
    scalers = joblib.load(directory / "scalers.joblib")
    package = {"name": metadata["model"], "model": model, "config": config,
               "x_scaler": scalers["x"], "y_scaler": scalers["y"],
               "epochs": metadata["epochs"], "history": []}
    if metadata["model"] == "hybrid_residual":
        package["baseline"] = joblib.load(directory / "baseline.joblib")
    return package


def plot_results(results, output_dir=None):
    horizon = results["selection_horizon"]
    seconds = horizon * results["sample_seconds"]
    current = results["predictions"].loc[results["predictions"].horizon_samples.eq(horizon)]
    fig, ax = plt.subplots(figsize=(12, 4))
    reference = current.loc[current.model.eq(current.model.iloc[0]) & current.stage.eq("before")]
    ax.plot(reference.target_timestamp, reference.actual, color="black", linewidth=2, label="Actual reference")
    for (name, stage), group in current.groupby(["model", "stage"], sort=False):
        ax.plot(group.target_timestamp, group.predicted, label=f"{name}: {stage}",
                linestyle="--" if stage == "before" else "-")
    ax.set(title=f"Pressure {seconds}s after forecast origin (exploratory)", ylabel="Dataset pressure units")
    ax.legend(ncol=3)
    fig.autofmt_xdate()
    fig.tight_layout()
    if output_dir is not None:
        fig.savefig(output_dir / "before_after_predictions.png", dpi=150)
    plt.show()
    names = list(current.model.unique())
    fig, axes = plt.subplots(int(np.ceil(len(names) / 3)), 3, figsize=(12, 3 * int(np.ceil(len(names) / 3))), sharey=True, squeeze=False)
    for ax, name in zip(axes.flat, names):
        group = current.loc[current.model.eq(name)]
        reference = group.loc[group.stage.eq("before")]
        ax.plot(reference.target_timestamp, reference.actual, color="black", label="Actual")
        for stage, stage_group in group.groupby("stage", sort=False):
            ax.plot(stage_group.target_timestamp, stage_group.predicted, label=stage,
                    linestyle="--" if stage == "before" else "-")
        ax.set_title(name)
        ax.tick_params(axis="x", rotation=45)
        ax.legend()
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    fig.tight_layout()
    if output_dir is not None:
        fig.savefig(output_dir / "per_model_predictions.png", dpi=150)
    plt.show()


def plot_accuracy_study(output_dir):
    """Plot saved holdout predictions, including the range across training seeds."""
    output_dir = Path(output_dir)
    manifest = json.loads((output_dir / "study_manifest.json").read_text(encoding="utf-8"))
    seeds, features, models = (manifest[key] for key in ("seeds", "feature_sets", "models"))
    predictions = pd.concat([
        pd.read_csv(output_dir / f"seed_{seed}" / feature / "predictions.csv")
        .assign(seed=seed, feature_set=feature)
        for seed in seeds for feature in features
    ], ignore_index=True)
    predictions["target_timestamp"] = pd.to_datetime(predictions.target_timestamp, utc=True)
    stages = ("before", "after")
    columns = pd.MultiIndex.from_product(
        [features, models, stages, seeds], names=["feature_set", "model", "stage", "seed"])
    paths = []
    for horizon, seconds in zip(manifest["horizons_samples"], manifest["forecast_seconds"], strict=True):
        index = ["origin_index", "target_timestamp"]
        rows = predictions.loc[predictions.horizon_samples.eq(horizon)]
        actual = rows[index + ["actual"]].drop_duplicates().set_index(index).sort_index()
        values = rows.pivot(index=index, columns=columns.names, values="predicted").sort_index().sort_index(axis=1)
        if (not actual.index.is_unique or not actual.index.equals(values.index)
                or values.index.get_level_values("origin_index").tolist() != manifest["test_origins"]
                or set(values.columns) != set(columns) or not np.isfinite(values.to_numpy()).all()
                or not np.isfinite(actual.actual).all()):
            raise ValueError(f"Incomplete or misaligned holdout predictions at horizon {horizon}.")
        timestamps = actual.index.get_level_values("target_timestamp")
        fig, axes = plt.subplots(len(features), len(models), figsize=(12, 8),
                                 sharex=True, sharey=True, squeeze=False, layout="constrained")
        for i, feature in enumerate(features):
            for j, model in enumerate(models):
                ax = axes[i, j]
                ax.plot(timestamps, actual.actual, "o-", color="black", markersize=3, label="Actual")
                for stage, color, style in zip(stages, ("#bc5317", "#1766ad"), ("--", "-")):
                    scores = values[feature, model, stage]
                    ax.plot(timestamps, scores.mean(axis=1), color=color, linestyle=style,
                            label=f"{stage.capitalize()} tuning (seed mean)")
                    if stage == "after":
                        ax.fill_between(timestamps, scores.min(axis=1), scores.max(axis=1),
                                        color=color, alpha=0.16, label="After tuning (seed min–max)")
                ax.set_title(f"{feature.replace('_', ' ').capitalize()} · {model.upper()}")
                ax.grid(alpha=0.2)
        title = "Current pressure" if seconds == 0 else f"{seconds}-second-ahead pressure"
        fig.suptitle(f"{title} · {len(actual)} exploratory holdout origins", y=1.04)
        fig.supylabel("Pressure (dataset units)")
        fig.supxlabel("Target time (UTC)")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4)
        path = output_dir / f"pressure_predictions_{seconds}s.png"
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def plot_static_temporal(static, temporal, paired, output_dir=None):
    paired = paired.loc[paired.horizon_samples.eq(static["selection_horizon"])]
    fig, (bars, lines) = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw={"width_ratios": [1, 1.4]})
    positions = np.arange(len(paired))
    bars.bar(positions - 0.2, paired.RMSE_static, 0.4, label="static (tuned)")
    bars.bar(positions + 0.2, paired.RMSE_temporal, 0.4, label="temporal (tuned)")
    bars.set_xticks(positions, paired.model, rotation=30)
    bars.set(title="Test RMSE on identical origins (lower is better)", ylabel="RMSE")
    bars.legend()
    for label, results, style in (("static", static, "--"), ("temporal", temporal, "-")):
        stage = "after" if results["fine_tuned"] else "before"
        current = results["predictions"].loc[results["predictions"].horizon_samples.eq(results["selection_horizon"])
                                             & results["predictions"].stage.eq(stage)]
        chosen = current.loc[current.model.eq(results["selected"])]
        if label == "static":
            lines.plot(chosen.target_timestamp, chosen.actual, color="black", linewidth=2, label="Actual")
        lines.plot(chosen.target_timestamp, chosen.predicted, linestyle=style,
                   label=f"{label} selected: {results['selected']}")
    horizon_seconds = static["selection_horizon"] * static["sample_seconds"]
    lines.set(title=f"Validation-selected {horizon_seconds}s forecast (reused exploratory holdout)",
              ylabel="Dataset pressure units")
    lines.tick_params(axis="x", rotation=30)
    lines.legend()
    fig.tight_layout()
    if output_dir is not None:
        fig.savefig(output_dir / "static_vs_temporal.png", dpi=150)
    plt.show()


def save_results(results, frame, output_dir, data_source):
    output_dir.mkdir(parents=True, exist_ok=False)
    tables = ["ranking", "before_ranking", "tuning_trials", "fold_metrics", "comparison",
              "selected_comparison", "predictions", "history"]
    if results["fine_tuned"]:
        tables.append("before_after")
    for name in tables:
        results[name].assign(data_source=data_source).to_csv(output_dir / f"{name}.csv", index=False)
    inputs = frame.drop(columns=[TARGET])
    for name, package in results["packages"].items():
        directory = output_dir / "models" / name
        save_package(package, directory)
        loaded = load_package(directory)
        np.testing.assert_allclose(predict_package(package, inputs), predict_package(loaded, inputs), rtol=1e-5, atol=1e-6)
    manifest = {"data_source": data_source, "rows": len(frame), "selected": results["selected"],
                "before_selected": results["before_selected"], "fine_tuned": results["fine_tuned"],
                "horizons_samples": list(results["horizons"]),
                "selection_horizon": results["selection_horizon"],
                "selection_uses": f"mean development-fold RMSE at horizon {results['selection_horizon']}",
                "test_status": "reused exploratory holdout" if results["fine_tuned"] else "chronological holdout",
                "same_test_origins_before_after": True,
                "selected_deep": results["selected_deep"], "test_does_not_reselect": True,
                "reload_parity_verified": True, "release_approved": False,
                "csv_sha256": {p.name: digest(p) for p in output_dir.glob("*.csv")}}
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


# %% Entry point: configure first, train only when requested
CONFIG = Config(run_training=False, profile="auto", model_type=None, compare_all=False)


def print_results(results):
    print("Before tuning ranking:")
    print(results["before_ranking"].to_string(index=False))
    print("After development-only recipe selection:")
    print(results["ranking"].to_string(index=False))
    print("Validation-selected before:", results["before_selected"],
          "| after:", results["selected"], "| DL-only:", results["selected_deep"])
    print(results["comparison"].to_string(index=False))
    if results["fine_tuned"]:
        print("Paired before/after metrics (reused exploratory holdout):")
        print(results["before_after"].to_string(index=False))
        print("Validation-selected models before/after:")
        print(results["selected_comparison"].to_string(index=False))


def run_accuracy_study(frame, config, source):
    """Compare raw/physics/EMA inputs across repeated seeds on one-minute forecasts."""
    feature_sets = ("raw", "physics", "smoothed_physics")
    expected_models = ("mlp", "gru", "ridge")
    if len(frame) != 51 or config.feature_set != "compare" or not config.temporal:
        raise ValueError("The accuracy study requires compare mode, temporal=True and exactly 51 rows.")
    if config.horizons != (0, 3) or config.selection_horizon != 3 or config.sample_seconds != 20:
        raise ValueError("The accuracy study requires current and 60-second horizons at 20-second cadence.")
    if not config.fine_tune or not config.tune_ridge_alpha or config.models != expected_models:
        raise ValueError("The study requires before/after tuning of MLP, GRU and Ridge with Ridge alpha search.")

    reference_folds, _, reference_test = development_splits(
        frame, replace(config, feature_set="raw", seed=config.seed))
    outputs, metric_rows, selection_rows, comparison_rows = {}, [], [], []
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = Path(config.output_root) / "pytorch_runs" / f"accuracy_study_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    for seed in config.seed_repeats:
        for feature_set in feature_sets:
            candidate_config = replace(config, feature_set=feature_set, seed=seed,
                                       seed_repeats=(seed,))
            folds, _, test = development_splits(frame, candidate_config)
            if not np.array_equal(test, reference_test) or len(folds) != len(reference_folds) or any(
                    not np.array_equal(left[0], right[0]) or not np.array_equal(left[1], right[1])
                    for left, right in zip(folds, reference_folds)):
                raise ValueError("Feature sets must use identical chronological folds and test origins.")
            print(f"\n=== Accuracy study: seed={seed}, inputs={feature_set}")
            result = run_experiment(frame, candidate_config)
            outputs[(seed, feature_set)] = result
            save_results(result, frame, output_dir / f"seed_{seed}" / feature_set, source)
            for row in result["comparison"].to_dict("records"):
                metric_rows.append({"seed": seed, "feature_set": feature_set, **row})
            selected = result["ranking"].iloc[0]
            selection_rows.append({
                "seed": seed, "feature_set": feature_set,
                "selected_model": result["selected"], "selected_recipe": selected["recipe"],
                "development_RMSE": selected["mean"],
                "ridge_recipe": result["ranking"].loc[
                    result["ranking"].model.eq("ridge"), "recipe"].iloc[0],
                "ridge_alpha": result["ranking"].loc[
                    result["ranking"].model.eq("ridge"), "ridge_alpha"].iloc[0],
            })

        per_seed = {feature_set: outputs[(seed, feature_set)] for feature_set in feature_sets}
        reference_predictions = per_seed["raw"]["predictions"]
        for feature_set in feature_sets[1:]:
            predictions = per_seed[feature_set]["predictions"]
            for model in expected_models:
                for stage in ("before", "after"):
                    for horizon in config.horizons:
                        expected_origins = reference_predictions.loc[
                            reference_predictions.model.eq(model)
                            & reference_predictions.stage.eq(stage)
                            & reference_predictions.horizon_samples.eq(horizon),
                            "origin_index"].to_numpy()
                        actual_origins = predictions.loc[
                            predictions.model.eq(model) & predictions.stage.eq(stage)
                            & predictions.horizon_samples.eq(horizon), "origin_index"].to_numpy()
                        if not np.array_equal(expected_origins, actual_origins):
                            raise ValueError("Feature-set comparisons must use identical forecast origins.")
            left = per_seed["raw"]["comparison"].rename(columns={
                "RMSE": "RMSE_raw", "MAE": "MAE_raw", "R2": "R2_raw",
                "test_n": "test_n_raw",
            })
            right = per_seed[feature_set]["comparison"].rename(columns={
                "RMSE": "RMSE_feature", "MAE": "MAE_feature", "R2": "R2_feature",
                "test_n": "test_n_feature",
            })
            paired = left.merge(right, on=["model", "stage", "horizon_samples"],
                                how="inner", validate="one_to_one")
            if not paired.test_n_raw.eq(paired.test_n_feature).all():
                raise ValueError("Feature-set metrics must use equal test counts.")
            paired["seed"] = seed
            paired["baseline_feature_set"] = "raw"
            paired["feature_set"] = feature_set
            paired["RMSE_change"] = paired.RMSE_feature - paired.RMSE_raw
            paired["RMSE_improvement_pct"] = 100 * (
                paired.RMSE_raw - paired.RMSE_feature) / paired.RMSE_raw.where(paired.RMSE_raw.ne(0))
            comparison_rows.extend(paired.to_dict("records"))

    per_seed_metrics = pd.DataFrame(metric_rows)
    aggregate = (per_seed_metrics.groupby(
        ["feature_set", "model", "stage", "horizon_samples"], as_index=False, sort=False)
        .agg(seed_count=("seed", "nunique"), test_n_mean=("test_n", "mean"),
             RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
             MAE_mean=("MAE", "mean"), MAE_std=("MAE", "std"),
             R2_mean=("R2", "mean"), R2_std=("R2", "std")))
    baseline_comparison = pd.DataFrame(comparison_rows)
    baseline_aggregate = (baseline_comparison.groupby(
        ["baseline_feature_set", "feature_set", "model", "stage", "horizon_samples"],
        as_index=False, sort=False)
        .agg(seed_count=("seed", "nunique"), RMSE_change_mean=("RMSE_change", "mean"),
             RMSE_change_std=("RMSE_change", "std"),
             RMSE_improvement_pct_mean=("RMSE_improvement_pct", "mean")))
    selection = pd.DataFrame(selection_rows)
    feature_ranking = (selection.groupby("feature_set", as_index=False, sort=False)
                       .agg(seed_count=("seed", "nunique"),
                            development_RMSE_mean=("development_RMSE", "mean"),
                            development_RMSE_std=("development_RMSE", "std")))
    feature_ranking = feature_ranking.sort_values("development_RMSE_mean")
    preferred = str(feature_ranking.iloc[0].feature_set)
    for name, table in (
            ("per_seed_metrics.csv", per_seed_metrics),
            ("aggregate_metrics.csv", aggregate),
            ("per_seed_baseline_comparison.csv", baseline_comparison),
            ("baseline_comparison.csv", baseline_aggregate),
            ("per_seed_selection.csv", selection),
            ("feature_ranking.csv", feature_ranking)):
        table.assign(data_source=source).to_csv(output_dir / name, index=False)
    manifest = {
        "data_source": source, "rows": len(frame), "study": "51-row repeated-seed accuracy study",
        "feature_sets": list(feature_sets), "models": list(expected_models),
        "seeds": list(config.seed_repeats), "horizons_samples": list(config.horizons),
        "search": config.search,
        "optimizer_candidates": list(OPTIMIZERS) if config.search in ("balanced", "extended") else [config.optimizer],
        "l2_weight_decay_candidates": [1e-4, 1e-3, 1e-2] if config.search in ("balanced", "extended")
        else [config.weight_decay],
        "forecast_seconds": [h * config.sample_seconds for h in config.horizons],
        "selection_horizon": config.selection_horizon,
        "selection_uses": "development-fold RMSE only; feature-set and model selection never use test metrics",
        "development_preferred_feature_set": preferred,
        "test_origins": reference_test.tolist(), "test_origin_count": int(len(reference_test)),
        "test_status": "small exploratory chronological holdout, reported but not used for selection",
        "ridge_alpha_grid": list(RIDGE_ALPHA_GRID),
        "reload_parity_verified": True, "release_approved": False,
    }
    (output_dir / "study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\nRepeated-seed metrics (mean and standard deviation):")
    print(aggregate.to_string(index=False))
    print("\nCompared with raw auxiliary inputs:")
    print(baseline_aggregate.to_string(index=False))
    print("\nDevelopment-preferred feature set:", preferred)
    print("Saved accuracy-study artifacts:", output_dir)
    return {"runs": outputs, "per_seed_metrics": per_seed_metrics, "aggregate_metrics": aggregate,
            "per_seed_baseline_comparison": baseline_comparison,
            "baseline_comparison": baseline_aggregate, "selection": selection,
            "feature_ranking": feature_ranking, "preferred_feature_set": preferred,
            "output_dir": output_dir}


def run_expansion_study(frame, config, source):
    """Evaluate causal dynamic features and compact added models on shared forward folds."""
    feature_sets = ("raw", "smoothed_physics", "rates", "multi_ema", "lagged_physics")
    component_models = ("mlp", "gru", "tcn")
    models = ("ridge", *component_models, "hybrid_residual", "ensemble")
    if len(frame) != 51 or config.feature_set != "compare" or not config.temporal:
        raise ValueError("The expansion study requires compare mode, temporal=True and exactly 51 rows.")
    if config.horizons != (0, 3) or config.selection_horizon != 3 or config.sample_seconds != 20:
        raise ValueError("The expansion study requires current and 60-second horizons at 20-second cadence.")
    if config.fine_tune:
        raise ValueError("The expansion study uses a fixed original recipe; use development folds for comparison.")

    reference = resolve_config(replace(config, feature_set="raw"), len(frame))
    reference_folds, _, test = development_splits(frame, reference)
    test_origins = test.tolist()
    metric_rows, prediction_rows = [], []
    actual_all = frame[TARGET].to_numpy()
    for seed in config.seed_repeats:
        for feature_set in feature_sets:
            candidate = resolve_config(replace(config, feature_set=feature_set, seed=seed,
                                               seed_repeats=(seed,)), len(frame))
            folds, final_training, candidate_test = development_splits(frame, candidate)
            if not np.array_equal(candidate_test, test) or len(folds) != len(reference_folds) or any(
                    not np.array_equal(left[1], right[1])
                    for left, right in zip(folds, reference_folds)):
                raise ValueError("Expansion models/features must use identical chronological folds and test origins.")
            for fold_index, (training, validation) in enumerate(folds):
                packages = {name: fit_model(name, frame, training, candidate)
                            for name in ("ridge", *component_models, "hybrid_residual")}
                fold_predictions = {
                    name: predict_package(package, frame.drop(columns=[TARGET]), validation)
                    for name, package in packages.items()
                }
                fold_predictions["ensemble"] = np.mean(
                    [fold_predictions[name] for name in component_models], axis=0)
                _record_expansion_scores(metric_rows, prediction_rows, frame, actual_all,
                                         fold_predictions, validation, seed, feature_set,
                                         "development", fold_index, config)
            packages = {name: fit_model(name, frame, final_training, candidate)
                        for name in ("ridge", *component_models, "hybrid_residual")}
            test_predictions = {
                name: predict_package(package, frame.drop(columns=[TARGET]), test)
                for name, package in packages.items()
            }
            test_predictions["ensemble"] = np.mean(
                [test_predictions[name] for name in component_models], axis=0)
            _record_expansion_scores(metric_rows, prediction_rows, frame, actual_all,
                                     test_predictions, test, seed, feature_set,
                                     "exploratory_test", "final", config)

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.DataFrame(prediction_rows)
    development_by_seed = (metrics.loc[metrics.stage.eq("development")]
                           .groupby(["seed", "feature_set", "model", "horizon_samples"],
                                    as_index=False, sort=False).RMSE.mean())
    development = (development_by_seed
                   .groupby(["feature_set", "model", "horizon_samples"], as_index=False, sort=False)
                   .agg(development_RMSE_mean=("RMSE", "mean"),
                        development_RMSE_sd=("RMSE", "std")))
    test_metrics = (metrics.loc[metrics.stage.eq("exploratory_test")]
                    .groupby(["feature_set", "model", "horizon_samples"], as_index=False, sort=False)
                    .agg(test_RMSE_mean=("RMSE", "mean"), test_RMSE_sd=("RMSE", "std"),
                         test_MAE_mean=("MAE", "mean"), test_count=("test_n", "mean")))
    summary = development.merge(test_metrics, on=["feature_set", "model", "horizon_samples"],
                                validate="one_to_one")
    baseline = summary.loc[summary.model.eq("ridge"),
                          ["feature_set", "horizon_samples", "test_RMSE_mean"]].rename(
                              columns={"test_RMSE_mean": "ridge_test_RMSE"})
    summary = summary.merge(baseline, on=["feature_set", "horizon_samples"], validate="many_to_one")
    summary["test_RMSE_change_vs_ridge"] = summary.test_RMSE_mean - summary.ridge_test_RMSE
    raw = summary.loc[summary.feature_set.eq("raw"),
                      ["model", "horizon_samples", "test_RMSE_mean"]].rename(
                          columns={"test_RMSE_mean": "raw_test_RMSE"})
    summary = summary.merge(raw, on=["model", "horizon_samples"], how="left", validate="many_to_one")
    summary["test_RMSE_change_vs_raw"] = summary.test_RMSE_mean - summary.raw_test_RMSE

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = Path(config.output_root) / "pytorch_runs" / f"model_feature_expansion_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, table in (("metrics.csv", metrics), ("predictions.csv", predictions),
                        ("summary.csv", summary)):
        table.assign(data_source=source).to_csv(output_dir / name, index=False)
    manifest = {
        "data_source": source, "rows": len(frame), "study": "51-row causal feature and model expansion",
        "feature_sets": list(feature_sets), "models": list(models), "seeds": list(config.seed_repeats),
        "horizons_samples": list(config.horizons), "forecast_seconds": [0, 60],
        "ridge_alpha": config.ridge_alpha, "epochs": config.epoch_budget,
        "learning_rate": config.learning_rate, "weight_decay": config.weight_decay,
        "test_origins": test_origins, "test_origin_count": len(test_origins),
        "development_folds": len(reference_folds),
        "selection_uses": "development-fold RMSE only; fixed equal-weight ensemble; test is not used to select",
        "test_status": "small exploratory chronological holdout; prior study already viewed these observations",
        "feature_columns": {
            feature: input_columns(replace(config, feature_set=feature))
            for feature in feature_sets
        },
        "release_approved": False,
    }
    (output_dir / "study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"metrics": metrics, "predictions": predictions, "summary": summary,
            "output_dir": output_dir, "test_origins": test_origins}


def run_neural_study(frame, config: Config, source: str):
    """Compare pure neural models on raw versus augmented inputs at matched origins."""
    config = resolve_config(config, len(frame))
    if len(frame) != 51 or config.horizons != (0, 3) or config.sample_seconds != 20 or config.selection_horizon != 3:
        raise ValueError("The neural study requires 51 rows and current/60-second horizons at 20-second cadence.")
    if (not config.neural_only or not config.temporal or not config.fine_tune
            or config.window_candidates != (3,) or not config.models or config.recording_column is not None):
        raise ValueError("Use a single recording, neural-only tuning, and fixed three-sample windows.")
    frame = validate_frame(frame, config)
    feature_configs = [replace(config, feature_set=name) for name in NEURAL_STUDY_FEATURES]
    shared_lookback = max(candidate.lookback for candidate in feature_configs)
    feature_configs = [replace(candidate, minimum_lookback=shared_lookback) for candidate in feature_configs]
    folds, final_training, test = development_splits(frame, feature_configs[0])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = Path(config.output_root) / "pytorch_runs" / f"neural_study_{run_id}"
    metric_tables = []
    for seed in config.seed_repeats:
        for feature_config in feature_configs:
            candidate = replace(feature_config, seed=seed, seed_repeats=(seed,))
            print(f"\n=== Neural study: seed={seed}, inputs={candidate.feature_set}", flush=True)
            result = run_experiment(frame, candidate)
            save_results(result, frame, output_dir / f"seed_{seed}" / candidate.feature_set, source)
            fold_scores = (result["fold_metrics"].groupby(
                ["model", "recipe", "horizon_samples"], as_index=False).RMSE.mean()
                .rename(columns={"RMSE": "development_RMSE"}))
            metric_tables.append(result["comparison"].merge(
                fold_scores, on=["model", "recipe", "horizon_samples"], validate="many_to_one"
            ).assign(seed=seed))

    metrics = pd.concat(metric_tables, ignore_index=True)
    summary = (metrics.groupby(["feature_set", "model", "stage", "horizon_samples"], as_index=False)
               .agg(seed_count=("seed", "nunique"), test_n=("test_n", "min"),
                    dev_RMSE=("development_RMSE", "mean"), dev_RMSE_sd=("development_RMSE", "std"),
                    test_RMSE=("RMSE", "mean"), test_RMSE_sd=("RMSE", "std"), test_MAE=("MAE", "mean")))
    ranking = summary.loc[summary.stage.eq("after") & summary.horizon_samples.eq(config.selection_horizon)]
    best = ranking.sort_values(["dev_RMSE", "model", "feature_set"]).iloc[0]
    for name, table in (("summary.csv", summary), ("per_seed_metrics.csv", metrics)):
        table.to_csv(output_dir / name, index=False)
    manifest = {
        "study": "51-row deep-learning-only comparison", "data_source": source, "rows": len(frame),
        "data_sha256": study_data_digest(frame),
        "feature_sets": list(NEURAL_STUDY_FEATURES), "models": list(config.models),
        "feature_columns": {cfg.feature_set: input_columns(cfg) for cfg in feature_configs},
        "seeds": list(config.seed_repeats), "search": config.search, "window": config.window,
        "horizons_samples": list(config.horizons), "selection_horizon": config.selection_horizon,
        "forecast_seconds": [h * config.sample_seconds for h in config.horizons],
        "test_origins": test.tolist(), "final_training_origins": final_training.tolist(),
        "folds": [{"training": training.tolist(), "validation": validation.tolist()} for training, validation in folds],
        "preferred_model": best.model, "preferred_feature_set": best.feature_set,
        "selection_uses": "mean purged development-fold RMSE at 60 seconds; then mean across seeds",
        "test_status": "eight previously viewed simulated forecast origins; exploratory only",
        "reload_parity_verified": True, "release_approved": False,
        "csv_sha256": {p.name: digest(p) for p in output_dir.glob("*.csv")},
    }
    (output_dir / "study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plot_accuracy_study(output_dir)
    return {"summary": summary, "output_dir": output_dir}


def _record_expansion_scores(metric_rows, prediction_rows, frame, actual_all, predictions,
                             origins, seed, feature_set, stage, fold, config):
    actual = actual_all[np.asarray(origins)[:, None] + np.asarray(config.horizons)]
    for model_name, predicted in predictions.items():
        scores = regression_metrics(actual, predicted, config.horizons)
        metric_rows.extend({
            "seed": seed, "feature_set": feature_set, "model": model_name, "stage": stage,
            "fold": fold, "horizon_samples": row.horizon_samples, "RMSE": row.RMSE,
            "MAE": row.MAE, "R2": row.R2, "test_n": len(origins),
        } for row in scores.itertuples(index=False))
        for index, horizon in enumerate(config.horizons):
            prediction_rows.extend({
                "seed": seed, "feature_set": feature_set, "model": model_name,
                "stage": stage, "fold": fold, "origin_index": int(origin),
                "target_timestamp": frame.timestamp.iloc[origin]
                + pd.to_timedelta(horizon * config.sample_seconds, unit="s"),
                "horizon_samples": horizon, "actual": actual[index_origin, index],
                "predicted": predicted[index_origin, index],
            } for index_origin, origin in enumerate(origins))


def run_temporal_study(frame, config, source):
    """Static (current) lineup vs temporal lineup; both see identical validation and test origins."""
    static_config = replace(config, temporal=False)
    print("\n=== STATIC lineup:", static_config.models, "| window:", static_config.window)
    static = run_experiment(frame, static_config)
    print_results(static)
    print("\n=== TEMPORAL lineup:", config.models, "| windows:", config.window_candidates,
          "| inputs:", len(input_columns(config)))
    temporal = run_experiment(frame, config)
    print_results(temporal)
    paired = compare_static_temporal(static, temporal)
    best = {label: results["ranking"].iloc[0] for label, results in (("static", static), ("temporal", temporal))}
    preferred = min(best, key=lambda label: (best[label]["mean"], label))
    print("\nStatic vs temporal (tuned, reused exploratory holdout):")
    print(paired.to_string(index=False))
    print("Development-preferred family:", preferred,
          {label: (row.model, row.recipe, round(float(row["mean"]), 6)) for label, row in best.items()})
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = Path(config.output_root) / "pytorch_runs" / run_id
    save_results(static, frame, output_dir / "static", source)
    save_results(temporal, frame, output_dir / "temporal", source)
    paired.assign(data_source=source).to_csv(output_dir / "static_vs_temporal.csv", index=False)
    manifest = {"data_source": source, "rows": len(frame), "study": "static vs temporal",
                "temporal_inputs": input_columns(config), "window_candidates": list(config.window_candidates),
                "static_selected": static["selected"], "temporal_selected": temporal["selected"],
                "development_preferred_family": preferred,
                "selection_horizon": config.selection_horizon,
                "selection_uses": f"mean development-fold RMSE at horizon {config.selection_horizon}",
                "test_status": "reused exploratory holdout", "release_approved": False}
    (output_dir / "study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plot_results(temporal, output_dir / "temporal")
    plot_static_temporal(static, temporal, paired, output_dir)
    print("Saved results:", output_dir)
    return {"static": static, "temporal": temporal, "static_vs_temporal": paired,
            "preferred_family": preferred, "output_dir": output_dir}


def run_physics_study(frame, config, source):
    """Compare current temporal features with targeted flow/temperature/EMA inputs."""
    standard_config = replace(config, physics_features=False)
    physics_config = replace(config, physics_features=True)
    print("\n=== EXISTING temporal features:", input_columns(standard_config))
    standard = run_experiment(frame, standard_config)
    print_results(standard)
    print("\n=== PHYSICS/EMA features:", input_columns(physics_config))
    physics = run_experiment(frame, physics_config)
    print_results(physics)
    paired = compare_temporal_features(standard, physics)
    best = {
        "existing_temporal": standard["ranking"].iloc[0],
        "physics_ema": physics["ranking"].iloc[0],
    }
    preferred = min(best, key=lambda label: (best[label]["mean"], label))
    print("\nExisting temporal vs physics/EMA (tuned, reused exploratory holdout):")
    print(paired.to_string(index=False))
    print("Development-preferred feature set:", preferred,
          {label: (row.model, row.recipe, round(float(row["mean"]), 6))
           for label, row in best.items()})
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = Path(config.output_root) / "pytorch_runs" / run_id
    save_results(standard, frame, output_dir / "existing_temporal", source)
    save_results(physics, frame, output_dir / "physics_ema", source)
    paired.assign(data_source=source).to_csv(output_dir / "feature_comparison.csv", index=False)
    manifest = {
        "data_source": source, "rows": len(frame), "study": "temporal vs physics/EMA features",
        "horizons_samples": list(config.horizons),
        "forecast_seconds": [h * config.sample_seconds for h in config.horizons],
        "existing_temporal_inputs": input_columns(standard_config),
        "physics_ema_inputs": input_columns(physics_config),
        "window_candidates": list(config.window_candidates),
        "existing_temporal_selected": standard["selected"], "physics_ema_selected": physics["selected"],
        "development_preferred_feature_set": preferred,
        "selection_horizon": config.selection_horizon,
        "selection_uses": f"mean development-fold RMSE at horizon {config.selection_horizon}",
        "test_status": "reused exploratory holdout", "release_approved": False,
    }
    (output_dir / "study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plot_results(standard, output_dir / "existing_temporal")
    plot_results(physics, output_dir / "physics_ema")
    print("Saved results:", output_dir)
    return {"existing_temporal": standard, "physics_ema": physics,
            "feature_comparison": paired, "preferred_feature_set": preferred,
            "output_dir": output_dir}


def run_lagged_study(frame, config, source):
    """Compare physics/EMA inputs before and after adding causal engine-system lags."""
    baseline_config = replace(config, lag_features=False)
    lagged_config = replace(config, lag_features=True)
    print("\n=== PHYSICS/EMA baseline:", input_columns(baseline_config))
    baseline = run_experiment(frame, baseline_config)
    print_results(baseline)
    print("\n=== PHYSICS/EMA plus system lags:", input_columns(lagged_config))
    lagged = run_experiment(frame, lagged_config)
    print_results(lagged)
    paired = compare_temporal_features(baseline, lagged)
    best = {
        "physics_ema": baseline["ranking"].iloc[0],
        "physics_ema_lags": lagged["ranking"].iloc[0],
    }
    preferred = min(best, key=lambda label: (best[label]["mean"], label))
    print("\nPhysics/EMA vs lagged physics/EMA (balanced optimizer/L2 search):")
    print(paired.to_string(index=False))
    print("Development-preferred feature set:", preferred,
          {label: (row.model, row.recipe, round(float(row["mean"]), 6))
           for label, row in best.items()})
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = Path(config.output_root) / "pytorch_runs" / run_id
    save_results(baseline, frame, output_dir / "physics_ema", source)
    save_results(lagged, frame, output_dir / "physics_ema_lags", source)
    paired.assign(data_source=source).to_csv(output_dir / "lag_feature_comparison.csv", index=False)
    manifest = {
        "data_source": source, "rows": len(frame), "study": "physics/EMA with and without system lags",
        "horizons_samples": list(config.horizons),
        "forecast_seconds": [h * config.sample_seconds for h in config.horizons],
        "selection_horizon": config.selection_horizon,
        "selection_uses": f"mean development-fold RMSE at horizon {config.selection_horizon}",
        "lagged_inputs": [f"{name}_lag{lag}" for name in LAGGED_SENSORS for lag in config.lag_steps],
        "window_candidates": list(config.window_candidates),
        "baseline_selected": baseline["selected"], "lagged_selected": lagged["selected"],
        "development_preferred_feature_set": preferred,
        "test_status": "reused exploratory holdout", "release_approved": False,
    }
    (output_dir / "study_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plot_results(baseline, output_dir / "physics_ema")
    plot_results(lagged, output_dir / "physics_ema_lags")
    print("Saved results:", output_dir)
    return {"physics_ema": baseline, "physics_ema_lags": lagged,
            "lag_feature_comparison": paired, "preferred_feature_set": preferred,
            "output_dir": output_dir}


def main(config=CONFIG):
    torch.set_num_threads(2)
    np.random.seed(config.seed)
    if config.data_path is None:
        sample_rows = config.row_limit or 50
        raw, source = generate_sample_data(n_rows=sample_rows, seed=config.seed), "SIMULATED ORIGINAL-SCHEMA SAMPLE"
    else:
        path = Path(config.data_path).expanduser().resolve(strict=True)
        raw = pd.read_csv(path, float_precision="round_trip", nrows=config.row_limit)
        source = f"{'SIMULATED' if config.csv_is_simulated else 'USER-DECLARED MEASURED'} CSV: {path.name}"
    config = resolve_config(config, len(raw))
    print("Data source:", source)
    print(data_audit(raw))
    frame = validate_frame(raw, config)
    print("Selected data-size profile:", config.profile, f"({len(frame)} rows)")
    print("Declared historical span (seconds):", config.lookback * config.sample_seconds)
    print("Forecast horizons (seconds):", tuple(h * config.sample_seconds for h in config.horizons),
          "| selection horizon:", config.selection_horizon * config.sample_seconds)
    print("Model order:", config.models)
    if not config.run_training:
        print("Code-review mode: no model training or performance claims.")
        return {"frame": frame, "data_source": source}
    if config.neural_only:
        return run_neural_study(frame, config, source)
    if config.feature_set == "compare":
        return run_accuracy_study(frame, config, source)
    if config.lag_features:
        return run_lagged_study(frame, config, source)
    if config.physics_features:
        return run_physics_study(frame, config, source)
    if config.temporal:
        return run_temporal_study(frame, config, source)
    results = run_experiment(frame, config)
    print_results(results)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = Path(config.output_root) / "pytorch_runs" / run_id
    save_results(results, frame, output_dir, source)
    plot_results(results, output_dir)
    print("Saved results:", output_dir)
    results["output_dir"] = output_dir
    return results


if __name__ == "__main__":
    main()
