"""Refine red/IR projection with lag alignment, gate sweeps, and window-level R features."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CLEANED_INPUT_FILE = "slow_modulation_outputs/recommended_cleaned_ppg.npz"
GREEN_ANCHOR_INPUT_FILE = "green_beat_outputs/green_beat_anchor.npz"
BASE_PROJECTION_FEATURES_FILE = "red_ir_projection_outputs/red_ir_projection_features.npz"
BASE_PROJECTION_METRICS_FILE = "red_ir_projection_outputs/red_ir_projection_metrics.json"
OUTPUT_DIR = "projection_refinement_outputs"

METRICS_JSON_FILE = "projection_refinement_metrics.json"
GATE_SWEEP_CSV_FILE = "projection_gate_sweep.csv"
WINDOW_R_CSV_FILE = "window_r_features.csv"
REFINED_BEAT_TABLE_CSV_FILE = "projection_refined_beat_table.csv"
FEATURES_NPZ_FILE = "projection_refinement_features.npz"
GATE_SWEEP_PLOT_FILE = "projection_gate_sweep.png"
WINDOW_R_PLOT_FILE = "window_r_comparison.png"
LAG_ALIGNMENT_PLOT_FILE = "lag_alignment_dashboard.png"
SHOW_PLOT = False

RED_HEART_KEY = "red_clean_heart"
IR_HEART_KEY = "ir_clean_heart"
GREEN_HEART_KEY = "green_clean_heart"
RED_SLOW_KEY = "red_clean_slow"
IR_SLOW_KEY = "ir_clean_slow"

MAX_LAG_MS = 100.0
SWEEP_CORR_THRESHOLDS = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
SWEEP_AMPLITUDE_PERCENTILES = [1.0, 3.0, 5.0, 8.0]
SWEEP_R_ROBUST_Z_LIMITS = [2.0, 2.5, 3.0, 3.5]
RECOMMEND_MAX_CV_INCREASE = 0.002
RECOMMEND_MAX_ABS_SLOW_COUPLING = 0.10

WINDOW_SECONDS = 30.0
STEP_SECONDS = 10.0
PLOT_START_SECONDS = 200.0
PLOT_DURATION_SECONDS = 85.0

CHANNEL_COLORS = {
    "red": "tab:blue",
    "ir": "tab:orange",
    "green": "tab:green",
}


def load_npz(path):
    data = np.load(path)
    return {key: data[key] for key in data.files}


def load_json(path):
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def centered(values):
    values = np.asarray(values, dtype=float)
    return values - np.nanmean(values)


def robust_zscore(values):
    values = np.asarray(values, dtype=float)
    centered_values = values - np.nanmedian(values)
    scale = np.nanstd(centered_values)
    if scale <= 0:
        return centered_values
    return centered_values / scale


def rms(values):
    return float(np.sqrt(np.nanmean(np.asarray(values, dtype=float) ** 2)))


def mad(values):
    values = np.asarray(values, dtype=float)
    return float(np.nanmedian(np.abs(values - np.nanmedian(values))))


def robust_sigma(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    return 1.4826 * mad(values)


def safe_corrcoef(a_values, b_values):
    a_values = np.asarray(a_values, dtype=float)
    b_values = np.asarray(b_values, dtype=float)
    mask = np.isfinite(a_values) & np.isfinite(b_values)
    if np.sum(mask) < 3:
        return np.nan
    a_values = a_values[mask]
    b_values = b_values[mask]
    if np.std(a_values) <= 0 or np.std(b_values) <= 0:
        return np.nan
    return float(np.corrcoef(a_values, b_values)[0, 1])


def stat(values, fn, default=np.nan):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return default
    return float(fn(values))


def build_segment(values, peak_sample, relative_offsets, lag_samples):
    sample_indices = int(peak_sample) + relative_offsets + int(lag_samples)
    if sample_indices[0] < 0 or sample_indices[-1] >= len(values):
        return None
    return values[sample_indices].astype(float)


def projection_amplitude(segment_values, template_centered, denominator):
    segment_centered = centered(segment_values)
    return float(np.dot(segment_centered, template_centered) / denominator)


def robust_peak_to_peak(segment_values):
    return float(np.nanpercentile(segment_values, 95) - np.nanpercentile(segment_values, 5))


def best_lag_projection(values, peak_samples, relative_offsets, lag_options, template):
    template_centered = centered(template)
    denominator = float(np.dot(template_centered, template_centered)) + 1e-12
    n_beats = len(peak_samples)
    n_samples = len(relative_offsets)
    segments = np.full((n_beats, n_samples), np.nan)
    zero_lag_corr = np.full(n_beats, np.nan)
    best_corr = np.full(n_beats, np.nan)
    amplitude = np.full(n_beats, np.nan)
    peak_to_peak = np.full(n_beats, np.nan)
    segment_rms = np.full(n_beats, np.nan)
    best_lag_samples = np.full(n_beats, np.nan)
    full_window_available = np.zeros(n_beats, dtype=bool)

    for index, peak_sample in enumerate(peak_samples):
        zero_segment = build_segment(values, peak_sample, relative_offsets, 0)
        if zero_segment is not None:
            zero_lag_corr[index] = safe_corrcoef(centered(zero_segment), template_centered)

        current_best_corr = -np.inf
        current_best_segment = None
        current_best_lag = np.nan
        for lag_samples in lag_options:
            segment_values = build_segment(values, peak_sample, relative_offsets, lag_samples)
            if segment_values is None:
                continue
            corr = safe_corrcoef(centered(segment_values), template_centered)
            if np.isfinite(corr) and corr > current_best_corr:
                current_best_corr = corr
                current_best_segment = segment_values
                current_best_lag = lag_samples

        if current_best_segment is None:
            continue
        segments[index, :] = current_best_segment
        best_corr[index] = current_best_corr
        amplitude[index] = projection_amplitude(current_best_segment, template_centered, denominator)
        peak_to_peak[index] = robust_peak_to_peak(current_best_segment)
        segment_rms[index] = rms(current_best_segment)
        best_lag_samples[index] = current_best_lag
        full_window_available[index] = True

    return {
        "segments": segments,
        "zero_lag_corr": zero_lag_corr,
        "best_corr": best_corr,
        "amplitude": amplitude,
        "abs_amplitude": np.abs(amplitude),
        "peak_to_peak": peak_to_peak,
        "segment_rms": segment_rms,
        "best_lag_samples": best_lag_samples,
        "full_window_available": full_window_available,
    }


def segment_values_at_lags(values, peak_samples, relative_offsets, lag_samples_by_beat):
    segments = np.full((len(peak_samples), len(relative_offsets)), np.nan)
    for index, peak_sample in enumerate(peak_samples):
        lag_samples = lag_samples_by_beat[index]
        if not np.isfinite(lag_samples):
            continue
        segment_values = build_segment(values, peak_sample, relative_offsets, int(lag_samples))
        if segment_values is not None:
            segments[index, :] = segment_values
    return segments


def compute_aligned_features(cleaned, anchor):
    sample_rate_hz = float(cleaned["sample_rate_hz"])
    peak_samples = anchor["valid_peak_samples"].astype(int)
    peak_times = anchor["valid_peak_times_seconds"].astype(float)
    relative_time = anchor["beat_relative_time_seconds"].astype(float)
    relative_offsets = np.round(relative_time * sample_rate_hz).astype(int)
    template = anchor["green_heart_template"].astype(float)
    max_lag_samples = int(round(MAX_LAG_MS / 1000.0 * sample_rate_hz))
    lag_options = np.arange(-max_lag_samples, max_lag_samples + 1, dtype=int)

    red = best_lag_projection(
        cleaned[RED_HEART_KEY].astype(float),
        peak_samples,
        relative_offsets,
        lag_options,
        template,
    )
    ir = best_lag_projection(
        cleaned[IR_HEART_KEY].astype(float),
        peak_samples,
        relative_offsets,
        lag_options,
        template,
    )
    green = best_lag_projection(
        cleaned[GREEN_HEART_KEY].astype(float),
        peak_samples,
        relative_offsets,
        np.array([0], dtype=int),
        template,
    )

    red_slow_segments = segment_values_at_lags(
        cleaned[RED_SLOW_KEY].astype(float),
        peak_samples,
        relative_offsets,
        red["best_lag_samples"],
    )
    ir_slow_segments = segment_values_at_lags(
        cleaned[IR_SLOW_KEY].astype(float),
        peak_samples,
        relative_offsets,
        ir["best_lag_samples"],
    )
    red_ir_slow_strength = np.array(
        [
            0.5 * (rms(red_slow_segments[index]) + rms(ir_slow_segments[index]))
            if np.all(np.isfinite(red_slow_segments[index])) and np.all(np.isfinite(ir_slow_segments[index]))
            else np.nan
            for index in range(len(peak_samples))
        ],
        dtype=float,
    )
    red_ir_segment_corr = np.array(
        [
            safe_corrcoef(red["segments"][index], ir["segments"][index])
            for index in range(len(peak_samples))
        ],
        dtype=float,
    )

    r_proj = red["abs_amplitude"] / (ir["abs_amplitude"] + 1e-12)
    r_peak_to_peak = red["peak_to_peak"] / (ir["peak_to_peak"] + 1e-12)
    full_window_available = red["full_window_available"] & ir["full_window_available"] & green["full_window_available"]

    return {
        "sample_rate_hz": sample_rate_hz,
        "peak_samples": peak_samples,
        "peak_times": peak_times,
        "relative_time": relative_time,
        "relative_offsets": relative_offsets,
        "lag_options_samples": lag_options,
        "green_template": template,
        "red_segments": red["segments"],
        "ir_segments": ir["segments"],
        "green_segments": green["segments"],
        "red_zero_lag_corr": red["zero_lag_corr"],
        "ir_zero_lag_corr": ir["zero_lag_corr"],
        "red_best_corr": red["best_corr"],
        "ir_best_corr": ir["best_corr"],
        "green_template_corr": green["best_corr"],
        "red_amplitude": red["amplitude"],
        "ir_amplitude": ir["amplitude"],
        "green_amplitude": green["amplitude"],
        "red_abs_amplitude": red["abs_amplitude"],
        "ir_abs_amplitude": ir["abs_amplitude"],
        "r_proj": r_proj,
        "red_peak_to_peak": red["peak_to_peak"],
        "ir_peak_to_peak": ir["peak_to_peak"],
        "r_peak_to_peak": r_peak_to_peak,
        "red_segment_rms": red["segment_rms"],
        "ir_segment_rms": ir["segment_rms"],
        "red_best_lag_samples": red["best_lag_samples"],
        "ir_best_lag_samples": ir["best_lag_samples"],
        "red_best_lag_ms": red["best_lag_samples"] / sample_rate_hz * 1000.0,
        "ir_best_lag_ms": ir["best_lag_samples"] / sample_rate_hz * 1000.0,
        "red_ir_segment_corr": red_ir_segment_corr,
        "red_ir_slow_strength": red_ir_slow_strength,
        "full_window_available": full_window_available,
    }


def quality_mask_for_params(features, corr_threshold, amplitude_percentile, r_robust_z_limit):
    red_corr_ok = features["red_best_corr"] >= corr_threshold
    ir_corr_ok = features["ir_best_corr"] >= corr_threshold
    corr_ok = features["full_window_available"] & red_corr_ok & ir_corr_ok
    red_values = features["red_abs_amplitude"][corr_ok & np.isfinite(features["red_abs_amplitude"])]
    ir_values = features["ir_abs_amplitude"][corr_ok & np.isfinite(features["ir_abs_amplitude"])]
    if len(red_values) == 0 or len(ir_values) == 0:
        empty = np.zeros(len(features["peak_samples"]), dtype=bool)
        return {
            "valid_mask": empty,
            "corr_ok": corr_ok,
            "amplitude_ok": empty,
            "r_outlier_ok": empty,
            "r_robust_z": np.full(len(features["peak_samples"]), np.nan),
            "red_min_amplitude": np.nan,
            "ir_min_amplitude": np.nan,
            "median_log_r": np.nan,
            "sigma_log_r": np.nan,
        }

    red_min_amplitude = float(np.nanpercentile(red_values, amplitude_percentile))
    ir_min_amplitude = float(np.nanpercentile(ir_values, amplitude_percentile))
    amplitude_ok = (
        corr_ok
        & (features["red_abs_amplitude"] >= red_min_amplitude)
        & (features["ir_abs_amplitude"] >= ir_min_amplitude)
        & np.isfinite(features["r_proj"])
        & (features["r_proj"] > 0)
    )

    r_robust_z = np.full(len(features["peak_samples"]), np.nan)
    if np.sum(amplitude_ok) < 5:
        r_outlier_ok = np.zeros(len(features["peak_samples"]), dtype=bool)
        median_log_r = np.nan
        sigma_log_r = np.nan
    else:
        log_r = np.log(features["r_proj"][amplitude_ok])
        median_log_r = float(np.nanmedian(log_r))
        sigma_log_r = robust_sigma(log_r)
        if np.isfinite(sigma_log_r) and sigma_log_r > 1e-12:
            positive = np.isfinite(features["r_proj"]) & (features["r_proj"] > 0)
            r_robust_z[positive] = (np.log(features["r_proj"][positive]) - median_log_r) / sigma_log_r
            r_outlier_ok = np.abs(r_robust_z) <= r_robust_z_limit
        else:
            r_robust_z[amplitude_ok] = 0.0
            r_outlier_ok = amplitude_ok.copy()
    valid_mask = amplitude_ok & r_outlier_ok
    return {
        "valid_mask": valid_mask,
        "corr_ok": corr_ok,
        "amplitude_ok": amplitude_ok,
        "r_outlier_ok": r_outlier_ok,
        "r_robust_z": r_robust_z,
        "red_min_amplitude": red_min_amplitude,
        "ir_min_amplitude": ir_min_amplitude,
        "median_log_r": median_log_r,
        "sigma_log_r": sigma_log_r,
    }


def metrics_for_mask(features, mask):
    r_proj = features["r_proj"][mask]
    log_r = np.log(r_proj[np.isfinite(r_proj) & (r_proj > 0)])
    slow_strength = features["red_ir_slow_strength"][mask]
    slow_mask = np.isfinite(slow_strength) & np.isfinite(r_proj) & (r_proj > 0)
    if np.sum(slow_mask) >= 3:
        slow_coupling = safe_corrcoef(np.log(r_proj[slow_mask]), slow_strength[slow_mask])
    else:
        slow_coupling = np.nan
    return {
        "valid_projection_count": int(np.sum(mask)),
        "valid_projection_fraction": float(np.sum(mask) / len(mask)) if len(mask) else np.nan,
        "r_proj_median": stat(r_proj, np.nanmedian),
        "r_proj_mean": stat(r_proj, np.nanmean),
        "r_proj_std": stat(r_proj, np.nanstd),
        "r_proj_cv": stat(r_proj, lambda values: np.nanstd(values) / (np.nanmean(values) + 1e-12)),
        "r_proj_mad": stat(r_proj, mad),
        "r_proj_p05": stat(r_proj, lambda values: np.nanpercentile(values, 5)),
        "r_proj_p95": stat(r_proj, lambda values: np.nanpercentile(values, 95)),
        "log_r_proj_mad": stat(log_r, mad),
        "r_proj_slow_coupling": slow_coupling,
        "red_template_corr_median": stat(features["red_best_corr"][mask], np.nanmedian),
        "red_template_corr_p05": stat(features["red_best_corr"][mask], lambda values: np.nanpercentile(values, 5)),
        "ir_template_corr_median": stat(features["ir_best_corr"][mask], np.nanmedian),
        "ir_template_corr_p05": stat(features["ir_best_corr"][mask], lambda values: np.nanpercentile(values, 5)),
        "red_ir_projection_amp_corr": safe_corrcoef(
            features["red_abs_amplitude"][mask],
            features["ir_abs_amplitude"][mask],
        ),
        "red_ir_segment_corr_median": stat(features["red_ir_segment_corr"][mask], np.nanmedian),
        "red_abs_lag_ms_median": stat(np.abs(features["red_best_lag_ms"][mask]), np.nanmedian),
        "red_abs_lag_ms_p95": stat(np.abs(features["red_best_lag_ms"][mask]), lambda values: np.nanpercentile(values, 95)),
        "ir_abs_lag_ms_median": stat(np.abs(features["ir_best_lag_ms"][mask]), np.nanmedian),
        "ir_abs_lag_ms_p95": stat(np.abs(features["ir_best_lag_ms"][mask]), lambda values: np.nanpercentile(values, 95)),
    }


def run_gate_sweep(features):
    rows = []
    for corr_threshold in SWEEP_CORR_THRESHOLDS:
        for amplitude_percentile in SWEEP_AMPLITUDE_PERCENTILES:
            for r_robust_z_limit in SWEEP_R_ROBUST_Z_LIMITS:
                quality = quality_mask_for_params(
                    features,
                    corr_threshold,
                    amplitude_percentile,
                    r_robust_z_limit,
                )
                mask = quality["valid_mask"]
                metrics = metrics_for_mask(features, mask)
                rows.append(
                    {
                        "corr_threshold": corr_threshold,
                        "amplitude_percentile": amplitude_percentile,
                        "r_robust_z_limit": r_robust_z_limit,
                        "red_min_amplitude": quality["red_min_amplitude"],
                        "ir_min_amplitude": quality["ir_min_amplitude"],
                        "median_log_r": quality["median_log_r"],
                        "sigma_log_r": quality["sigma_log_r"],
                        **metrics,
                    }
                )
    return rows


def choose_recommended_sweep(rows, base_metrics):
    base_cv = (
        base_metrics.get("r_proj", {}).get("r_proj_cv")
        if base_metrics
        else np.nan
    )
    candidates = []
    for row in rows:
        if row["valid_projection_count"] < 50 or not np.isfinite(row["r_proj_cv"]):
            continue
        if np.isfinite(base_cv) and row["r_proj_cv"] > base_cv + RECOMMEND_MAX_CV_INCREASE:
            continue
        if np.isfinite(row["r_proj_slow_coupling"]) and abs(row["r_proj_slow_coupling"]) > RECOMMEND_MAX_ABS_SLOW_COUPLING:
            continue
        candidates.append(row)

    if candidates:
        return max(
            candidates,
            key=lambda row: (
                row["valid_projection_fraction"],
                -row["r_proj_cv"],
                -abs(row["r_proj_slow_coupling"]) if np.isfinite(row["r_proj_slow_coupling"]) else -999,
            ),
        )

    return max(
        rows,
        key=lambda row: (
            row["valid_projection_fraction"]
            - 2.0 * max(row["r_proj_cv"] - (base_cv if np.isfinite(base_cv) else row["r_proj_cv"]), 0.0)
            - 0.25 * (abs(row["r_proj_slow_coupling"]) if np.isfinite(row["r_proj_slow_coupling"]) else 1.0)
        ),
    )


def compute_window_features(features, recommended_mask, base_features):
    peak_times = features["peak_times"]
    if len(peak_times) == 0:
        return []
    start_time = float(np.nanmin(peak_times))
    end_time = float(np.nanmax(peak_times))
    window_seconds = WINDOW_SECONDS
    step_seconds = STEP_SECONDS
    rows = []
    window_start = start_time
    while window_start + window_seconds <= end_time + 1e-9:
        window_end = window_start + window_seconds
        in_window = (peak_times >= window_start) & (peak_times < window_end)
        valid = in_window & recommended_mask
        total_count = int(np.sum(in_window))
        valid_count = int(np.sum(valid))
        r_values = features["r_proj"][valid]
        weights = (
            np.clip(features["red_best_corr"][valid], 0.0, 1.0)
            * np.clip(features["ir_best_corr"][valid], 0.0, 1.0)
        )
        if valid_count and np.sum(weights) > 0:
            weighted_mean = float(np.sum(weights * r_values) / np.sum(weights))
        else:
            weighted_mean = np.nan

        base_valid = in_window & base_features["is_valid_projection"]
        base_r = base_features["r_proj"][base_valid]
        base_p2p = base_features["r_peak_to_peak"][base_valid]
        rows.append(
            {
                "window_start_seconds": float(window_start),
                "window_end_seconds": float(window_end),
                "window_center_seconds": float((window_start + window_end) / 2.0),
                "total_beat_count": total_count,
                "valid_beat_count": valid_count,
                "valid_fraction": float(valid_count / total_count) if total_count else np.nan,
                "r_proj_median": stat(r_values, np.nanmedian),
                "r_proj_weighted_mean": weighted_mean,
                "r_proj_mad": stat(r_values, mad),
                "r_proj_cv": stat(r_values, lambda values: np.nanstd(values) / (np.nanmean(values) + 1e-12)),
                "r_proj_p05": stat(r_values, lambda values: np.nanpercentile(values, 5)),
                "r_proj_p95": stat(r_values, lambda values: np.nanpercentile(values, 95)),
                "base_r_proj_median": stat(base_r, np.nanmedian),
                "base_r_proj_mad": stat(base_r, mad),
                "base_valid_fraction": float(np.sum(base_valid) / total_count) if total_count else np.nan,
                "base_p2p_r_median": stat(base_p2p, np.nanmedian),
                "base_p2p_r_mad": stat(base_p2p, mad),
                "red_lag_median_ms": stat(features["red_best_lag_ms"][valid], np.nanmedian),
                "ir_lag_median_ms": stat(features["ir_best_lag_ms"][valid], np.nanmedian),
                "red_template_corr_median": stat(features["red_best_corr"][valid], np.nanmedian),
                "ir_template_corr_median": stat(features["ir_best_corr"][valid], np.nanmedian),
            }
        )
        window_start += step_seconds
    return rows


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_ready(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(payload, output_path):
    with output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(json_ready(payload), file_obj, ensure_ascii=False, indent=2)


def write_csv(rows, output_path):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_refined_beat_rows(features, quality):
    rows = []
    for index in range(len(features["peak_samples"])):
        rows.append(
            {
                "beat_index": index,
                "peak_sample": int(features["peak_samples"][index]),
                "peak_time_seconds": float(features["peak_times"][index]),
                "red_best_lag_ms": float(features["red_best_lag_ms"][index]) if np.isfinite(features["red_best_lag_ms"][index]) else np.nan,
                "ir_best_lag_ms": float(features["ir_best_lag_ms"][index]) if np.isfinite(features["ir_best_lag_ms"][index]) else np.nan,
                "red_zero_lag_corr": float(features["red_zero_lag_corr"][index]) if np.isfinite(features["red_zero_lag_corr"][index]) else np.nan,
                "ir_zero_lag_corr": float(features["ir_zero_lag_corr"][index]) if np.isfinite(features["ir_zero_lag_corr"][index]) else np.nan,
                "red_best_corr": float(features["red_best_corr"][index]) if np.isfinite(features["red_best_corr"][index]) else np.nan,
                "ir_best_corr": float(features["ir_best_corr"][index]) if np.isfinite(features["ir_best_corr"][index]) else np.nan,
                "red_projection_amplitude": float(features["red_amplitude"][index]) if np.isfinite(features["red_amplitude"][index]) else np.nan,
                "ir_projection_amplitude": float(features["ir_amplitude"][index]) if np.isfinite(features["ir_amplitude"][index]) else np.nan,
                "red_abs_projection_amplitude": float(features["red_abs_amplitude"][index]) if np.isfinite(features["red_abs_amplitude"][index]) else np.nan,
                "ir_abs_projection_amplitude": float(features["ir_abs_amplitude"][index]) if np.isfinite(features["ir_abs_amplitude"][index]) else np.nan,
                "r_proj": float(features["r_proj"][index]) if np.isfinite(features["r_proj"][index]) else np.nan,
                "r_proj_robust_z": float(quality["r_robust_z"][index]) if np.isfinite(quality["r_robust_z"][index]) else np.nan,
                "r_peak_to_peak": float(features["r_peak_to_peak"][index]) if np.isfinite(features["r_peak_to_peak"][index]) else np.nan,
                "red_ir_segment_corr": float(features["red_ir_segment_corr"][index]) if np.isfinite(features["red_ir_segment_corr"][index]) else np.nan,
                "red_ir_slow_strength": float(features["red_ir_slow_strength"][index]) if np.isfinite(features["red_ir_slow_strength"][index]) else np.nan,
                "corr_ok": bool(quality["corr_ok"][index]),
                "amplitude_ok": bool(quality["amplitude_ok"][index]),
                "r_outlier_ok": bool(quality["r_outlier_ok"][index]),
                "is_valid_refined": bool(quality["valid_mask"][index]),
            }
        )
    return rows


def choose_plot_time_mask(peak_times):
    start = PLOT_START_SECONDS
    end = PLOT_START_SECONDS + PLOT_DURATION_SECONDS
    mask = (peak_times >= start) & (peak_times <= end)
    if np.sum(mask) < 10:
        mask = np.ones_like(peak_times, dtype=bool)
        start = float(np.nanmin(peak_times))
        end = float(np.nanmax(peak_times))
    return mask, start, end


def plot_gate_sweep(rows, recommended_row, output_path):
    valid_fraction = np.array([row["valid_projection_fraction"] for row in rows], dtype=float)
    r_cv = np.array([row["r_proj_cv"] for row in rows], dtype=float)
    slow_coupling = np.array([abs(row["r_proj_slow_coupling"]) if np.isfinite(row["r_proj_slow_coupling"]) else np.nan for row in rows])
    corr_thresholds = np.array([row["corr_threshold"] for row in rows], dtype=float)
    amp_percentiles = np.array([row["amplitude_percentile"] for row in rows], dtype=float)

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(13, 12))
    fig.suptitle("Projection refinement gate sweep", fontsize=15, y=0.995)

    scatter = axes[0].scatter(
        valid_fraction,
        r_cv,
        c=slow_coupling,
        s=70,
        cmap="viridis_r",
        alpha=0.85,
    )
    axes[0].scatter(
        [recommended_row["valid_projection_fraction"]],
        [recommended_row["r_proj_cv"]],
        marker="*",
        s=220,
        color="tab:red",
        label="recommended",
        zorder=3,
    )
    axes[0].set_title("Trade-off: more valid beats vs lower Rproj CV")
    axes[0].set_xlabel("valid projection fraction (higher is better)")
    axes[0].set_ylabel("Rproj CV (lower is better)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")
    cbar = fig.colorbar(scatter, ax=axes[0])
    cbar.set_label("|Rproj slow coupling| (lower is better)")

    unique_corr = sorted(set(corr_thresholds))
    corr_medians = [
        np.nanmedian(valid_fraction[corr_thresholds == value])
        for value in unique_corr
    ]
    corr_cvs = [
        np.nanmedian(r_cv[corr_thresholds == value])
        for value in unique_corr
    ]
    axes[1].plot(unique_corr, corr_medians, marker="o", color="tab:green", label="median valid fraction")
    axes1b = axes[1].twinx()
    axes1b.plot(unique_corr, corr_cvs, marker="o", color="tab:red", label="median Rproj CV")
    axes[1].set_title("Effect of template-correlation threshold")
    axes[1].set_xlabel("correlation threshold")
    axes[1].set_ylabel("valid fraction")
    axes1b.set_ylabel("Rproj CV")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")
    axes1b.legend(loc="lower right")

    unique_amp = sorted(set(amp_percentiles))
    amp_medians = [
        np.nanmedian(valid_fraction[amp_percentiles == value])
        for value in unique_amp
    ]
    amp_cvs = [
        np.nanmedian(r_cv[amp_percentiles == value])
        for value in unique_amp
    ]
    axes[2].plot(unique_amp, amp_medians, marker="o", color="tab:green", label="median valid fraction")
    axes2b = axes[2].twinx()
    axes2b.plot(unique_amp, amp_cvs, marker="o", color="tab:red", label="median Rproj CV")
    axes[2].set_title("Effect of minimum-amplitude percentile")
    axes[2].set_xlabel("minimum amplitude percentile")
    axes[2].set_ylabel("valid fraction")
    axes2b.set_ylabel("Rproj CV")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")
    axes2b.legend(loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def plot_lag_alignment(features, recommended_mask, output_path):
    peak_times = features["peak_times"]
    plot_mask, _, _ = choose_plot_time_mask(peak_times)
    valid_plot = plot_mask & recommended_mask

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(15, 12))
    fig.suptitle("Small-lag alignment dashboard", fontsize=15, y=0.995)

    axes[0].plot(peak_times[plot_mask], features["red_best_lag_ms"][plot_mask], color=CHANNEL_COLORS["red"], linewidth=0.9, label="red lag")
    axes[0].plot(peak_times[plot_mask], features["ir_best_lag_ms"][plot_mask], color=CHANNEL_COLORS["ir"], linewidth=0.9, label="IR lag")
    axes[0].scatter(peak_times[valid_plot], features["red_best_lag_ms"][valid_plot], color=CHANNEL_COLORS["red"], s=14)
    axes[0].scatter(peak_times[valid_plot], features["ir_best_lag_ms"][valid_plot], color=CHANNEL_COLORS["ir"], s=14)
    axes[0].axhline(0, color="black", linestyle="--", linewidth=0.9)
    axes[0].set_title("Best lag per beat; valid refined beats are highlighted")
    axes[0].set_ylabel("lag (ms)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    bins = np.arange(-MAX_LAG_MS - 10, MAX_LAG_MS + 11, 20)
    axes[1].hist(features["red_best_lag_ms"][recommended_mask], bins=bins, alpha=0.55, color=CHANNEL_COLORS["red"], label="red valid")
    axes[1].hist(features["ir_best_lag_ms"][recommended_mask], bins=bins, alpha=0.55, color=CHANNEL_COLORS["ir"], label="IR valid")
    axes[1].set_title("Valid-beat lag distribution")
    axes[1].set_xlabel("lag (ms)")
    axes[1].set_ylabel("count")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    axes[2].scatter(features["red_zero_lag_corr"], features["red_best_corr"], color=CHANNEL_COLORS["red"], alpha=0.55, s=18, label="red")
    axes[2].scatter(features["ir_zero_lag_corr"], features["ir_best_corr"], color=CHANNEL_COLORS["ir"], alpha=0.55, s=18, label="IR")
    axes[2].plot([-1, 1], [-1, 1], color="black", linestyle="--", linewidth=0.9, label="no improvement line")
    axes[2].set_xlim(-1, 1.02)
    axes[2].set_ylim(-1, 1.02)
    axes[2].set_title("Correlation before vs after lag search")
    axes[2].set_xlabel("zero-lag template correlation")
    axes[2].set_ylabel("best-lag template correlation")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def plot_window_r_comparison(window_rows, output_path):
    centers = np.array([row["window_center_seconds"] for row in window_rows], dtype=float)
    refined = np.array([row["r_proj_median"] for row in window_rows], dtype=float)
    refined_weighted = np.array([row["r_proj_weighted_mean"] for row in window_rows], dtype=float)
    base = np.array([row["base_r_proj_median"] for row in window_rows], dtype=float)
    p2p = np.array([row["base_p2p_r_median"] for row in window_rows], dtype=float)
    valid_fraction = np.array([row["valid_fraction"] for row in window_rows], dtype=float)
    base_valid_fraction = np.array([row["base_valid_fraction"] for row in window_rows], dtype=float)
    r_mad = np.array([row["r_proj_mad"] for row in window_rows], dtype=float)
    red_lag = np.array([row["red_lag_median_ms"] for row in window_rows], dtype=float)
    ir_lag = np.array([row["ir_lag_median_ms"] for row in window_rows], dtype=float)

    fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(15, 14), sharex=True)
    fig.suptitle("Window-level R feature comparison", fontsize=15, y=0.995)

    axes[0].plot(centers, refined, marker="o", color="tab:green", label="refined Rproj median")
    axes[0].plot(centers, refined_weighted, marker="o", color="tab:olive", alpha=0.85, label="refined weighted mean")
    axes[0].plot(centers, base, marker="o", color="0.40", alpha=0.75, label="stage-4 Rproj median")
    axes[0].plot(centers, p2p, marker="o", color="tab:purple", alpha=0.75, label="stage-4 p2p R median")
    axes[0].set_title("Window R features")
    axes[0].set_ylabel("R")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(centers, valid_fraction, marker="o", color="tab:green", label="refined valid fraction")
    axes[1].plot(centers, base_valid_fraction, marker="o", color="0.45", label="stage-4 valid fraction")
    axes[1].set_title("Window valid-beat fraction")
    axes[1].set_ylabel("fraction")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right")

    axes[2].plot(centers, r_mad, marker="o", color="tab:red", label="refined Rproj MAD")
    axes[2].set_title("Window R stability")
    axes[2].set_ylabel("MAD")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    axes[3].plot(centers, red_lag, marker="o", color=CHANNEL_COLORS["red"], label="red median lag")
    axes[3].plot(centers, ir_lag, marker="o", color=CHANNEL_COLORS["ir"], label="IR median lag")
    axes[3].axhline(0, color="black", linestyle="--", linewidth=0.9)
    axes[3].set_title("Window median lag")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("lag (ms)")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def write_features_npz(features, quality, recommended_row, output_path):
    mask = quality["valid_mask"]
    np.savez_compressed(
        output_path,
        sample_rate_hz=features["sample_rate_hz"],
        peak_samples=features["peak_samples"],
        peak_times_seconds=features["peak_times"],
        valid_peak_samples=features["peak_samples"][mask],
        valid_peak_times_seconds=features["peak_times"][mask],
        beat_relative_time_seconds=features["relative_time"],
        green_template=features["green_template"],
        red_aligned_segments=features["red_segments"],
        ir_aligned_segments=features["ir_segments"],
        green_segments=features["green_segments"],
        red_best_lag_ms=features["red_best_lag_ms"],
        ir_best_lag_ms=features["ir_best_lag_ms"],
        red_zero_lag_corr=features["red_zero_lag_corr"],
        ir_zero_lag_corr=features["ir_zero_lag_corr"],
        red_best_corr=features["red_best_corr"],
        ir_best_corr=features["ir_best_corr"],
        red_projection_amplitude=features["red_amplitude"],
        ir_projection_amplitude=features["ir_amplitude"],
        r_proj=features["r_proj"],
        r_proj_robust_z=quality["r_robust_z"],
        r_peak_to_peak=features["r_peak_to_peak"],
        red_ir_segment_corr=features["red_ir_segment_corr"],
        red_ir_slow_strength=features["red_ir_slow_strength"],
        is_valid_refined=mask,
        recommended_corr_threshold=recommended_row["corr_threshold"],
        recommended_amplitude_percentile=recommended_row["amplitude_percentile"],
        recommended_r_robust_z_limit=recommended_row["r_robust_z_limit"],
    )


def print_summary(metrics):
    recommended = metrics["recommended"]
    baseline = metrics["baseline_stage4"]
    print("=== Projection refinement summary ===")
    print(
        "recommended gate: "
        f"corr>={recommended['corr_threshold']:.2f}, "
        f"amp_pct={recommended['amplitude_percentile']:.1f}, "
        f"R_z<={recommended['r_robust_z_limit']:.1f}"
    )
    print(
        f"valid_fraction: {baseline['valid_projection_fraction']:.3f} -> "
        f"{recommended['valid_projection_fraction']:.3f} "
        f"({baseline['valid_projection_count']} -> {recommended['valid_projection_count']})"
    )
    print(
        f"Rproj median: {baseline['r_proj_median']:.4f} -> {recommended['r_proj_median']:.4f}; "
        f"CV: {baseline['r_proj_cv']:.4f} -> {recommended['r_proj_cv']:.4f}; "
        f"MAD: {baseline['r_proj_mad']:.4f} -> {recommended['r_proj_mad']:.4f}"
    )
    print(
        f"corr median after lag: red={recommended['red_template_corr_median']:.3f}, "
        f"IR={recommended['ir_template_corr_median']:.3f}; "
        f"amp corr={recommended['red_ir_projection_amp_corr']:.3f}"
    )
    print(
        f"abs lag p95: red={recommended['red_abs_lag_ms_p95']:.1f} ms, "
        f"IR={recommended['ir_abs_lag_ms_p95']:.1f} ms; "
        f"slow coupling={recommended['r_proj_slow_coupling']:.3f}"
    )


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    cleaned = load_npz(CLEANED_INPUT_FILE)
    anchor = load_npz(GREEN_ANCHOR_INPUT_FILE)
    base_features = load_npz(BASE_PROJECTION_FEATURES_FILE)
    base_metrics_json = load_json(BASE_PROJECTION_METRICS_FILE)

    features = compute_aligned_features(cleaned, anchor)
    sweep_rows = run_gate_sweep(features)
    recommended_row = choose_recommended_sweep(sweep_rows, base_metrics_json)
    recommended_quality = quality_mask_for_params(
        features,
        recommended_row["corr_threshold"],
        recommended_row["amplitude_percentile"],
        recommended_row["r_robust_z_limit"],
    )
    recommended_mask = recommended_quality["valid_mask"]
    recommended_metrics = metrics_for_mask(features, recommended_mask)
    window_rows = compute_window_features(features, recommended_mask, base_features)
    beat_rows = build_refined_beat_rows(features, recommended_quality)

    baseline_stage4 = {
        "valid_projection_count": base_metrics_json.get("beats", {}).get("valid_projection_count", np.nan),
        "valid_projection_fraction": base_metrics_json.get("beats", {}).get("valid_projection_fraction", np.nan),
        "r_proj_median": base_metrics_json.get("r_proj", {}).get("r_proj_median", np.nan),
        "r_proj_cv": base_metrics_json.get("r_proj", {}).get("r_proj_cv", np.nan),
        "r_proj_mad": base_metrics_json.get("r_proj", {}).get("r_proj_mad", np.nan),
        "r_proj_slow_coupling": base_metrics_json.get("r_proj", {}).get("r_proj_slow_coupling", np.nan),
    }
    metrics_payload = {
        "config": {
            "cleaned_input_file": CLEANED_INPUT_FILE,
            "green_anchor_input_file": GREEN_ANCHOR_INPUT_FILE,
            "base_projection_features_file": BASE_PROJECTION_FEATURES_FILE,
            "max_lag_ms": MAX_LAG_MS,
            "sweep_corr_thresholds": SWEEP_CORR_THRESHOLDS,
            "sweep_amplitude_percentiles": SWEEP_AMPLITUDE_PERCENTILES,
            "sweep_r_robust_z_limits": SWEEP_R_ROBUST_Z_LIMITS,
            "recommend_max_cv_increase": RECOMMEND_MAX_CV_INCREASE,
            "recommend_max_abs_slow_coupling": RECOMMEND_MAX_ABS_SLOW_COUPLING,
            "window_seconds": WINDOW_SECONDS,
            "step_seconds": STEP_SECONDS,
        },
        "baseline_stage4": baseline_stage4,
        "recommended": {
            **recommended_row,
            **recommended_metrics,
            "red_min_amplitude": recommended_quality["red_min_amplitude"],
            "ir_min_amplitude": recommended_quality["ir_min_amplitude"],
            "median_log_r": recommended_quality["median_log_r"],
            "sigma_log_r": recommended_quality["sigma_log_r"],
            "valid_projection_count_delta_vs_stage4": (
                recommended_metrics["valid_projection_count"] - baseline_stage4["valid_projection_count"]
                if np.isfinite(baseline_stage4["valid_projection_count"])
                else np.nan
            ),
            "valid_projection_fraction_delta_vs_stage4": (
                recommended_metrics["valid_projection_fraction"] - baseline_stage4["valid_projection_fraction"]
                if np.isfinite(baseline_stage4["valid_projection_fraction"])
                else np.nan
            ),
            "r_proj_cv_delta_vs_stage4": (
                recommended_metrics["r_proj_cv"] - baseline_stage4["r_proj_cv"]
                if np.isfinite(baseline_stage4["r_proj_cv"])
                else np.nan
            ),
        },
        "window_summary": {
            "window_count": len(window_rows),
            "median_window_valid_fraction": stat([row["valid_fraction"] for row in window_rows], np.nanmedian),
            "median_window_r_proj_median": stat([row["r_proj_median"] for row in window_rows], np.nanmedian),
            "median_window_r_proj_mad": stat([row["r_proj_mad"] for row in window_rows], np.nanmedian),
            "median_base_window_valid_fraction": stat([row["base_valid_fraction"] for row in window_rows], np.nanmedian),
        },
    }

    write_json(metrics_payload, output_dir / METRICS_JSON_FILE)
    write_csv(sweep_rows, output_dir / GATE_SWEEP_CSV_FILE)
    write_csv(window_rows, output_dir / WINDOW_R_CSV_FILE)
    write_csv(beat_rows, output_dir / REFINED_BEAT_TABLE_CSV_FILE)
    write_features_npz(features, recommended_quality, recommended_row, output_dir / FEATURES_NPZ_FILE)
    plot_gate_sweep(sweep_rows, recommended_row, output_dir / GATE_SWEEP_PLOT_FILE)
    plot_lag_alignment(features, recommended_mask, output_dir / LAG_ALIGNMENT_PLOT_FILE)
    plot_window_r_comparison(window_rows, output_dir / WINDOW_R_PLOT_FILE)

    print_summary(metrics_payload)
    print(f"metrics_json: {(output_dir / METRICS_JSON_FILE).resolve()}")
    print(f"gate_sweep_csv: {(output_dir / GATE_SWEEP_CSV_FILE).resolve()}")
    print(f"window_r_csv: {(output_dir / WINDOW_R_CSV_FILE).resolve()}")
    print(f"refined_beat_table_csv: {(output_dir / REFINED_BEAT_TABLE_CSV_FILE).resolve()}")
    print(f"features_npz: {(output_dir / FEATURES_NPZ_FILE).resolve()}")
    print(f"gate_sweep_plot: {(output_dir / GATE_SWEEP_PLOT_FILE).resolve()}")
    print(f"window_r_plot: {(output_dir / WINDOW_R_PLOT_FILE).resolve()}")
    print(f"lag_alignment_plot: {(output_dir / LAG_ALIGNMENT_PLOT_FILE).resolve()}")


if __name__ == "__main__":
    main()
