"""Project red/IR heartbeat amplitudes inside green-anchored beat windows."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CLEANED_INPUT_FILE = "slow_modulation_outputs/recommended_cleaned_ppg.npz"
GREEN_ANCHOR_INPUT_FILE = "green_beat_outputs/green_beat_anchor.npz"
OUTPUT_DIR = "red_ir_projection_outputs"
METRICS_JSON_FILE = "red_ir_projection_metrics.json"
PROJECTION_TABLE_CSV_FILE = "red_ir_projection_table.csv"
FEATURES_NPZ_FILE = "red_ir_projection_features.npz"
R_TIMELINE_PLOT_FILE = "r_projection_timeline.png"
OVERLAY_PLOT_FILE = "red_ir_projection_overlay.png"
QUALITY_DASHBOARD_FILE = "projection_quality_dashboard.png"
SHOW_PLOT = False

RED_HEART_KEY = "red_clean_heart"
IR_HEART_KEY = "ir_clean_heart"
GREEN_HEART_KEY = "green_clean_heart"
RED_SLOW_KEY = "red_clean_slow"
IR_SLOW_KEY = "ir_clean_slow"

MIN_TEMPLATE_CORR = 0.30
MIN_AMPLITUDE_PERCENTILE = 5.0
MAX_LOG_R_ROBUST_Z = 2.5
PLOT_START_SECONDS = 200.0
PLOT_DURATION_SECONDS = 85.0
MAX_OVERLAY_BEATS = 180


CHANNEL_COLORS = {
    "red": "tab:blue",
    "ir": "tab:orange",
    "green": "tab:green",
}


def robust_zscore(values):
    values = np.asarray(values, dtype=float)
    centered = values - np.median(values)
    scale = np.std(centered)
    if scale <= 0:
        return centered
    return centered / scale


def centered(values):
    values = np.asarray(values, dtype=float)
    return values - np.nanmean(values)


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


def load_npz(path):
    data = np.load(path)
    return {key: data[key] for key in data.files}


def relative_samples(anchor_data, sample_rate_hz):
    return np.round(anchor_data["beat_relative_time_seconds"] * sample_rate_hz).astype(int)


def build_segments(values, peak_samples, relative_sample_offsets):
    segments = np.full((len(peak_samples), len(relative_sample_offsets)), np.nan)
    full_window_available = np.zeros(len(peak_samples), dtype=bool)
    for index, peak_sample in enumerate(peak_samples):
        sample_indices = int(peak_sample) + relative_sample_offsets
        if sample_indices[0] < 0 or sample_indices[-1] >= len(values):
            continue
        segments[index, :] = values[sample_indices]
        full_window_available[index] = True
    return segments, full_window_available


def projection_amplitudes(segments, template):
    template_centered = centered(template)
    denominator = float(np.dot(template_centered, template_centered)) + 1e-12
    amplitudes = np.full(len(segments), np.nan)
    correlations = np.full(len(segments), np.nan)
    for index, segment_values in enumerate(segments):
        if not np.all(np.isfinite(segment_values)):
            continue
        segment_centered = centered(segment_values)
        amplitudes[index] = float(np.dot(segment_centered, template_centered) / denominator)
        correlations[index] = safe_corrcoef(segment_centered, template_centered)
    return amplitudes, correlations


def robust_peak_to_peak(segments):
    values = np.full(len(segments), np.nan)
    for index, segment_values in enumerate(segments):
        if np.all(np.isfinite(segment_values)):
            values[index] = float(np.nanpercentile(segment_values, 95) - np.nanpercentile(segment_values, 5))
    return values


def segment_rms_values(segments):
    values = np.full(len(segments), np.nan)
    for index, segment_values in enumerate(segments):
        if np.all(np.isfinite(segment_values)):
            values[index] = rms(segment_values)
    return values


def initial_amplitude_threshold(abs_amplitudes, base_mask):
    values = abs_amplitudes[base_mask & np.isfinite(abs_amplitudes)]
    if len(values) == 0:
        return np.nan
    return float(np.nanpercentile(values, MIN_AMPLITUDE_PERCENTILE))


def log_r_outlier_mask(r_proj, base_mask):
    mask = base_mask & np.isfinite(r_proj) & (r_proj > 0)
    robust_z = np.full(len(r_proj), np.nan)
    if np.sum(mask) < 5:
        robust_z[mask] = 0.0
        return np.ones(len(r_proj), dtype=bool), robust_z, np.nan, np.nan

    log_r = np.log(r_proj[mask])
    median_log_r = float(np.nanmedian(log_r))
    sigma_log_r = robust_sigma(log_r)
    if not np.isfinite(sigma_log_r) or sigma_log_r <= 1e-12:
        robust_z[mask] = 0.0
        return np.ones(len(r_proj), dtype=bool), robust_z, median_log_r, sigma_log_r

    all_log_r = np.full(len(r_proj), np.nan)
    positive = np.isfinite(r_proj) & (r_proj > 0)
    all_log_r[positive] = np.log(r_proj[positive])
    robust_z[positive] = (all_log_r[positive] - median_log_r) / sigma_log_r
    return np.abs(robust_z) <= MAX_LOG_R_ROBUST_Z, robust_z, median_log_r, sigma_log_r


def compute_projection(cleaned, anchor):
    sample_rate_hz = float(cleaned["sample_rate_hz"])
    peak_samples = anchor["valid_peak_samples"].astype(int)
    peak_times = anchor["valid_peak_times_seconds"].astype(float)
    rel_samples = relative_samples(anchor, sample_rate_hz)
    relative_time = anchor["beat_relative_time_seconds"].astype(float)
    green_template = anchor["green_heart_template"].astype(float)

    red_segments, red_full = build_segments(cleaned[RED_HEART_KEY].astype(float), peak_samples, rel_samples)
    ir_segments, ir_full = build_segments(cleaned[IR_HEART_KEY].astype(float), peak_samples, rel_samples)
    green_segments, green_full = build_segments(cleaned[GREEN_HEART_KEY].astype(float), peak_samples, rel_samples)
    red_slow_segments, _ = build_segments(cleaned[RED_SLOW_KEY].astype(float), peak_samples, rel_samples)
    ir_slow_segments, _ = build_segments(cleaned[IR_SLOW_KEY].astype(float), peak_samples, rel_samples)

    red_amplitude, red_template_corr = projection_amplitudes(red_segments, green_template)
    ir_amplitude, ir_template_corr = projection_amplitudes(ir_segments, green_template)
    green_amplitude, green_template_corr = projection_amplitudes(green_segments, green_template)
    red_ir_segment_corr = np.array(
        [safe_corrcoef(red_segments[index], ir_segments[index]) for index in range(len(peak_samples))],
        dtype=float,
    )

    red_abs_amplitude = np.abs(red_amplitude)
    ir_abs_amplitude = np.abs(ir_amplitude)
    r_proj = red_abs_amplitude / (ir_abs_amplitude + 1e-12)
    red_peak_to_peak = robust_peak_to_peak(red_segments)
    ir_peak_to_peak = robust_peak_to_peak(ir_segments)
    r_peak_to_peak = red_peak_to_peak / (ir_peak_to_peak + 1e-12)
    red_segment_rms = segment_rms_values(red_segments)
    ir_segment_rms = segment_rms_values(ir_segments)
    red_ir_slow_strength = np.array(
        [
            0.5 * (rms(red_slow_segments[index]) + rms(ir_slow_segments[index]))
            if np.all(np.isfinite(red_slow_segments[index])) and np.all(np.isfinite(ir_slow_segments[index]))
            else np.nan
            for index in range(len(peak_samples))
        ],
        dtype=float,
    )

    full_window_available = red_full & ir_full & green_full
    red_corr_ok = red_template_corr >= MIN_TEMPLATE_CORR
    ir_corr_ok = ir_template_corr >= MIN_TEMPLATE_CORR
    corr_ok = full_window_available & red_corr_ok & ir_corr_ok
    red_min_amplitude = initial_amplitude_threshold(red_abs_amplitude, corr_ok)
    ir_min_amplitude = initial_amplitude_threshold(ir_abs_amplitude, corr_ok)
    red_amplitude_ok = red_abs_amplitude >= red_min_amplitude if np.isfinite(red_min_amplitude) else np.zeros(len(peak_samples), dtype=bool)
    ir_amplitude_ok = ir_abs_amplitude >= ir_min_amplitude if np.isfinite(ir_min_amplitude) else np.zeros(len(peak_samples), dtype=bool)
    amplitude_ok = corr_ok & red_amplitude_ok & ir_amplitude_ok
    r_outlier_ok, r_proj_robust_z, median_log_r, sigma_log_r = log_r_outlier_mask(r_proj, amplitude_ok)
    is_valid_projection = amplitude_ok & r_outlier_ok

    rows = []
    for index in range(len(peak_samples)):
        rows.append(
            {
                "beat_index": index,
                "peak_sample": int(peak_samples[index]),
                "peak_time_seconds": float(peak_times[index]),
                "red_projection_amplitude": float(red_amplitude[index]) if np.isfinite(red_amplitude[index]) else np.nan,
                "ir_projection_amplitude": float(ir_amplitude[index]) if np.isfinite(ir_amplitude[index]) else np.nan,
                "green_projection_amplitude": float(green_amplitude[index]) if np.isfinite(green_amplitude[index]) else np.nan,
                "red_abs_projection_amplitude": float(red_abs_amplitude[index]) if np.isfinite(red_abs_amplitude[index]) else np.nan,
                "ir_abs_projection_amplitude": float(ir_abs_amplitude[index]) if np.isfinite(ir_abs_amplitude[index]) else np.nan,
                "r_proj": float(r_proj[index]) if np.isfinite(r_proj[index]) else np.nan,
                "red_template_corr": float(red_template_corr[index]) if np.isfinite(red_template_corr[index]) else np.nan,
                "ir_template_corr": float(ir_template_corr[index]) if np.isfinite(ir_template_corr[index]) else np.nan,
                "green_template_corr": float(green_template_corr[index]) if np.isfinite(green_template_corr[index]) else np.nan,
                "red_ir_segment_corr": float(red_ir_segment_corr[index]) if np.isfinite(red_ir_segment_corr[index]) else np.nan,
                "red_peak_to_peak": float(red_peak_to_peak[index]) if np.isfinite(red_peak_to_peak[index]) else np.nan,
                "ir_peak_to_peak": float(ir_peak_to_peak[index]) if np.isfinite(ir_peak_to_peak[index]) else np.nan,
                "r_peak_to_peak": float(r_peak_to_peak[index]) if np.isfinite(r_peak_to_peak[index]) else np.nan,
                "red_segment_rms": float(red_segment_rms[index]) if np.isfinite(red_segment_rms[index]) else np.nan,
                "ir_segment_rms": float(ir_segment_rms[index]) if np.isfinite(ir_segment_rms[index]) else np.nan,
                "red_ir_slow_strength": float(red_ir_slow_strength[index]) if np.isfinite(red_ir_slow_strength[index]) else np.nan,
                "r_proj_robust_z": float(r_proj_robust_z[index]) if np.isfinite(r_proj_robust_z[index]) else np.nan,
                "full_window_available": bool(full_window_available[index]),
                "red_corr_ok": bool(red_corr_ok[index]),
                "ir_corr_ok": bool(ir_corr_ok[index]),
                "red_amplitude_ok": bool(red_amplitude_ok[index]),
                "ir_amplitude_ok": bool(ir_amplitude_ok[index]),
                "r_outlier_ok": bool(r_outlier_ok[index]),
                "is_valid_projection": bool(is_valid_projection[index]),
            }
        )

    arrays = {
        "sample_rate_hz": sample_rate_hz,
        "peak_samples": peak_samples,
        "peak_times": peak_times,
        "relative_time": relative_time,
        "green_template": green_template,
        "red_segments": red_segments,
        "ir_segments": ir_segments,
        "green_segments": green_segments,
        "red_amplitude": red_amplitude,
        "ir_amplitude": ir_amplitude,
        "green_amplitude": green_amplitude,
        "r_proj": r_proj,
        "r_proj_robust_z": r_proj_robust_z,
        "red_template_corr": red_template_corr,
        "ir_template_corr": ir_template_corr,
        "green_template_corr": green_template_corr,
        "red_ir_segment_corr": red_ir_segment_corr,
        "red_peak_to_peak": red_peak_to_peak,
        "ir_peak_to_peak": ir_peak_to_peak,
        "r_peak_to_peak": r_peak_to_peak,
        "red_segment_rms": red_segment_rms,
        "ir_segment_rms": ir_segment_rms,
        "red_ir_slow_strength": red_ir_slow_strength,
        "full_window_available": full_window_available,
        "red_corr_ok": red_corr_ok,
        "ir_corr_ok": ir_corr_ok,
        "red_amplitude_ok": red_amplitude_ok,
        "ir_amplitude_ok": ir_amplitude_ok,
        "r_outlier_ok": r_outlier_ok,
        "is_valid_projection": is_valid_projection,
        "red_min_amplitude": red_min_amplitude,
        "ir_min_amplitude": ir_min_amplitude,
        "median_log_r": median_log_r,
        "sigma_log_r": sigma_log_r,
    }
    return rows, arrays


def finite_values(rows, key, valid_only=True):
    values = []
    for row in rows:
        if valid_only and not row["is_valid_projection"]:
            continue
        value = row[key]
        if isinstance(value, (int, float)) and np.isfinite(value):
            values.append(float(value))
    return np.array(values, dtype=float)


def stat(values, fn, default=np.nan):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return default
    return float(fn(values))


def fraction(count, denominator):
    if denominator <= 0:
        return np.nan
    return float(count / denominator)


def compute_metrics(rows, arrays):
    total_count = len(rows)
    valid_count = int(np.sum(arrays["is_valid_projection"]))
    corr_rejected_count = int(np.sum(arrays["full_window_available"] & ~(arrays["red_corr_ok"] & arrays["ir_corr_ok"])))
    amplitude_base = arrays["full_window_available"] & arrays["red_corr_ok"] & arrays["ir_corr_ok"]
    amplitude_rejected_count = int(np.sum(amplitude_base & ~(arrays["red_amplitude_ok"] & arrays["ir_amplitude_ok"])))
    r_base = amplitude_base & arrays["red_amplitude_ok"] & arrays["ir_amplitude_ok"]
    r_outlier_rejected_count = int(np.sum(r_base & ~arrays["r_outlier_ok"]))

    r_proj = finite_values(rows, "r_proj")
    r_peak_to_peak = finite_values(rows, "r_peak_to_peak")
    red_amp = finite_values(rows, "red_abs_projection_amplitude")
    ir_amp = finite_values(rows, "ir_abs_projection_amplitude")
    red_corr = finite_values(rows, "red_template_corr")
    ir_corr = finite_values(rows, "ir_template_corr")
    green_corr = finite_values(rows, "green_template_corr")
    red_ir_segment_corr = finite_values(rows, "red_ir_segment_corr")
    slow_strength = finite_values(rows, "red_ir_slow_strength")
    r_robust_z = finite_values(rows, "r_proj_robust_z")

    valid_mask = arrays["is_valid_projection"]
    log_r = np.log(arrays["r_proj"][valid_mask & np.isfinite(arrays["r_proj"]) & (arrays["r_proj"] > 0)])
    slow_for_corr = arrays["red_ir_slow_strength"][valid_mask]
    r_for_corr = arrays["r_proj"][valid_mask]
    corr_mask = np.isfinite(slow_for_corr) & np.isfinite(r_for_corr) & (r_for_corr > 0)
    if np.sum(corr_mask) >= 3:
        r_slow_coupling = safe_corrcoef(np.log(r_for_corr[corr_mask]), slow_for_corr[corr_mask])
    else:
        r_slow_coupling = np.nan

    metrics = {
        "config": {
            "cleaned_input_file": CLEANED_INPUT_FILE,
            "green_anchor_input_file": GREEN_ANCHOR_INPUT_FILE,
            "min_template_corr": MIN_TEMPLATE_CORR,
            "min_amplitude_percentile": MIN_AMPLITUDE_PERCENTILE,
            "max_log_r_robust_z": MAX_LOG_R_ROBUST_Z,
            "red_min_projection_amplitude": arrays["red_min_amplitude"],
            "ir_min_projection_amplitude": arrays["ir_min_amplitude"],
            "median_log_r_for_outlier_gate": arrays["median_log_r"],
            "sigma_log_r_for_outlier_gate": arrays["sigma_log_r"],
        },
        "beats": {
            "source_green_valid_beat_count": total_count,
            "valid_projection_count": valid_count,
            "valid_projection_fraction": fraction(valid_count, total_count),
            "corr_rejected_count": corr_rejected_count,
            "amplitude_rejected_count": amplitude_rejected_count,
            "r_outlier_rejected_count": r_outlier_rejected_count,
        },
        "projection": {
            "red_abs_amplitude_median": stat(red_amp, np.median),
            "ir_abs_amplitude_median": stat(ir_amp, np.median),
            "red_abs_amplitude_cv": stat(red_amp, lambda values: np.std(values) / (np.mean(values) + 1e-12)),
            "ir_abs_amplitude_cv": stat(ir_amp, lambda values: np.std(values) / (np.mean(values) + 1e-12)),
            "red_ir_projection_amp_corr": safe_corrcoef(
                np.abs(arrays["red_amplitude"][valid_mask]),
                np.abs(arrays["ir_amplitude"][valid_mask]),
            ),
            "red_template_corr_median": stat(red_corr, np.median),
            "red_template_corr_p05": stat(red_corr, lambda values: np.percentile(values, 5)),
            "ir_template_corr_median": stat(ir_corr, np.median),
            "ir_template_corr_p05": stat(ir_corr, lambda values: np.percentile(values, 5)),
            "green_template_corr_median": stat(green_corr, np.median),
            "red_ir_segment_corr_median": stat(red_ir_segment_corr, np.median),
        },
        "r_proj": {
            "r_proj_median": stat(r_proj, np.median),
            "r_proj_mean": stat(r_proj, np.mean),
            "r_proj_std": stat(r_proj, np.std),
            "r_proj_cv": stat(r_proj, lambda values: np.std(values) / (np.mean(values) + 1e-12)),
            "r_proj_mad": stat(r_proj, mad),
            "r_proj_p05": stat(r_proj, lambda values: np.percentile(values, 5)),
            "r_proj_p95": stat(r_proj, lambda values: np.percentile(values, 95)),
            "log_r_proj_mad": stat(log_r, mad),
            "r_proj_robust_z_abs_p95": stat(np.abs(r_robust_z), lambda values: np.percentile(values, 95)),
            "r_proj_slow_coupling": r_slow_coupling,
        },
        "peak_to_peak_reference": {
            "r_peak_to_peak_median": stat(r_peak_to_peak, np.median),
            "r_peak_to_peak_cv": stat(r_peak_to_peak, lambda values: np.std(values) / (np.mean(values) + 1e-12)),
            "r_peak_to_peak_mad": stat(r_peak_to_peak, mad),
        },
    }
    return metrics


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


def write_metrics_json(metrics, output_path):
    with output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(json_ready(metrics), file_obj, ensure_ascii=False, indent=2)


def write_projection_table(rows, output_path):
    fieldnames = [
        "beat_index",
        "peak_sample",
        "peak_time_seconds",
        "red_projection_amplitude",
        "ir_projection_amplitude",
        "green_projection_amplitude",
        "red_abs_projection_amplitude",
        "ir_abs_projection_amplitude",
        "r_proj",
        "red_template_corr",
        "ir_template_corr",
        "green_template_corr",
        "red_ir_segment_corr",
        "red_peak_to_peak",
        "ir_peak_to_peak",
        "r_peak_to_peak",
        "red_segment_rms",
        "ir_segment_rms",
        "red_ir_slow_strength",
        "r_proj_robust_z",
        "full_window_available",
        "red_corr_ok",
        "ir_corr_ok",
        "red_amplitude_ok",
        "ir_amplitude_ok",
        "r_outlier_ok",
        "is_valid_projection",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_features_npz(cleaned, anchor, arrays, output_path):
    valid_mask = arrays["is_valid_projection"]
    np.savez_compressed(
        output_path,
        sample_rate_hz=arrays["sample_rate_hz"],
        time_seconds=cleaned["time_seconds"],
        observed_mask=cleaned["observed_mask"],
        peak_samples=arrays["peak_samples"],
        peak_times_seconds=arrays["peak_times"],
        valid_peak_samples=arrays["peak_samples"][valid_mask],
        valid_peak_times_seconds=arrays["peak_times"][valid_mask],
        beat_relative_time_seconds=arrays["relative_time"],
        green_template=arrays["green_template"],
        red_heart_segments=arrays["red_segments"],
        ir_heart_segments=arrays["ir_segments"],
        green_heart_segments=arrays["green_segments"],
        red_projection_amplitude=arrays["red_amplitude"],
        ir_projection_amplitude=arrays["ir_amplitude"],
        green_projection_amplitude=arrays["green_amplitude"],
        r_proj=arrays["r_proj"],
        r_proj_robust_z=arrays["r_proj_robust_z"],
        red_template_corr=arrays["red_template_corr"],
        ir_template_corr=arrays["ir_template_corr"],
        green_template_corr=arrays["green_template_corr"],
        red_ir_segment_corr=arrays["red_ir_segment_corr"],
        red_peak_to_peak=arrays["red_peak_to_peak"],
        ir_peak_to_peak=arrays["ir_peak_to_peak"],
        r_peak_to_peak=arrays["r_peak_to_peak"],
        red_ir_slow_strength=arrays["red_ir_slow_strength"],
        is_valid_projection=valid_mask,
        source_green_valid_peak_samples=anchor["valid_peak_samples"],
        source_green_valid_peak_times_seconds=anchor["valid_peak_times_seconds"],
    )


def choose_plot_mask(peak_times):
    start_seconds = PLOT_START_SECONDS
    end_seconds = PLOT_START_SECONDS + PLOT_DURATION_SECONDS
    mask = (peak_times >= start_seconds) & (peak_times <= end_seconds)
    if np.sum(mask) < 10:
        mask = np.ones_like(peak_times, dtype=bool)
        start_seconds = float(np.nanmin(peak_times))
        end_seconds = float(np.nanmax(peak_times))
    return mask, start_seconds, end_seconds


def plot_r_timeline(rows, metrics, output_path):
    peak_times = np.array([row["peak_time_seconds"] for row in rows], dtype=float)
    r_proj = np.array([row["r_proj"] for row in rows], dtype=float)
    r_peak_to_peak = np.array([row["r_peak_to_peak"] for row in rows], dtype=float)
    red_amp = np.array([row["red_abs_projection_amplitude"] for row in rows], dtype=float)
    ir_amp = np.array([row["ir_abs_projection_amplitude"] for row in rows], dtype=float)
    slow_strength = np.array([row["red_ir_slow_strength"] for row in rows], dtype=float)
    is_valid = np.array([row["is_valid_projection"] for row in rows], dtype=bool)
    mask, _, _ = choose_plot_mask(peak_times)
    window_mask = mask & np.isfinite(r_proj)

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(15, 11), sharex=True)
    fig.suptitle("Beat-synchronous red/IR R projection timeline", fontsize=15, y=0.995)

    axes[0].plot(peak_times[window_mask], r_proj[window_mask], color="0.72", linewidth=0.8)
    valid_window = window_mask & is_valid
    rejected_window = window_mask & ~is_valid
    axes[0].scatter(peak_times[valid_window], r_proj[valid_window], s=16, color="tab:green", label="valid Rproj")
    if np.any(rejected_window):
        axes[0].scatter(peak_times[rejected_window], r_proj[rejected_window], s=24, color="tab:red", marker="x", label="rejected")
    median_r = metrics["r_proj"]["r_proj_median"]
    p05 = metrics["r_proj"]["r_proj_p05"]
    p95 = metrics["r_proj"]["r_proj_p95"]
    if np.isfinite(median_r):
        axes[0].axhline(median_r, color="black", linestyle="-", linewidth=1.0, label="median")
    if np.isfinite(p05) and np.isfinite(p95):
        axes[0].axhspan(p05, p95, color="tab:green", alpha=0.08, label="valid p05-p95")
    axes[0].set_title("Rproj = abs(red projection amplitude) / abs(IR projection amplitude)")
    axes[0].set_ylabel("Rproj")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(peak_times[mask], red_amp[mask], color=CHANNEL_COLORS["red"], linewidth=0.9, label="red abs projection")
    axes[1].plot(peak_times[mask], ir_amp[mask], color=CHANNEL_COLORS["ir"], linewidth=0.9, label="IR abs projection")
    axes[1].set_title("Projected AC amplitudes per beat")
    axes[1].set_ylabel("AC amplitude")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    axes[2].plot(peak_times[mask], r_peak_to_peak[mask], color="tab:purple", linewidth=0.9, label="peak-to-peak R")
    axes_slow = axes[2].twinx()
    axes_slow.plot(peak_times[mask], slow_strength[mask], color="tab:orange", linewidth=0.8, alpha=0.75, label="red/IR slow strength")
    axes[2].set_title("Peak-to-peak R reference and slow-strength context")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("R p2p")
    axes_slow.set_ylabel("slow RMS")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper left")
    axes_slow.legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def overlay_indices(valid_indices):
    if len(valid_indices) <= MAX_OVERLAY_BEATS:
        return valid_indices
    selected = np.linspace(0, len(valid_indices) - 1, MAX_OVERLAY_BEATS).round().astype(int)
    return valid_indices[selected]


def plot_projection_overlay(arrays, output_path):
    valid_indices = np.flatnonzero(arrays["is_valid_projection"])
    selected_indices = overlay_indices(valid_indices)
    relative_time = arrays["relative_time"]
    red_segments_z = np.array([robust_zscore(row) for row in arrays["red_segments"]])
    ir_segments_z = np.array([robust_zscore(row) for row in arrays["ir_segments"]])
    green_template_z = robust_zscore(arrays["green_template"])

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(12, 9), sharex=True)
    fig.suptitle("Red/IR beat segments aligned by green anchors", fontsize=15, y=0.995)

    for index in selected_indices:
        axes[0].plot(relative_time, red_segments_z[index], color=CHANNEL_COLORS["red"], alpha=0.08, linewidth=0.8)
    axes[0].plot(relative_time, np.nanmedian(red_segments_z[valid_indices], axis=0), color=CHANNEL_COLORS["red"], linewidth=2.0, label="red median")
    axes[0].plot(relative_time, green_template_z, color="black", linewidth=1.4, linestyle="--", label="green template")
    axes[0].axvline(0, color="tab:red", linestyle=":", linewidth=1.0)
    axes[0].set_title(f"Red valid beat overlay ({len(valid_indices)} valid beats, showing up to {MAX_OVERLAY_BEATS})")
    axes[0].set_ylabel("per-beat z-score")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    for index in selected_indices:
        axes[1].plot(relative_time, ir_segments_z[index], color=CHANNEL_COLORS["ir"], alpha=0.08, linewidth=0.8)
    axes[1].plot(relative_time, np.nanmedian(ir_segments_z[valid_indices], axis=0), color=CHANNEL_COLORS["ir"], linewidth=2.0, label="IR median")
    axes[1].plot(relative_time, green_template_z, color="black", linewidth=1.4, linestyle="--", label="green template")
    axes[1].axvline(0, color="tab:red", linestyle=":", linewidth=1.0)
    axes[1].set_title("IR valid beat overlay")
    axes[1].set_xlabel("Time around green anchor (s)")
    axes[1].set_ylabel("per-beat z-score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def plot_quality_dashboard(rows, output_path):
    peak_times = np.array([row["peak_time_seconds"] for row in rows], dtype=float)
    red_corr = np.array([row["red_template_corr"] for row in rows], dtype=float)
    ir_corr = np.array([row["ir_template_corr"] for row in rows], dtype=float)
    red_amp = np.array([row["red_abs_projection_amplitude"] for row in rows], dtype=float)
    ir_amp = np.array([row["ir_abs_projection_amplitude"] for row in rows], dtype=float)
    r_robust_z = np.array([row["r_proj_robust_z"] for row in rows], dtype=float)
    red_ir_corr = np.array([row["red_ir_segment_corr"] for row in rows], dtype=float)
    is_valid = np.array([row["is_valid_projection"] for row in rows], dtype=bool)

    fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(15, 13), sharex=True)
    fig.suptitle("Red/IR projection quality dashboard", fontsize=15, y=0.995)

    axes[0].plot(peak_times, red_corr, color=CHANNEL_COLORS["red"], linewidth=0.8, label="red-template corr")
    axes[0].plot(peak_times, ir_corr, color=CHANNEL_COLORS["ir"], linewidth=0.8, label="IR-template corr")
    axes[0].axhline(MIN_TEMPLATE_CORR, color="black", linestyle="--", linewidth=1.0, label="corr threshold")
    axes[0].set_title("Template correlation")
    axes[0].set_ylabel("corr")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right")

    axes[1].plot(peak_times, red_amp, color=CHANNEL_COLORS["red"], linewidth=0.8, label="red abs projection")
    axes[1].plot(peak_times, ir_amp, color=CHANNEL_COLORS["ir"], linewidth=0.8, label="IR abs projection")
    axes[1].set_title("Projection amplitude")
    axes[1].set_ylabel("AC amplitude")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    axes[2].plot(peak_times, r_robust_z, color="0.70", linewidth=0.8)
    axes[2].scatter(peak_times[is_valid], r_robust_z[is_valid], color="tab:green", s=12, label="valid")
    if np.any(~is_valid):
        axes[2].scatter(peak_times[~is_valid], r_robust_z[~is_valid], color="tab:red", marker="x", s=18, label="rejected")
    axes[2].axhline(MAX_LOG_R_ROBUST_Z, color="black", linestyle="--", linewidth=1.0)
    axes[2].axhline(-MAX_LOG_R_ROBUST_Z, color="black", linestyle="--", linewidth=1.0, label="R robust-z gate")
    axes[2].set_title("Rproj robust outlier gate")
    axes[2].set_ylabel("log-R robust z")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    axes[3].plot(peak_times, red_ir_corr, color="tab:purple", linewidth=0.8, label="red/IR segment corr")
    axes[3].scatter(peak_times[is_valid], red_ir_corr[is_valid], color="tab:green", s=12)
    if np.any(~is_valid):
        axes[3].scatter(peak_times[~is_valid], red_ir_corr[~is_valid], color="tab:red", marker="x", s=18)
    axes[3].set_title("Red/IR segment correlation")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("corr")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def print_summary(metrics):
    beats = metrics["beats"]
    proj = metrics["projection"]
    r_proj = metrics["r_proj"]
    p2p = metrics["peak_to_peak_reference"]
    print("=== Red/IR beat-synchronous projection summary ===")
    print(
        f"valid_projection={beats['valid_projection_count']}/"
        f"{beats['source_green_valid_beat_count']} "
        f"({beats['valid_projection_fraction']:.3f})"
    )
    print(
        f"Rproj median={r_proj['r_proj_median']:.4f}, "
        f"cv={r_proj['r_proj_cv']:.4f}, "
        f"mad={r_proj['r_proj_mad']:.4f}, "
        f"p05-p95={r_proj['r_proj_p05']:.4f}-{r_proj['r_proj_p95']:.4f}"
    )
    print(
        f"corr median: red={proj['red_template_corr_median']:.3f}, "
        f"IR={proj['ir_template_corr_median']:.3f}, "
        f"red/IR amp corr={proj['red_ir_projection_amp_corr']:.3f}"
    )
    print(
        f"reject counts: corr={beats['corr_rejected_count']}, "
        f"amplitude={beats['amplitude_rejected_count']}, "
        f"R_outlier={beats['r_outlier_rejected_count']}"
    )
    print(
        f"p2p reference: median={p2p['r_peak_to_peak_median']:.4f}, "
        f"cv={p2p['r_peak_to_peak_cv']:.4f}"
    )


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    cleaned = load_npz(CLEANED_INPUT_FILE)
    anchor = load_npz(GREEN_ANCHOR_INPUT_FILE)
    rows, arrays = compute_projection(cleaned, anchor)
    metrics = compute_metrics(rows, arrays)

    write_metrics_json(metrics, output_dir / METRICS_JSON_FILE)
    write_projection_table(rows, output_dir / PROJECTION_TABLE_CSV_FILE)
    write_features_npz(cleaned, anchor, arrays, output_dir / FEATURES_NPZ_FILE)
    plot_r_timeline(rows, metrics, output_dir / R_TIMELINE_PLOT_FILE)
    plot_projection_overlay(arrays, output_dir / OVERLAY_PLOT_FILE)
    plot_quality_dashboard(rows, output_dir / QUALITY_DASHBOARD_FILE)

    print_summary(metrics)
    print(f"metrics_json: {(output_dir / METRICS_JSON_FILE).resolve()}")
    print(f"projection_table_csv: {(output_dir / PROJECTION_TABLE_CSV_FILE).resolve()}")
    print(f"features_npz: {(output_dir / FEATURES_NPZ_FILE).resolve()}")
    print(f"r_timeline_plot: {(output_dir / R_TIMELINE_PLOT_FILE).resolve()}")
    print(f"overlay_plot: {(output_dir / OVERLAY_PLOT_FILE).resolve()}")
    print(f"quality_dashboard: {(output_dir / QUALITY_DASHBOARD_FILE).resolve()}")


if __name__ == "__main__":
    main()
