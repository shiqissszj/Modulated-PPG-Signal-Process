"""Detect green-channel heartbeat anchors and export beat-level quality evidence."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal


INPUT_FILE = "slow_modulation_outputs/recommended_cleaned_ppg.npz"
OUTPUT_DIR = "green_beat_outputs"
METRICS_JSON_FILE = "green_beat_metrics.json"
BEAT_TABLE_CSV_FILE = "green_beat_table.csv"
ANCHOR_NPZ_FILE = "green_beat_anchor.npz"
PEAK_DETECTION_PLOT_FILE = "green_peak_detection.png"
BEAT_OVERLAY_PLOT_FILE = "green_beat_overlay.png"
QUALITY_TIMELINE_PLOT_FILE = "green_quality_timeline.png"
SHOW_PLOT = False

GREEN_AC_KEY = "green_clean_ac"
GREEN_HEART_KEY = "green_clean_heart"
HEART_BAND = (0.70, 1.80)
WELCH_NPERSEG = 4096

PEAK_POLARITY = "auto"  # auto, positive, or negative
MIN_HR_BPM = 40.0
MAX_HR_BPM = 150.0
PEAK_PROMINENCE_Z = 0.70
PEAK_SMOOTH_SECONDS = 0.06
MIN_TEMPLATE_CORR = 0.80
MAX_SEGMENT_RMS_ROBUST_Z = 4.0

BEAT_PRE_SECONDS = 0.35
BEAT_POST_SECONDS = 0.55
PLOT_START_SECONDS = 200.0
PLOT_DURATION_SECONDS = 45.0
MAX_OVERLAY_BEATS = 180


def robust_zscore(values):
    values = np.asarray(values, dtype=float)
    centered = values - np.median(values)
    scale = np.std(centered)
    if scale <= 0:
        return centered
    return centered / scale


def odd_window_size(seconds, sample_rate_hz):
    size = max(5, int(round(seconds * sample_rate_hz)))
    if size % 2 == 0:
        size += 1
    return size


def smooth_for_peaks(values, sample_rate_hz):
    window_size = odd_window_size(PEAK_SMOOTH_SECONDS, sample_rate_hz)
    if window_size <= 3:
        return values
    return signal.savgol_filter(values, window_size, polyorder=2)


def welch_psd(values, sample_rate_hz):
    values = signal.detrend(values.astype(float))
    nperseg = min(WELCH_NPERSEG, len(values))
    return signal.welch(values, fs=sample_rate_hz, nperseg=nperseg, noverlap=nperseg // 2)


def peak_in_band(frequencies, power, band):
    mask = (frequencies >= band[0]) & (frequencies <= band[1])
    if not np.any(mask):
        return np.nan, np.nan
    band_frequencies = frequencies[mask]
    band_power_values = power[mask]
    peak_index = int(np.argmax(band_power_values))
    return float(band_frequencies[peak_index]), float(band_power_values[peak_index])


def heart_frequency_from_psd(green_heart, sample_rate_hz):
    frequencies, power = welch_psd(robust_zscore(green_heart), sample_rate_hz)
    heart_peak_hz, heart_peak_power = peak_in_band(frequencies, power, HEART_BAND)
    return {
        "heart_peak_hz": heart_peak_hz,
        "heart_peak_power": heart_peak_power,
        "estimated_hr_bpm": heart_peak_hz * 60.0 if np.isfinite(heart_peak_hz) else np.nan,
        "frequencies": frequencies,
        "power": power,
    }


def find_candidate_peaks(signal_for_peaks, sample_rate_hz):
    min_distance = int(round((60.0 / MAX_HR_BPM) * sample_rate_hz))
    min_distance = max(1, min_distance)
    return signal.find_peaks(
        signal_for_peaks,
        distance=min_distance,
        prominence=PEAK_PROMINENCE_Z,
    )


def polarity_score(peaks, prominences, time_seconds, psd_hr_bpm):
    if len(peaks) < 3:
        return -np.inf, {}
    peak_times = time_seconds[peaks]
    intervals = np.diff(peak_times)
    interval_mask = (intervals >= 60.0 / MAX_HR_BPM) & (intervals <= 60.0 / MIN_HR_BPM)
    good_intervals = intervals[interval_mask]
    if len(good_intervals) == 0:
        return -np.inf, {}
    detected_hr_bpm = 60.0 / np.median(good_intervals)
    if np.isfinite(psd_hr_bpm) and psd_hr_bpm > 0:
        hr_penalty = min(abs(detected_hr_bpm - psd_hr_bpm) / psd_hr_bpm, 1.0)
    else:
        hr_penalty = 0.0
    summary = {
        "peak_count": int(len(peaks)),
        "valid_interval_fraction": float(np.mean(interval_mask)),
        "detected_hr_bpm": float(detected_hr_bpm),
        "median_prominence_z": float(np.median(prominences)) if len(prominences) else np.nan,
    }
    score = (
        summary["valid_interval_fraction"]
        + 0.03 * summary["median_prominence_z"]
        + min(len(peaks) / 1000.0, 0.30)
        - hr_penalty
    )
    return float(score), summary


def choose_peak_polarity(green_heart_z, time_seconds, sample_rate_hz, psd_hr_bpm):
    polarity_options = {
        "positive": 1.0,
        "negative": -1.0,
    }
    requested = PEAK_POLARITY.lower().strip()
    if requested in polarity_options:
        signal_for_peaks = polarity_options[requested] * green_heart_z
        peaks, props = find_candidate_peaks(signal_for_peaks, sample_rate_hz)
        return requested, polarity_options[requested], peaks, props, {requested: {}}

    evaluations = {}
    best_name = "positive"
    best_score = -np.inf
    best_peaks = np.array([], dtype=int)
    best_props = {"prominences": np.array([], dtype=float)}
    for name, multiplier in polarity_options.items():
        signal_for_peaks = multiplier * green_heart_z
        peaks, props = find_candidate_peaks(signal_for_peaks, sample_rate_hz)
        score, summary = polarity_score(peaks, props["prominences"], time_seconds, psd_hr_bpm)
        evaluations[name] = {"score": score, **summary}
        if score > best_score:
            best_name = name
            best_score = score
            best_peaks = peaks
            best_props = props

    return best_name, polarity_options[best_name], best_peaks, best_props, evaluations


def safe_corrcoef(a_values, b_values):
    a_values = np.asarray(a_values, dtype=float)
    b_values = np.asarray(b_values, dtype=float)
    if np.std(a_values) <= 0 or np.std(b_values) <= 0:
        return np.nan
    return float(np.corrcoef(a_values, b_values)[0, 1])


def local_intervals(peak_times):
    peak_times = np.asarray(peak_times, dtype=float)
    previous_intervals = np.full(len(peak_times), np.nan)
    next_intervals = np.full(len(peak_times), np.nan)
    if len(peak_times) > 1:
        intervals = np.diff(peak_times)
        previous_intervals[1:] = intervals
        next_intervals[:-1] = intervals
    local = np.full(len(peak_times), np.nan)
    for index in range(len(peak_times)):
        candidates = []
        if np.isfinite(previous_intervals[index]):
            candidates.append(previous_intervals[index])
        if np.isfinite(next_intervals[index]):
            candidates.append(next_intervals[index])
        if candidates:
            local[index] = float(np.median(candidates))
    return previous_intervals, next_intervals, local


def interval_ok(previous_interval, next_interval):
    intervals = [
        value
        for value in [previous_interval, next_interval]
        if np.isfinite(value)
    ]
    if not intervals:
        return False
    lower = 60.0 / MAX_HR_BPM
    upper = 60.0 / MIN_HR_BPM
    return all(lower <= value <= upper for value in intervals)


def build_segments(values, peaks, sample_rate_hz):
    pre_samples = int(round(BEAT_PRE_SECONDS * sample_rate_hz))
    post_samples = int(round(BEAT_POST_SECONDS * sample_rate_hz))
    relative_samples = np.arange(-pre_samples, post_samples + 1, dtype=int)
    relative_time = relative_samples.astype(float) / sample_rate_hz
    segments = np.full((len(peaks), len(relative_samples)), np.nan)
    full_window_available = np.zeros(len(peaks), dtype=bool)
    for index, peak_sample in enumerate(peaks):
        start = int(peak_sample) - pre_samples
        end = int(peak_sample) + post_samples + 1
        if start < 0 or end > len(values):
            continue
        segments[index, :] = values[start:end]
        full_window_available[index] = True
    return relative_time, segments, full_window_available


def compute_template_quality(segments, seed_mask):
    if np.sum(seed_mask) < 5:
        seed_mask = np.all(np.isfinite(segments), axis=1)
    template = np.nanmedian(segments[seed_mask], axis=0)
    correlations = np.full(len(segments), np.nan)
    for index, segment_values in enumerate(segments):
        if not np.all(np.isfinite(segment_values)):
            continue
        correlations[index] = safe_corrcoef(segment_values, template)
    return template, correlations


def build_beat_rows(peaks, props, peak_times, signal_for_peaks, segments, full_window_available):
    previous_intervals, next_intervals, local_interval = local_intervals(peak_times)
    interval_ok_values = np.array(
        [
            interval_ok(previous_intervals[index], next_intervals[index])
            for index in range(len(peaks))
        ],
        dtype=bool,
    )
    prominence_values = props["prominences"].astype(float)
    prominence_ok_values = prominence_values >= PEAK_PROMINENCE_Z

    seed_mask = full_window_available & interval_ok_values & prominence_ok_values
    initial_template, initial_corr = compute_template_quality(segments, seed_mask)
    initial_valid = seed_mask & (initial_corr >= MIN_TEMPLATE_CORR)
    final_template, template_corr = compute_template_quality(segments, initial_valid)
    template_corr_ok_values = template_corr >= MIN_TEMPLATE_CORR
    segment_rms = np.full(len(peaks), np.nan)
    for index, segment_values in enumerate(segments):
        if np.all(np.isfinite(segment_values)):
            segment_rms[index] = float(np.sqrt(np.mean(segment_values**2)))
    rms_reference = segment_rms[np.isfinite(segment_rms)]
    rms_median = float(np.median(rms_reference)) if len(rms_reference) else np.nan
    rms_mad = float(np.median(np.abs(rms_reference - rms_median))) if len(rms_reference) else np.nan
    rms_sigma = 1.4826 * rms_mad if np.isfinite(rms_mad) else np.nan
    if np.isfinite(rms_sigma) and rms_sigma > 1e-12:
        segment_rms_robust_z = (segment_rms - rms_median) / rms_sigma
    else:
        segment_rms_robust_z = np.zeros(len(peaks), dtype=float)
    amplitude_ok_values = np.abs(segment_rms_robust_z) <= MAX_SEGMENT_RMS_ROBUST_Z
    is_valid = (
        full_window_available
        & interval_ok_values
        & prominence_ok_values
        & template_corr_ok_values
        & amplitude_ok_values
    )

    rows = []
    for index, peak_sample in enumerate(peaks):
        if np.isfinite(local_interval[index]) and local_interval[index] > 0:
            instant_hr_bpm = 60.0 / local_interval[index]
        else:
            instant_hr_bpm = np.nan
        rows.append(
            {
                "beat_index": index,
                "peak_sample": int(peak_sample),
                "peak_time_seconds": float(peak_times[index]),
                "peak_value_z": float(signal_for_peaks[peak_sample]),
                "peak_prominence_z": float(prominence_values[index]),
                "previous_interval_seconds": float(previous_intervals[index]) if np.isfinite(previous_intervals[index]) else np.nan,
                "next_interval_seconds": float(next_intervals[index]) if np.isfinite(next_intervals[index]) else np.nan,
                "local_interval_seconds": float(local_interval[index]) if np.isfinite(local_interval[index]) else np.nan,
                "instant_hr_bpm": float(instant_hr_bpm) if np.isfinite(instant_hr_bpm) else np.nan,
                "template_corr": float(template_corr[index]) if np.isfinite(template_corr[index]) else np.nan,
                "segment_rms_z": float(segment_rms[index]) if np.isfinite(segment_rms[index]) else np.nan,
                "segment_rms_robust_z": float(segment_rms_robust_z[index]) if np.isfinite(segment_rms_robust_z[index]) else np.nan,
                "full_window_available": bool(full_window_available[index]),
                "interval_ok": bool(interval_ok_values[index]),
                "prominence_ok": bool(prominence_ok_values[index]),
                "template_corr_ok": bool(template_corr_ok_values[index]),
                "amplitude_ok": bool(amplitude_ok_values[index]),
                "is_valid": bool(is_valid[index]),
            }
        )
    return rows, final_template, template_corr, is_valid, initial_template


def summarize_rows(rows, psd_metrics, polarity_name, polarity_evaluations):
    valid_rows = [row for row in rows if row["is_valid"]]
    intervals = np.array(
        [row["local_interval_seconds"] for row in valid_rows if np.isfinite(row["local_interval_seconds"])],
        dtype=float,
    )
    hr_values = np.array(
        [row["instant_hr_bpm"] for row in valid_rows if np.isfinite(row["instant_hr_bpm"])],
        dtype=float,
    )
    template_corr = np.array(
        [row["template_corr"] for row in valid_rows if np.isfinite(row["template_corr"])],
        dtype=float,
    )
    prominence = np.array(
        [row["peak_prominence_z"] for row in valid_rows if np.isfinite(row["peak_prominence_z"])],
        dtype=float,
    )
    segment_rms = np.array(
        [row["segment_rms_z"] for row in valid_rows if np.isfinite(row["segment_rms_z"])],
        dtype=float,
    )
    segment_rms_robust_z = np.array(
        [row["segment_rms_robust_z"] for row in valid_rows if np.isfinite(row["segment_rms_robust_z"])],
        dtype=float,
    )

    def finite_stat(values, fn, default=np.nan):
        if len(values) == 0:
            return default
        return float(fn(values))

    metrics = {
        "config": {
            "input_file": INPUT_FILE,
            "green_ac_key": GREEN_AC_KEY,
            "green_heart_key": GREEN_HEART_KEY,
            "heart_band_hz": list(HEART_BAND),
            "peak_polarity": PEAK_POLARITY,
            "selected_polarity": polarity_name,
            "min_hr_bpm": MIN_HR_BPM,
            "max_hr_bpm": MAX_HR_BPM,
            "peak_prominence_z": PEAK_PROMINENCE_Z,
            "peak_smooth_seconds": PEAK_SMOOTH_SECONDS,
            "min_template_corr": MIN_TEMPLATE_CORR,
            "max_segment_rms_robust_z": MAX_SEGMENT_RMS_ROBUST_Z,
            "beat_pre_seconds": BEAT_PRE_SECONDS,
            "beat_post_seconds": BEAT_POST_SECONDS,
        },
        "polarity_evaluations": polarity_evaluations,
        "psd": {
            "heart_peak_hz": psd_metrics["heart_peak_hz"],
            "estimated_hr_bpm": psd_metrics["estimated_hr_bpm"],
        },
        "beats": {
            "detected_peak_count": int(len(rows)),
            "valid_beat_count": int(len(valid_rows)),
            "valid_beat_fraction": float(len(valid_rows) / len(rows)) if rows else np.nan,
            "median_interval_seconds": finite_stat(intervals, np.median),
            "mean_interval_seconds": finite_stat(intervals, np.mean),
            "interval_cv": finite_stat(intervals, lambda values: np.std(values) / (np.mean(values) + 1e-12)),
            "median_hr_bpm": finite_stat(hr_values, np.median),
            "mean_hr_bpm": finite_stat(hr_values, np.mean),
            "hr_std_bpm": finite_stat(hr_values, np.std),
            "template_corr_median": finite_stat(template_corr, np.median),
            "template_corr_p05": finite_stat(template_corr, lambda values: np.percentile(values, 5)),
            "peak_prominence_median_z": finite_stat(prominence, np.median),
            "peak_prominence_p05_z": finite_stat(prominence, lambda values: np.percentile(values, 5)),
            "segment_rms_median_z": finite_stat(segment_rms, np.median),
            "segment_rms_robust_z_p95": finite_stat(segment_rms_robust_z, lambda values: np.percentile(np.abs(values), 95)),
            "amplitude_rejected_count": int(sum(not row["amplitude_ok"] for row in rows)),
        },
    }

    psd_hr = metrics["psd"]["estimated_hr_bpm"]
    peak_hr = metrics["beats"]["median_hr_bpm"]
    if np.isfinite(psd_hr) and np.isfinite(peak_hr):
        metrics["beats"]["peak_vs_psd_hr_delta_bpm"] = float(peak_hr - psd_hr)
    else:
        metrics["beats"]["peak_vs_psd_hr_delta_bpm"] = np.nan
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


def write_beat_table(rows, output_path):
    fieldnames = [
        "beat_index",
        "peak_sample",
        "peak_time_seconds",
        "peak_value_z",
        "peak_prominence_z",
        "previous_interval_seconds",
        "next_interval_seconds",
        "local_interval_seconds",
        "instant_hr_bpm",
        "template_corr",
        "segment_rms_z",
        "segment_rms_robust_z",
        "full_window_available",
        "interval_ok",
        "prominence_ok",
        "template_corr_ok",
        "amplitude_ok",
        "is_valid",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_anchor_npz(
    data,
    output_path,
    green_heart_z,
    smoothed_green_heart_z,
    signal_for_peaks,
    peaks,
    rows,
    relative_time,
    segments,
    template,
    is_valid,
):
    valid_indices = np.array([row["beat_index"] for row in rows if row["is_valid"]], dtype=int)
    np.savez_compressed(
        output_path,
        sample_rate_hz=data["sample_rate_hz"],
        time_seconds=data["time_seconds"],
        observed_mask=data["observed_mask"],
        green_clean_ac=data[GREEN_AC_KEY],
        green_clean_heart=data[GREEN_HEART_KEY],
        green_heart_z=green_heart_z,
        smoothed_green_heart_z=smoothed_green_heart_z,
        signal_for_peaks=signal_for_peaks,
        peak_samples=peaks,
        peak_times_seconds=np.array([row["peak_time_seconds"] for row in rows], dtype=float),
        valid_peak_samples=peaks[valid_indices],
        valid_peak_times_seconds=np.array([rows[index]["peak_time_seconds"] for index in valid_indices], dtype=float),
        is_valid=is_valid,
        beat_relative_time_seconds=relative_time,
        green_heart_segments=segments,
        green_heart_segments_valid=segments[valid_indices],
        green_heart_template=template,
        template_corr=np.array([row["template_corr"] for row in rows], dtype=float),
        segment_rms_z=np.array([row["segment_rms_z"] for row in rows], dtype=float),
        segment_rms_robust_z=np.array([row["segment_rms_robust_z"] for row in rows], dtype=float),
        instant_hr_bpm=np.array([row["instant_hr_bpm"] for row in rows], dtype=float),
        peak_prominence_z=np.array([row["peak_prominence_z"] for row in rows], dtype=float),
    )


def choose_plot_mask(time_seconds):
    start_seconds = PLOT_START_SECONDS
    end_seconds = PLOT_START_SECONDS + PLOT_DURATION_SECONDS
    mask = (time_seconds >= start_seconds) & (time_seconds <= end_seconds)
    if np.sum(mask) < 10:
        mask = np.ones_like(time_seconds, dtype=bool)
        start_seconds = float(time_seconds[0])
        end_seconds = float(time_seconds[-1])
    return mask, start_seconds, end_seconds


def plot_peak_detection(data, signal_for_peaks, smoothed_green_heart_z, rows, output_path):
    time_seconds = data["time_seconds"]
    mask, start_seconds, end_seconds = choose_plot_mask(time_seconds)
    peak_times = np.array([row["peak_time_seconds"] for row in rows], dtype=float)
    peak_samples = np.array([row["peak_sample"] for row in rows], dtype=int)
    is_valid = np.array([row["is_valid"] for row in rows], dtype=bool)
    peak_mask = (peak_times >= start_seconds) & (peak_times <= end_seconds)

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(15, 8), sharex=True)
    fig.suptitle("Green beat anchor peak detection", fontsize=15, y=0.995)

    axes[0].plot(
        time_seconds[mask],
        robust_zscore(data[GREEN_AC_KEY][mask]),
        color="tab:green",
        linewidth=0.9,
        label="green clean AC",
    )
    axes[0].set_title("Green cleaned AC context")
    axes[0].set_ylabel("z-score")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(
        time_seconds[mask],
        signal_for_peaks[mask],
        color="0.72",
        linewidth=0.8,
        label="peak signal",
    )
    axes[1].plot(
        time_seconds[mask],
        smoothed_green_heart_z[mask] if np.nanmax(signal_for_peaks) == np.nanmax(smoothed_green_heart_z) else signal_for_peaks[mask],
        color="tab:green",
        linewidth=1.0,
        label="smoothed green heart",
    )
    valid_in_window = peak_mask & is_valid
    invalid_in_window = peak_mask & ~is_valid
    axes[1].scatter(
        peak_times[valid_in_window],
        signal_for_peaks[peak_samples[valid_in_window]],
        s=30,
        color="tab:green",
        marker="o",
        label="valid anchors",
        zorder=3,
    )
    if np.any(invalid_in_window):
        axes[1].scatter(
            peak_times[invalid_in_window],
            signal_for_peaks[peak_samples[invalid_in_window]],
            s=36,
            color="tab:red",
            marker="x",
            label="rejected",
            zorder=3,
        )
    axes[1].set_title("Green heart-band peak anchors")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("z-score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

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


def plot_beat_overlay(relative_time, segments, template, is_valid, output_path):
    valid_indices = np.flatnonzero(is_valid)
    selected_indices = overlay_indices(valid_indices)
    valid_segments = segments[valid_indices]
    p10 = np.nanpercentile(valid_segments, 10, axis=0) if len(valid_segments) else np.full_like(template, np.nan)
    p90 = np.nanpercentile(valid_segments, 90, axis=0) if len(valid_segments) else np.full_like(template, np.nan)

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(12, 9), sharex=True)
    fig.suptitle("Green beat overlay and template", fontsize=15, y=0.995)

    for index in selected_indices:
        axes[0].plot(relative_time, segments[index], color="tab:green", alpha=0.08, linewidth=0.8)
    axes[0].plot(relative_time, template, color="black", linewidth=2.2, label="median template")
    axes[0].axvline(0, color="tab:red", linestyle="--", linewidth=1.0, label="anchor peak")
    axes[0].set_title(f"Valid beat overlay ({len(valid_indices)} valid beats, showing up to {MAX_OVERLAY_BEATS})")
    axes[0].set_ylabel("green heart z-score")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].fill_between(relative_time, p10, p90, color="tab:green", alpha=0.18, label="10-90 percentile")
    axes[1].plot(relative_time, template, color="black", linewidth=2.2, label="median template")
    axes[1].axvline(0, color="tab:red", linestyle="--", linewidth=1.0, label="anchor peak")
    axes[1].set_title("Template spread")
    axes[1].set_xlabel("Time around green anchor (s)")
    axes[1].set_ylabel("green heart z-score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def plot_quality_timeline(rows, psd_hr_bpm, output_path):
    peak_times = np.array([row["peak_time_seconds"] for row in rows], dtype=float)
    instant_hr = np.array([row["instant_hr_bpm"] for row in rows], dtype=float)
    template_corr = np.array([row["template_corr"] for row in rows], dtype=float)
    prominence = np.array([row["peak_prominence_z"] for row in rows], dtype=float)
    segment_rms_robust_z = np.array([row["segment_rms_robust_z"] for row in rows], dtype=float)
    is_valid = np.array([row["is_valid"] for row in rows], dtype=bool)

    fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(15, 13), sharex=True)
    fig.suptitle("Green beat quality timeline", fontsize=15, y=0.995)

    axes[0].plot(peak_times, instant_hr, color="0.75", linewidth=0.8)
    axes[0].scatter(peak_times[is_valid], instant_hr[is_valid], s=12, color="tab:green", label="valid")
    if np.any(~is_valid):
        axes[0].scatter(peak_times[~is_valid], instant_hr[~is_valid], s=18, color="tab:red", marker="x", label="rejected")
    if np.isfinite(psd_hr_bpm):
        axes[0].axhline(psd_hr_bpm, color="black", linestyle="--", linewidth=1.0, label="PSD HR")
    axes[0].set_ylabel("HR (bpm)")
    axes[0].set_title("Instant HR from neighboring green anchors")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(peak_times, template_corr, color="0.72", linewidth=0.8)
    axes[1].scatter(peak_times[is_valid], template_corr[is_valid], s=12, color="tab:green")
    if np.any(~is_valid):
        axes[1].scatter(peak_times[~is_valid], template_corr[~is_valid], s=18, color="tab:red", marker="x")
    axes[1].axhline(MIN_TEMPLATE_CORR, color="black", linestyle="--", linewidth=1.0, label="corr threshold")
    axes[1].set_ylabel("corr")
    axes[1].set_title("Beat-template correlation")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right")

    axes[2].plot(peak_times, prominence, color="0.72", linewidth=0.8)
    axes[2].scatter(peak_times[is_valid], prominence[is_valid], s=12, color="tab:green")
    if np.any(~is_valid):
        axes[2].scatter(peak_times[~is_valid], prominence[~is_valid], s=18, color="tab:red", marker="x")
    axes[2].axhline(PEAK_PROMINENCE_Z, color="black", linestyle="--", linewidth=1.0, label="prominence threshold")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("z")
    axes[2].set_title("Peak prominence")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    axes[3].plot(peak_times, segment_rms_robust_z, color="0.72", linewidth=0.8)
    axes[3].scatter(peak_times[is_valid], segment_rms_robust_z[is_valid], s=12, color="tab:green")
    if np.any(~is_valid):
        axes[3].scatter(peak_times[~is_valid], segment_rms_robust_z[~is_valid], s=18, color="tab:red", marker="x")
    axes[3].axhline(MAX_SEGMENT_RMS_ROBUST_Z, color="black", linestyle="--", linewidth=1.0, label="amplitude threshold")
    axes[3].axhline(-MAX_SEGMENT_RMS_ROBUST_Z, color="black", linestyle="--", linewidth=1.0)
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylabel("robust z")
    axes[3].set_title("Beat segment RMS amplitude consistency")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def print_summary(metrics):
    beats = metrics["beats"]
    psd = metrics["psd"]
    print("=== Green beat anchor summary ===")
    print(f"selected_polarity: {metrics['config']['selected_polarity']}")
    print(f"PSD heart peak: {psd['heart_peak_hz']:.3f} Hz ({psd['estimated_hr_bpm']:.1f} bpm)")
    print(
        f"detected_peaks={beats['detected_peak_count']}, "
        f"valid_beats={beats['valid_beat_count']} "
        f"({beats['valid_beat_fraction']:.3f})"
    )
    print(
        f"peak HR median={beats['median_hr_bpm']:.1f} bpm, "
        f"IBI median={beats['median_interval_seconds']:.3f}s, "
        f"IBI CV={beats['interval_cv']:.3f}"
    )
    print(
        f"template_corr median={beats['template_corr_median']:.3f}, "
        f"p05={beats['template_corr_p05']:.3f}, "
        f"prominence median={beats['peak_prominence_median_z']:.2f}z, "
        f"amplitude_rejected={beats['amplitude_rejected_count']}"
    )


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded = np.load(INPUT_FILE)
    data = {key: loaded[key] for key in loaded.files}
    sample_rate_hz = float(data["sample_rate_hz"])
    time_seconds = data["time_seconds"].astype(float)
    green_heart = data[GREEN_HEART_KEY].astype(float)

    green_heart_z = robust_zscore(green_heart)
    smoothed_green_heart_z = smooth_for_peaks(green_heart_z, sample_rate_hz)
    psd_metrics = heart_frequency_from_psd(green_heart, sample_rate_hz)
    polarity_name, polarity_multiplier, peaks, props, polarity_evaluations = choose_peak_polarity(
        smoothed_green_heart_z,
        time_seconds,
        sample_rate_hz,
        psd_metrics["estimated_hr_bpm"],
    )
    signal_for_peaks = polarity_multiplier * smoothed_green_heart_z
    peak_times = time_seconds[peaks]

    relative_time, segments, full_window_available = build_segments(signal_for_peaks, peaks, sample_rate_hz)
    rows, template, template_corr, is_valid, _ = build_beat_rows(
        peaks,
        props,
        peak_times,
        signal_for_peaks,
        segments,
        full_window_available,
    )
    metrics = summarize_rows(rows, psd_metrics, polarity_name, polarity_evaluations)

    write_metrics_json(metrics, output_dir / METRICS_JSON_FILE)
    write_beat_table(rows, output_dir / BEAT_TABLE_CSV_FILE)
    write_anchor_npz(
        data,
        output_dir / ANCHOR_NPZ_FILE,
        green_heart_z,
        smoothed_green_heart_z,
        signal_for_peaks,
        peaks,
        rows,
        relative_time,
        segments,
        template,
        is_valid,
    )
    plot_peak_detection(data, signal_for_peaks, smoothed_green_heart_z, rows, output_dir / PEAK_DETECTION_PLOT_FILE)
    plot_beat_overlay(relative_time, segments, template, is_valid, output_dir / BEAT_OVERLAY_PLOT_FILE)
    plot_quality_timeline(rows, psd_metrics["estimated_hr_bpm"], output_dir / QUALITY_TIMELINE_PLOT_FILE)

    print_summary(metrics)
    print(f"metrics_json: {(output_dir / METRICS_JSON_FILE).resolve()}")
    print(f"beat_table_csv: {(output_dir / BEAT_TABLE_CSV_FILE).resolve()}")
    print(f"anchor_npz: {(output_dir / ANCHOR_NPZ_FILE).resolve()}")
    print(f"peak_detection_plot: {(output_dir / PEAK_DETECTION_PLOT_FILE).resolve()}")
    print(f"beat_overlay_plot: {(output_dir / BEAT_OVERLAY_PLOT_FILE).resolve()}")
    print(f"quality_timeline_plot: {(output_dir / QUALITY_TIMELINE_PLOT_FILE).resolve()}")


if __name__ == "__main__":
    main()
