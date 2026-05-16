"""Apply protected ACC-referenced ANC and evaluate PPG/R stability before accepting changes."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal


PREPROCESSED_INPUT_FILE = "preprocess_outputs/preprocessed_ppg.npz"
CLEANED_INPUT_FILE = "slow_modulation_outputs/recommended_cleaned_ppg.npz"
GREEN_ANCHOR_INPUT_FILE = "green_beat_outputs/green_beat_anchor.npz"
PROJECTION_REFINEMENT_METRICS_FILE = "projection_refinement_outputs/projection_refinement_metrics.json"
OUTPUT_DIR = "protected_anc_outputs"

METRICS_JSON_FILE = "protected_anc_metrics.json"
WINDOW_METRICS_CSV_FILE = "protected_anc_window_metrics.csv"
R_WINDOW_METRICS_CSV_FILE = "protected_anc_r_window_metrics.csv"
PROTECTED_CLEANED_NPZ_FILE = "protected_anc_cleaned_ppg.npz"
PROTECTED_CANDIDATE_NPZ_FILE = "protected_anc_candidate_ppg.npz"
DASHBOARD_PLOT_FILE = "protected_anc_dashboard.png"
PSD_COMPARE_PLOT_FILE = "protected_anc_psd_compare.png"
R_QUALITY_PLOT_FILE = "protected_anc_r_quality.png"
SHOW_PLOT = False

CHANNELS = [
    ("red", "tab:blue"),
    ("ir", "tab:orange"),
    ("green", "tab:green"),
]
ACC_KEYS = ["acc_x", "acc_y", "acc_z", "acc_mag"]

SLOW_MODULATION_BAND = (0.15, 0.45)
ANC_REFERENCE_BAND = (0.15, 0.60)
HEART_BAND = (0.70, 1.80)
PSD_MAX_HZ = 2.2
WELCH_NPERSEG = 4096

WINDOW_SECONDS = 12.0
STEP_SECONDS = 4.0
SUBTRACTION_STRENGTH = 0.75
RIDGE_ALPHA = 0.05
MIN_ABS_ACC_PPG_CORR = 0.20
MAX_SLOW_REDUCTION_RATIO = 0.98
MIN_HEART_RETENTION = 0.95
MAX_HEART_GAIN = 1.15
MIN_REFERENCE_RMS = 0.05

R_WINDOW_SECONDS = 30.0
R_STEP_SECONDS = 10.0
MAX_GLOBAL_R_CV_INCREASE = 0.002
MIN_GLOBAL_HEART_RETENTION = 0.97
MAX_GLOBAL_SLOW_POWER_RATIO = 1.00

PLOT_START_SECONDS = 200.0
PLOT_DURATION_SECONDS = 85.0


def load_npz(path):
    data = np.load(path)
    return {key: data[key] for key in data.files}


def load_json(path):
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def finite_or_none(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def serializable(obj):
    if isinstance(obj, dict):
        return {key: serializable(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [serializable(value) for value in obj]
    if isinstance(obj, tuple):
        return [serializable(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return serializable(obj.tolist())
    return finite_or_none(obj)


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


def stat(values, fn, default=np.nan):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return default
    return float(fn(values))


def safe_corrcoef(a_values, b_values):
    a_values = np.asarray(a_values, dtype=float)
    b_values = np.asarray(b_values, dtype=float)
    mask = np.isfinite(a_values) & np.isfinite(b_values)
    if np.sum(mask) < 3:
        return np.nan
    a_values = a_values[mask]
    b_values = b_values[mask]
    if np.nanstd(a_values) <= 0 or np.nanstd(b_values) <= 0:
        return np.nan
    return float(np.corrcoef(a_values, b_values)[0, 1])


def band_filter(values, sample_rate_hz, band, filter_type):
    values = np.asarray(values, dtype=float)
    nyquist = sample_rate_hz / 2.0
    sos = signal.butter(
        3,
        [band[0] / nyquist, band[1] / nyquist],
        btype=filter_type,
        output="sos",
    )
    return signal.sosfiltfilt(sos, values - np.nanmedian(values))


def bandpass(values, sample_rate_hz, band):
    return band_filter(values, sample_rate_hz, band, "bandpass")


def welch_psd(values, sample_rate_hz):
    values = signal.detrend(np.asarray(values, dtype=float))
    nperseg = min(WELCH_NPERSEG, len(values))
    return signal.welch(values, fs=sample_rate_hz, nperseg=nperseg, noverlap=nperseg // 2)


def band_power_from_signal(values, sample_rate_hz, band):
    band_values = bandpass(values, sample_rate_hz, band)
    return float(np.nanmean(band_values**2))


def peak_in_band(frequencies, power, band):
    mask = (frequencies >= band[0]) & (frequencies <= band[1])
    if not np.any(mask):
        return np.nan, np.nan
    band_frequencies = frequencies[mask]
    band_power_values = power[mask]
    index = int(np.argmax(band_power_values))
    return float(band_frequencies[index]), float(band_power_values[index])


def frequency_metrics(values, sample_rate_hz):
    slow_power = band_power_from_signal(values, sample_rate_hz, SLOW_MODULATION_BAND)
    heart_power = band_power_from_signal(values, sample_rate_hz, HEART_BAND)
    frequencies, power = welch_psd(robust_zscore(values), sample_rate_hz)
    slow_peak_hz, _ = peak_in_band(frequencies, power, SLOW_MODULATION_BAND)
    heart_peak_hz, _ = peak_in_band(frequencies, power, HEART_BAND)
    return {
        "slow_power": slow_power,
        "heart_power": heart_power,
        "slow_to_heart_power_ratio": slow_power / (heart_power + 1e-12),
        "slow_band_rms": np.sqrt(slow_power),
        "heart_band_rms": np.sqrt(heart_power),
        "slow_peak_hz": slow_peak_hz,
        "heart_peak_hz": heart_peak_hz,
        "estimated_hr_bpm": heart_peak_hz * 60.0 if np.isfinite(heart_peak_hz) else np.nan,
        "frequencies": frequencies,
        "power": power,
    }


def make_window_starts(total_samples, window_samples, step_samples):
    starts = list(range(0, max(total_samples - window_samples + 1, 1), step_samples))
    final_start = max(0, total_samples - window_samples)
    if len(starts) == 0 or starts[-1] != final_start:
        starts.append(final_start)
    return starts


def standardize_columns(matrix):
    matrix = np.asarray(matrix, dtype=float)
    output = np.zeros_like(matrix)
    for column_index in range(matrix.shape[1]):
        column = matrix[:, column_index]
        column = column - np.nanmean(column)
        scale = np.nanstd(column)
        if scale > 0:
            output[:, column_index] = column / scale
        else:
            output[:, column_index] = 0.0
    return output


def fit_reference_component(target, reference_matrix):
    target = np.asarray(target, dtype=float)
    reference_matrix = np.asarray(reference_matrix, dtype=float)
    finite_mask = np.isfinite(target) & np.all(np.isfinite(reference_matrix), axis=1)
    if np.sum(finite_mask) < reference_matrix.shape[1] + 3:
        return np.zeros_like(target), np.nan, np.nan

    target_fit = centered(target[finite_mask])
    x_fit = standardize_columns(reference_matrix[finite_mask])
    reference_rms = rms(x_fit)
    if reference_rms < MIN_REFERENCE_RMS:
        return np.zeros_like(target), np.nan, reference_rms

    xtx = x_fit.T @ x_fit
    ridge = RIDGE_ALPHA * np.eye(xtx.shape[0])
    xty = x_fit.T @ target_fit
    try:
        beta = np.linalg.solve(xtx + ridge, xty)
    except np.linalg.LinAlgError:
        beta = np.linalg.pinv(xtx + ridge) @ xty

    fitted_valid = x_fit @ beta
    fitted = np.zeros_like(target)
    fitted[finite_mask] = fitted_valid
    corr = safe_corrcoef(target_fit, fitted_valid)
    return fitted, corr, reference_rms


def protection_decision(before_segment, candidate_segment, target_motion, fitted_motion, corr, reference_rms, sample_rate_hz):
    before_slow = rms(bandpass(before_segment, sample_rate_hz, SLOW_MODULATION_BAND))
    after_slow = rms(bandpass(candidate_segment, sample_rate_hz, SLOW_MODULATION_BAND))
    before_heart = rms(bandpass(before_segment, sample_rate_hz, HEART_BAND))
    after_heart = rms(bandpass(candidate_segment, sample_rate_hz, HEART_BAND))

    slow_reduction_ratio = after_slow / (before_slow + 1e-12)
    heart_retention = after_heart / (before_heart + 1e-12)
    fitted_rms = rms(fitted_motion)
    target_motion_rms = rms(target_motion)

    reject_reasons = []
    if not np.isfinite(corr) or abs(corr) < MIN_ABS_ACC_PPG_CORR:
        reject_reasons.append("low_acc_ppg_corr")
    if not np.isfinite(reference_rms) or reference_rms < MIN_REFERENCE_RMS:
        reject_reasons.append("low_reference_rms")
    if slow_reduction_ratio > MAX_SLOW_REDUCTION_RATIO:
        reject_reasons.append("slow_not_reduced")
    if heart_retention < MIN_HEART_RETENTION:
        reject_reasons.append("heart_loss")
    if heart_retention > MAX_HEART_GAIN:
        reject_reasons.append("heart_gain_too_high")
    if fitted_rms > 1.5 * (target_motion_rms + 1e-12):
        reject_reasons.append("fit_too_large")

    accepted = len(reject_reasons) == 0
    return {
        "accepted": accepted,
        "reject_reason": "accepted" if accepted else "|".join(reject_reasons),
        "acc_ppg_corr": corr,
        "reference_rms": reference_rms,
        "fitted_motion_rms": fitted_rms,
        "target_motion_rms": target_motion_rms,
        "before_slow_rms": before_slow,
        "after_slow_rms": after_slow,
        "slow_reduction_ratio": slow_reduction_ratio,
        "before_heart_rms": before_heart,
        "after_heart_rms": after_heart,
        "heart_retention": heart_retention,
    }


def build_acc_reference_matrix(preprocessed, sample_rate_hz):
    references = []
    reference_names = []
    for key in ACC_KEYS:
        values = preprocessed[key].astype(float)
        filtered = bandpass(values, sample_rate_hz, ANC_REFERENCE_BAND)
        references.append(robust_zscore(filtered))
        reference_names.append(f"{key}_band")

    acc_mag = preprocessed["acc_mag"].astype(float)
    acc_mag_diff = np.gradient(acc_mag)
    references.append(robust_zscore(bandpass(acc_mag_diff, sample_rate_hz, ANC_REFERENCE_BAND)))
    reference_names.append("acc_mag_diff_band")
    return np.vstack(references).T, reference_names


def apply_protected_anc(cleaned, preprocessed):
    sample_rate_hz = float(cleaned["sample_rate_hz"])
    total_samples = len(cleaned["time_seconds"])
    window_samples = int(round(WINDOW_SECONDS * sample_rate_hz))
    step_samples = int(round(STEP_SECONDS * sample_rate_hz))
    starts = make_window_starts(total_samples, window_samples, step_samples)
    reference_matrix, reference_names = build_acc_reference_matrix(preprocessed, sample_rate_hz)
    taper = np.hanning(window_samples)
    taper = np.maximum(taper, 0.05)

    before_ac = {label: cleaned[f"{label}_clean_ac"].astype(float) for label, _ in CHANNELS}
    delta_sum = {label: np.zeros(total_samples, dtype=float) for label, _ in CHANNELS}
    weight_sum = {label: np.zeros(total_samples, dtype=float) for label, _ in CHANNELS}
    rows = []

    for window_index, start in enumerate(starts):
        end = start + window_samples
        reference_segment = reference_matrix[start:end, :]
        for label, _ in CHANNELS:
            before_segment = before_ac[label][start:end]
            target_motion = bandpass(before_segment, sample_rate_hz, ANC_REFERENCE_BAND)
            fitted_motion, corr, reference_rms = fit_reference_component(target_motion, reference_segment)
            candidate_segment = before_segment - SUBTRACTION_STRENGTH * fitted_motion
            decision = protection_decision(
                before_segment,
                candidate_segment,
                target_motion,
                fitted_motion,
                corr,
                reference_rms,
                sample_rate_hz,
            )
            if decision["accepted"]:
                delta_sum[label][start:end] += (-SUBTRACTION_STRENGTH * fitted_motion) * taper
                weight_sum[label][start:end] += taper

            rows.append(
                {
                    "window_index": window_index,
                    "window_start_seconds": start / sample_rate_hz,
                    "window_end_seconds": end / sample_rate_hz,
                    "channel": label,
                    **decision,
                }
            )

    after_ac = {}
    accepted_sample_fraction = {}
    for label, _ in CHANNELS:
        update_mask = weight_sum[label] > 0
        after = before_ac[label].copy()
        after[update_mask] = before_ac[label][update_mask] + delta_sum[label][update_mask] / weight_sum[label][update_mask]
        after_ac[label] = after
        accepted_sample_fraction[label] = float(np.mean(update_mask))

    return {
        "before_ac": before_ac,
        "after_ac": after_ac,
        "window_rows": rows,
        "reference_names": reference_names,
        "accepted_sample_fraction": accepted_sample_fraction,
    }


def build_segment(values, peak_sample, relative_offsets):
    indices = int(peak_sample) + relative_offsets
    if indices[0] < 0 or indices[-1] >= len(values):
        return None
    return values[indices].astype(float)


def projection_amplitude(segment_values, template_centered, denominator):
    segment_centered = centered(segment_values)
    return float(np.dot(segment_centered, template_centered) / denominator)


def robust_peak_to_peak(segment_values):
    return float(np.nanpercentile(segment_values, 95) - np.nanpercentile(segment_values, 5))


def log_r_robust_z(r_values):
    r_values = np.asarray(r_values, dtype=float)
    log_values = np.log(np.maximum(r_values, 1e-12))
    median_log = np.nanmedian(log_values)
    sigma_log = 1.4826 * mad(log_values)
    if not np.isfinite(sigma_log) or sigma_log <= 0:
        return np.zeros_like(log_values), median_log, sigma_log
    return (log_values - median_log) / sigma_log, median_log, sigma_log


def projection_features(ac_signals, slow_signals, heart_signals, anchor, quality_config):
    sample_rate_hz = float(anchor["sample_rate_hz"])
    peak_samples = anchor["valid_peak_samples"].astype(int)
    peak_times = anchor["valid_peak_times_seconds"].astype(float)
    relative_time = anchor["beat_relative_time_seconds"].astype(float)
    relative_offsets = np.round(relative_time * sample_rate_hz).astype(int)
    template = anchor["green_heart_template"].astype(float)
    template_centered = centered(template)
    denominator = float(np.dot(template_centered, template_centered)) + 1e-12

    count = len(peak_samples)
    red_amp = np.full(count, np.nan)
    ir_amp = np.full(count, np.nan)
    red_corr = np.full(count, np.nan)
    ir_corr = np.full(count, np.nan)
    red_p2p = np.full(count, np.nan)
    ir_p2p = np.full(count, np.nan)
    red_ir_corr = np.full(count, np.nan)
    slow_strength = np.full(count, np.nan)
    full_window = np.zeros(count, dtype=bool)

    for index, peak_sample in enumerate(peak_samples):
        red_segment = build_segment(heart_signals["red"], peak_sample, relative_offsets)
        ir_segment = build_segment(heart_signals["ir"], peak_sample, relative_offsets)
        red_slow_segment = build_segment(slow_signals["red"], peak_sample, relative_offsets)
        ir_slow_segment = build_segment(slow_signals["ir"], peak_sample, relative_offsets)
        if red_segment is None or ir_segment is None or red_slow_segment is None or ir_slow_segment is None:
            continue
        full_window[index] = True
        red_amp[index] = projection_amplitude(red_segment, template_centered, denominator)
        ir_amp[index] = projection_amplitude(ir_segment, template_centered, denominator)
        red_corr[index] = safe_corrcoef(centered(red_segment), template_centered)
        ir_corr[index] = safe_corrcoef(centered(ir_segment), template_centered)
        red_p2p[index] = robust_peak_to_peak(red_segment)
        ir_p2p[index] = robust_peak_to_peak(ir_segment)
        red_ir_corr[index] = safe_corrcoef(centered(red_segment), centered(ir_segment))
        slow_strength[index] = 0.5 * (rms(red_slow_segment) + rms(ir_slow_segment))

    r_proj = np.abs(red_amp) / (np.abs(ir_amp) + 1e-12)
    r_p2p = red_p2p / (ir_p2p + 1e-12)
    r_robust_z, median_log_r, sigma_log_r = log_r_robust_z(r_proj)

    corr_threshold = float(quality_config.get("corr_threshold", 0.5))
    amplitude_percentile = float(quality_config.get("amplitude_percentile", 1.0))
    r_robust_z_limit = float(quality_config.get("r_robust_z_limit", 2.5))
    red_min_amplitude = stat(np.abs(red_amp), lambda values: np.nanpercentile(values, amplitude_percentile))
    ir_min_amplitude = stat(np.abs(ir_amp), lambda values: np.nanpercentile(values, amplitude_percentile))

    corr_ok = (red_corr >= corr_threshold) & (ir_corr >= corr_threshold)
    amplitude_ok = (np.abs(red_amp) >= red_min_amplitude) & (np.abs(ir_amp) >= ir_min_amplitude)
    r_outlier_ok = np.abs(r_robust_z) <= r_robust_z_limit
    finite_ok = np.isfinite(r_proj) & np.isfinite(red_amp) & np.isfinite(ir_amp)
    valid = full_window & corr_ok & amplitude_ok & r_outlier_ok & finite_ok

    valid_r = r_proj[valid]
    metrics = {
        "valid_projection_count": int(np.sum(valid)),
        "source_green_valid_beat_count": int(count),
        "valid_projection_fraction": float(np.mean(valid)) if count else np.nan,
        "r_proj_median": stat(valid_r, np.nanmedian),
        "r_proj_mean": stat(valid_r, np.nanmean),
        "r_proj_std": stat(valid_r, np.nanstd),
        "r_proj_cv": stat(valid_r, np.nanstd) / (stat(valid_r, np.nanmean) + 1e-12),
        "r_proj_mad": mad(valid_r) if len(valid_r) else np.nan,
        "r_proj_p05": stat(valid_r, lambda values: np.nanpercentile(values, 5)),
        "r_proj_p95": stat(valid_r, lambda values: np.nanpercentile(values, 95)),
        "log_r_median": median_log_r,
        "log_r_sigma": sigma_log_r,
        "red_template_corr_median": stat(red_corr[valid], np.nanmedian),
        "ir_template_corr_median": stat(ir_corr[valid], np.nanmedian),
        "red_ir_segment_corr_median": stat(red_ir_corr[valid], np.nanmedian),
        "red_ir_projection_amp_corr": safe_corrcoef(np.abs(red_amp[valid]), np.abs(ir_amp[valid])),
        "r_proj_slow_coupling": safe_corrcoef(r_proj[valid], slow_strength[valid]),
        "r_peak_to_peak_median": stat(r_p2p[valid], np.nanmedian),
        "r_peak_to_peak_mad": mad(r_p2p[valid]) if len(valid_r) else np.nan,
        "corr_rejected_count": int(np.sum(full_window & finite_ok & ~corr_ok)),
        "amplitude_rejected_count": int(np.sum(full_window & finite_ok & corr_ok & ~amplitude_ok)),
        "r_outlier_rejected_count": int(np.sum(full_window & finite_ok & corr_ok & amplitude_ok & ~r_outlier_ok)),
    }

    return {
        "peak_times_seconds": peak_times,
        "r_proj": r_proj,
        "is_valid": valid,
        "red_amp": red_amp,
        "ir_amp": ir_amp,
        "slow_strength": slow_strength,
        "metrics": metrics,
    }


def window_r_rows(before_projection, after_projection, sample_rate_hz):
    peak_times = after_projection["peak_times_seconds"]
    if len(peak_times) == 0:
        return []
    starts = np.arange(
        float(np.nanmin(peak_times)),
        max(float(np.nanmax(peak_times)) - R_WINDOW_SECONDS, float(np.nanmin(peak_times))) + R_STEP_SECONDS,
        R_STEP_SECONDS,
    )
    rows = []
    for start in starts:
        end = start + R_WINDOW_SECONDS
        in_window = (peak_times >= start) & (peak_times < end)
        before_valid = in_window & before_projection["is_valid"]
        after_valid = in_window & after_projection["is_valid"]
        before_r = before_projection["r_proj"][before_valid]
        after_r = after_projection["r_proj"][after_valid]
        rows.append(
            {
                "window_start_seconds": float(start),
                "window_end_seconds": float(end),
                "window_center_seconds": float(start + 0.5 * R_WINDOW_SECONDS),
                "total_beat_count": int(np.sum(in_window)),
                "before_valid_count": int(np.sum(before_valid)),
                "after_valid_count": int(np.sum(after_valid)),
                "before_valid_fraction": float(np.sum(before_valid) / max(np.sum(in_window), 1)),
                "after_valid_fraction": float(np.sum(after_valid) / max(np.sum(in_window), 1)),
                "before_r_proj_median": stat(before_r, np.nanmedian),
                "after_r_proj_median": stat(after_r, np.nanmedian),
                "before_r_proj_mad": mad(before_r) if len(before_r) else np.nan,
                "after_r_proj_mad": mad(after_r) if len(after_r) else np.nan,
                "before_r_proj_cv": stat(before_r, np.nanstd) / (stat(before_r, np.nanmean) + 1e-12),
                "after_r_proj_cv": stat(after_r, np.nanstd) / (stat(after_r, np.nanmean) + 1e-12),
            }
        )
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_channel_rows(rows, accepted_sample_fraction):
    summary = {}
    for label, _ in CHANNELS:
        channel_rows = [row for row in rows if row["channel"] == label]
        accepted_rows = [row for row in channel_rows if row["accepted"]]
        summary[label] = {
            "candidate_window_count": len(channel_rows),
            "accepted_window_count": len(accepted_rows),
            "accepted_window_fraction": len(accepted_rows) / max(len(channel_rows), 1),
            "accepted_sample_fraction": accepted_sample_fraction[label],
            "median_abs_acc_ppg_corr_all": stat([abs(row["acc_ppg_corr"]) for row in channel_rows], np.nanmedian),
            "median_abs_acc_ppg_corr_accepted": stat([abs(row["acc_ppg_corr"]) for row in accepted_rows], np.nanmedian),
            "median_slow_reduction_ratio_accepted": stat([row["slow_reduction_ratio"] for row in accepted_rows], np.nanmedian),
            "median_heart_retention_accepted": stat([row["heart_retention"] for row in accepted_rows], np.nanmedian),
            "median_fit_motion_rms_accepted": stat([row["fitted_motion_rms"] for row in accepted_rows], np.nanmedian),
        }
    return summary


def apply_global_channel_guard(before_ac, candidate_ac, sample_rate_hz):
    final_ac = {}
    guard = {}
    for label, _ in CHANNELS:
        before_metrics = frequency_metrics(before_ac[label], sample_rate_hz)
        candidate_metrics = frequency_metrics(candidate_ac[label], sample_rate_hz)
        slow_ratio = candidate_metrics["slow_power"] / (before_metrics["slow_power"] + 1e-12)
        heart_retention = candidate_metrics["heart_power"] / (before_metrics["heart_power"] + 1e-12)
        accepted = bool(
            slow_ratio <= MAX_GLOBAL_SLOW_POWER_RATIO
            and heart_retention >= MIN_GLOBAL_HEART_RETENTION
            and heart_retention <= MAX_HEART_GAIN
        )
        final_ac[label] = candidate_ac[label] if accepted else before_ac[label].copy()
        reject_reasons = []
        if slow_ratio > MAX_GLOBAL_SLOW_POWER_RATIO:
            reject_reasons.append("global_slow_increased")
        if heart_retention < MIN_GLOBAL_HEART_RETENTION:
            reject_reasons.append("global_heart_loss")
        if heart_retention > MAX_HEART_GAIN:
            reject_reasons.append("global_heart_gain_too_high")
        guard[label] = {
            "channel_global_accepted": accepted,
            "candidate_global_slow_power_ratio_after_before": slow_ratio,
            "candidate_global_heart_retention": heart_retention,
            "global_reject_reason": "accepted" if accepted else "|".join(reject_reasons),
        }
    return final_ac, guard


def add_global_frequency_metrics(summary, before_ac, after_ac, candidate_ac, guard, sample_rate_hz):
    for label, _ in CHANNELS:
        before_metrics = frequency_metrics(before_ac[label], sample_rate_hz)
        candidate_metrics = frequency_metrics(candidate_ac[label], sample_rate_hz)
        after_metrics = frequency_metrics(after_ac[label], sample_rate_hz)
        summary[label]["global_before"] = {
            key: value for key, value in before_metrics.items() if key not in {"frequencies", "power"}
        }
        summary[label]["global_candidate"] = {
            key: value for key, value in candidate_metrics.items() if key not in {"frequencies", "power"}
        }
        summary[label]["global_after"] = {
            key: value for key, value in after_metrics.items() if key not in {"frequencies", "power"}
        }
        summary[label]["channel_global_guard"] = guard[label]
        summary[label]["global_slow_power_ratio_after_before"] = (
            after_metrics["slow_power"] / (before_metrics["slow_power"] + 1e-12)
        )
        summary[label]["global_heart_retention"] = (
            after_metrics["heart_power"] / (before_metrics["heart_power"] + 1e-12)
        )
    return summary


def compute_cleaned_bands(after_ac, sample_rate_hz):
    slow = {}
    heart = {}
    for label, _ in CHANNELS:
        slow[label] = bandpass(after_ac[label], sample_rate_hz, SLOW_MODULATION_BAND)
        heart[label] = bandpass(after_ac[label], sample_rate_hz, HEART_BAND)
    return slow, heart


def save_cleaned_npz(path, cleaned, preprocessed, before_ac, candidate_ac, final_ac, final_slow, final_heart):
    payload = {
        "sample_rate_hz": cleaned["sample_rate_hz"],
        "time_seconds": cleaned["time_seconds"],
        "sample_index": cleaned["sample_index"],
        "observed_mask": cleaned["observed_mask"],
    }
    for label, _ in CHANNELS:
        payload[f"{label}_before_anc_ac"] = before_ac[label]
        payload[f"{label}_candidate_anc_ac"] = candidate_ac[label]
        payload[f"{label}_clean_ac"] = final_ac[label]
        payload[f"{label}_clean_slow"] = final_slow[label]
        payload[f"{label}_clean_heart"] = final_heart[label]
    for key in ACC_KEYS:
        payload[key] = preprocessed[key]
    np.savez(path, **payload)


def plot_dashboard(path, time_seconds, before_ac, candidate_ac, final_ac, preprocessed, window_rows):
    start = PLOT_START_SECONDS
    end = PLOT_START_SECONDS + PLOT_DURATION_SECONDS
    mask = (time_seconds >= start) & (time_seconds <= end)
    fig, axes = plt.subplots(5, 1, figsize=(16, 12), sharex=True)
    fig.suptitle("Protected ANC before/after dashboard", fontsize=16)

    for axis, (label, color) in zip(axes[:3], CHANNELS):
        axis.plot(time_seconds[mask], robust_zscore(before_ac[label][mask]), color="0.65", linewidth=1.0, label="before")
        axis.plot(
            time_seconds[mask],
            robust_zscore(candidate_ac[label][mask]),
            color=color,
            linewidth=0.8,
            alpha=0.35,
            label="candidate",
        )
        axis.plot(time_seconds[mask], robust_zscore(final_ac[label][mask]), color=color, linewidth=1.0, label="final")
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.25)
        axis.legend(loc="upper right")

    acc_mag = preprocessed["acc_mag"].astype(float)
    acc_ref = bandpass(acc_mag, float(preprocessed["sample_rate_hz"]), ANC_REFERENCE_BAND)
    axes[3].plot(time_seconds[mask], robust_zscore(acc_ref[mask]), color="tab:purple", linewidth=1.0)
    axes[3].set_ylabel("ACC ref")
    axes[3].grid(True, alpha=0.25)

    for channel_index, (label, color) in enumerate(CHANNELS):
        accepted = np.zeros_like(time_seconds, dtype=float)
        for row in window_rows:
            if row["channel"] != label or not row["accepted"]:
                continue
            row_mask = (time_seconds >= row["window_start_seconds"]) & (time_seconds < row["window_end_seconds"])
            accepted[row_mask] = channel_index + 1
        axes[4].fill_between(time_seconds[mask], channel_index + 0.65, channel_index + 1.25, where=accepted[mask] > 0, color=color, alpha=0.25)
    axes[4].set_yticks([1, 2, 3])
    axes[4].set_yticklabels(["red accepted", "ir accepted", "green accepted"])
    axes[4].set_ylabel("ANC gate")
    axes[4].set_xlabel("Time (s)")
    axes[4].grid(True, alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=160)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


def plot_psd_compare(path, before_ac, candidate_ac, final_ac, sample_rate_hz):
    fig, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=True)
    fig.suptitle("Protected ANC PSD compare", fontsize=16)
    for axis, (label, color) in zip(axes, CHANNELS):
        before_f, before_p = welch_psd(robust_zscore(before_ac[label]), sample_rate_hz)
        candidate_f, candidate_p = welch_psd(robust_zscore(candidate_ac[label]), sample_rate_hz)
        final_f, final_p = welch_psd(robust_zscore(final_ac[label]), sample_rate_hz)
        axis.semilogy(before_f, before_p, color="0.65", linewidth=1.0, label="before")
        axis.semilogy(candidate_f, candidate_p, color=color, linewidth=0.8, alpha=0.35, label="candidate")
        axis.semilogy(final_f, final_p, color=color, linewidth=1.0, label="final")
        axis.axvspan(SLOW_MODULATION_BAND[0], SLOW_MODULATION_BAND[1], color="tab:orange", alpha=0.12, label="slow band")
        axis.axvspan(HEART_BAND[0], HEART_BAND[1], color="tab:green", alpha=0.10, label="heart band")
        axis.set_xlim(0, PSD_MAX_HZ)
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.25)
        axis.legend(loc="upper right")
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=160)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


def plot_r_quality(path, before_projection, candidate_projection, after_projection, r_window_rows):
    fig, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=False)
    fig.suptitle("Protected ANC R quality check", fontsize=16)

    names = ["valid fraction", "R CV", "R MAD", "slow coupling"]
    before_values = [
        before_projection["metrics"]["valid_projection_fraction"],
        before_projection["metrics"]["r_proj_cv"],
        before_projection["metrics"]["r_proj_mad"],
        abs(before_projection["metrics"]["r_proj_slow_coupling"]),
    ]
    after_values = [
        after_projection["metrics"]["valid_projection_fraction"],
        after_projection["metrics"]["r_proj_cv"],
        after_projection["metrics"]["r_proj_mad"],
        abs(after_projection["metrics"]["r_proj_slow_coupling"]),
    ]
    candidate_values = [
        candidate_projection["metrics"]["valid_projection_fraction"],
        candidate_projection["metrics"]["r_proj_cv"],
        candidate_projection["metrics"]["r_proj_mad"],
        abs(candidate_projection["metrics"]["r_proj_slow_coupling"]),
    ]
    x_positions = np.arange(len(names))
    width = 0.26
    axes[0].bar(x_positions - width, before_values, width, color="0.65", label="before")
    axes[0].bar(x_positions, candidate_values, width, color="tab:blue", alpha=0.35, label="candidate")
    axes[0].bar(x_positions + width, after_values, width, color="tab:blue", label="final")
    axes[0].set_xticks(x_positions)
    axes[0].set_xticklabels(names)
    axes[0].set_title("Fixed-anchor projection metrics")
    axes[0].grid(True, axis="y", alpha=0.25)
    axes[0].legend(loc="upper right")

    if r_window_rows:
        centers = np.array([row["window_center_seconds"] for row in r_window_rows], dtype=float)
        axes[1].plot(centers, [row["before_r_proj_median"] for row in r_window_rows], color="0.55", label="before R median")
        axes[1].plot(centers, [row["after_r_proj_median"] for row in r_window_rows], color="tab:blue", label="after R median")
        axes[1].set_ylabel("R median")
        axes[1].grid(True, alpha=0.25)
        axes[1].legend(loc="upper right")

        axes[2].plot(centers, [row["before_r_proj_mad"] for row in r_window_rows], color="0.55", label="before R MAD")
        axes[2].plot(centers, [row["after_r_proj_mad"] for row in r_window_rows], color="tab:blue", label="after R MAD")
        axes[2].set_ylabel("R MAD")
        axes[2].set_xlabel("Time (s)")
        axes[2].grid(True, alpha=0.25)
        axes[2].legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=160)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    preprocessed = load_npz(PREPROCESSED_INPUT_FILE)
    cleaned = load_npz(CLEANED_INPUT_FILE)
    anchor = load_npz(GREEN_ANCHOR_INPUT_FILE)
    projection_config = load_json(PROJECTION_REFINEMENT_METRICS_FILE).get("recommended", {})

    sample_rate_hz = float(cleaned["sample_rate_hz"])
    result = apply_protected_anc(cleaned, preprocessed)
    before_ac = result["before_ac"]
    candidate_ac = result["after_ac"]
    after_ac, channel_guard = apply_global_channel_guard(before_ac, candidate_ac, sample_rate_hz)
    before_slow, before_heart = compute_cleaned_bands(before_ac, sample_rate_hz)
    candidate_slow, candidate_heart = compute_cleaned_bands(candidate_ac, sample_rate_hz)
    after_slow, after_heart = compute_cleaned_bands(after_ac, sample_rate_hz)

    before_projection = projection_features(before_ac, before_slow, before_heart, anchor, projection_config)
    candidate_projection = projection_features(candidate_ac, candidate_slow, candidate_heart, anchor, projection_config)
    after_projection = projection_features(after_ac, after_slow, after_heart, anchor, projection_config)
    r_rows = window_r_rows(before_projection, after_projection, sample_rate_hz)

    channel_summary = summarize_channel_rows(result["window_rows"], result["accepted_sample_fraction"])
    channel_summary = add_global_frequency_metrics(
        channel_summary,
        before_ac,
        after_ac,
        candidate_ac,
        channel_guard,
        sample_rate_hz,
    )
    min_global_heart_retention = min(
        channel_summary[label]["global_heart_retention"]
        for label, _ in CHANNELS
    )
    accepted_channel_count = sum(
        1 for label, _ in CHANNELS if channel_guard[label]["channel_global_accepted"]
    )
    r_cv_delta = (
        after_projection["metrics"]["r_proj_cv"] - before_projection["metrics"]["r_proj_cv"]
    )
    globally_recommended = bool(
        accepted_channel_count > 0
        and
        min_global_heart_retention >= MIN_GLOBAL_HEART_RETENTION
        and r_cv_delta <= MAX_GLOBAL_R_CV_INCREASE
    )

    metrics = {
        "config": {
            "preprocessed_input_file": PREPROCESSED_INPUT_FILE,
            "cleaned_input_file": CLEANED_INPUT_FILE,
            "green_anchor_input_file": GREEN_ANCHOR_INPUT_FILE,
            "projection_refinement_metrics_file": PROJECTION_REFINEMENT_METRICS_FILE,
            "slow_modulation_band": SLOW_MODULATION_BAND,
            "anc_reference_band": ANC_REFERENCE_BAND,
            "heart_band": HEART_BAND,
            "window_seconds": WINDOW_SECONDS,
            "step_seconds": STEP_SECONDS,
            "subtraction_strength": SUBTRACTION_STRENGTH,
            "ridge_alpha": RIDGE_ALPHA,
            "min_abs_acc_ppg_corr": MIN_ABS_ACC_PPG_CORR,
            "max_slow_reduction_ratio": MAX_SLOW_REDUCTION_RATIO,
            "min_heart_retention": MIN_HEART_RETENTION,
            "max_heart_gain": MAX_HEART_GAIN,
            "min_reference_rms": MIN_REFERENCE_RMS,
            "max_global_slow_power_ratio": MAX_GLOBAL_SLOW_POWER_RATIO,
            "min_global_heart_retention": MIN_GLOBAL_HEART_RETENTION,
            "r_projection_quality_config": projection_config,
        },
        "channel_summary": channel_summary,
        "fixed_anchor_projection_before": before_projection["metrics"],
        "fixed_anchor_projection_candidate": candidate_projection["metrics"],
        "fixed_anchor_projection_after": after_projection["metrics"],
        "fixed_anchor_projection_delta": {
            "valid_projection_count_delta": (
                after_projection["metrics"]["valid_projection_count"]
                - before_projection["metrics"]["valid_projection_count"]
            ),
            "valid_projection_fraction_delta": (
                after_projection["metrics"]["valid_projection_fraction"]
                - before_projection["metrics"]["valid_projection_fraction"]
            ),
            "r_proj_cv_delta": r_cv_delta,
            "r_proj_mad_delta": (
                after_projection["metrics"]["r_proj_mad"] - before_projection["metrics"]["r_proj_mad"]
            ),
            "abs_slow_coupling_delta": (
                abs(after_projection["metrics"]["r_proj_slow_coupling"])
                - abs(before_projection["metrics"]["r_proj_slow_coupling"])
            ),
        },
        "global_decision": {
            "protected_anc_is_globally_recommended": globally_recommended,
            "accepted_channel_count": accepted_channel_count,
            "min_global_heart_retention": min_global_heart_retention,
            "r_proj_cv_delta": r_cv_delta,
            "reason": (
                "accepted: heart retention protected and R CV did not materially worsen"
                if globally_recommended
                else "diagnostic only: at least one global protection criterion rejected the candidate"
            ),
        },
    }

    metrics_path = output_dir / METRICS_JSON_FILE
    with metrics_path.open("w", encoding="utf-8") as file_obj:
        json.dump(serializable(metrics), file_obj, indent=2, ensure_ascii=False)

    window_csv_path = output_dir / WINDOW_METRICS_CSV_FILE
    r_window_csv_path = output_dir / R_WINDOW_METRICS_CSV_FILE
    write_csv(window_csv_path, result["window_rows"])
    write_csv(r_window_csv_path, r_rows)

    cleaned_npz_path = output_dir / PROTECTED_CLEANED_NPZ_FILE
    candidate_npz_path = output_dir / PROTECTED_CANDIDATE_NPZ_FILE
    save_cleaned_npz(cleaned_npz_path, cleaned, preprocessed, before_ac, candidate_ac, after_ac, after_slow, after_heart)
    save_cleaned_npz(
        candidate_npz_path,
        cleaned,
        preprocessed,
        before_ac,
        candidate_ac,
        candidate_ac,
        candidate_slow,
        candidate_heart,
    )

    dashboard_path = output_dir / DASHBOARD_PLOT_FILE
    psd_path = output_dir / PSD_COMPARE_PLOT_FILE
    r_quality_path = output_dir / R_QUALITY_PLOT_FILE
    plot_dashboard(
        dashboard_path,
        cleaned["time_seconds"],
        before_ac,
        candidate_ac,
        after_ac,
        preprocessed,
        result["window_rows"],
    )
    plot_psd_compare(psd_path, before_ac, candidate_ac, after_ac, sample_rate_hz)
    plot_r_quality(r_quality_path, before_projection, candidate_projection, after_projection, r_rows)

    print("=== Protected ANC summary ===")
    for label, _ in CHANNELS:
        summary = channel_summary[label]
        print(
            f"{label}: accepted_windows={summary['accepted_window_count']}/"
            f"{summary['candidate_window_count']} "
            f"({summary['accepted_window_fraction']:.3f}), "
            f"channel_guard={summary['channel_global_guard']['channel_global_accepted']}, "
            f"candidate slow ratio={summary['channel_global_guard']['candidate_global_slow_power_ratio_after_before']:.3f}, "
            f"global slow ratio={summary['global_slow_power_ratio_after_before']:.3f}, "
            f"heart retention={summary['global_heart_retention']:.3f}"
        )
    print(
        "fixed-anchor R: "
        f"valid_fraction {before_projection['metrics']['valid_projection_fraction']:.3f} -> "
        f"{after_projection['metrics']['valid_projection_fraction']:.3f}, "
        f"CV {before_projection['metrics']['r_proj_cv']:.4f} -> "
        f"{after_projection['metrics']['r_proj_cv']:.4f}, "
        f"MAD {before_projection['metrics']['r_proj_mad']:.4f} -> "
        f"{after_projection['metrics']['r_proj_mad']:.4f}"
    )
    print(f"global recommendation: {globally_recommended} ({metrics['global_decision']['reason']})")
    print(f"metrics_json: {metrics_path.resolve()}")
    print(f"window_csv: {window_csv_path.resolve()}")
    print(f"r_window_csv: {r_window_csv_path.resolve()}")
    print(f"cleaned_npz: {cleaned_npz_path.resolve()}")
    print(f"candidate_npz: {candidate_npz_path.resolve()}")
    print(f"dashboard_plot: {dashboard_path.resolve()}")
    print(f"psd_compare_plot: {psd_path.resolve()}")
    print(f"r_quality_plot: {r_quality_path.resolve()}")


if __name__ == "__main__":
    main()
