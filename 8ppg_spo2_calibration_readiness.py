"""Apply R-to-SpO2 calibration and score SpO2 readiness."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RATIO_WINDOW_CSV_FILE = "ratio_sweep_outputs/ratio_sweep_window_metrics.csv"
RATIO_FEATURES_FILE = "ratio_sweep_outputs/ratio_sweep_features.npz"
RATIO_METRICS_FILE = "ratio_sweep_outputs/ratio_sweep_metrics.json"
CLEANED_INPUT_FILE = "slow_modulation_outputs/recommended_cleaned_ppg.npz"
PREPROCESSED_INPUT_FILE = "preprocess_outputs/preprocessed_ppg.npz"
OUTPUT_DIR = "spo2_calibration_outputs"

METRICS_JSON_FILE = "spo2_calibration_metrics.json"
WINDOW_METRICS_CSV_FILE = "spo2_calibration_window_metrics.csv"
FEATURES_NPZ_FILE = "spo2_calibration_features.npz"
DASHBOARD_PLOT_FILE = "spo2_calibration_dashboard.png"
SHOW_PLOT = False

# Device calibration model. Supported values: "quadratic" and "piecewise".
CALIBRATION_MODEL = "piecewise"
QUADRATIC_COEFFS = np.asarray([-1.755350847, -29.573163045, 110.586417515], dtype=float)
PIECEWISE_MODEL_COEFFS = np.asarray([113.5, -26.34, 0.7, -54.55, -38.55, 0.87], dtype=float)
SPO2_CLIP_RANGE = (65.0, 100.0)

# Change this to the real R coverage of the device calibration dataset if it is known.
CALIBRATION_VALID_R_RANGE = (0.20, 1.40)

# Physiological display range is a hard sanity range; normal resting range is only a warning by default.
PHYSIOLOGICAL_SPO2_RANGE = (65.0, 100.0)
NORMAL_RESTING_SPO2_RANGE = (90.0, 100.0)
NORMAL_RESTING_RANGE_IS_REQUIRED_FOR_READY = False

SLOW_MODULATION_BAND = (0.15, 0.45)
ACC_MOTION_BAND = (0.15, 0.60)
PLOT_START_SECONDS = 200.0
PLOT_DURATION_SECONDS = 85.0

MIN_ACCEPTED_WINDOW_FRACTION = 0.65
MIN_R_IN_CALIBRATION_RANGE_FRACTION = 0.95
MIN_PHYSIOLOGICAL_SPO2_FRACTION = 0.95
MAX_CLAMPED_SPO2_FRACTION = 0.05
MAX_R_STAR_CV = 0.05
MAX_SPO2_WINDOW_JUMP_P95 = 3.0
MAX_ABS_SPO2_SLOW_COUPLING = 0.30
MAX_ABS_SPO2_ACC_COUPLING = 0.30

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


def load_ratio_rows(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as file_obj:
        reader = csv.DictReader(file_obj)
        for row in reader:
            parsed = {}
            for key, value in row.items():
                if key == "accepted":
                    parsed[key] = value == "True"
                elif key == "reject_reason":
                    parsed[key] = value
                else:
                    try:
                        parsed[key] = float(value)
                    except (TypeError, ValueError):
                        parsed[key] = np.nan
            rows.append(parsed)
    return rows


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


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def stat(values, fn, default=np.nan):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return default
    return float(fn(values))


def mad(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    return float(np.nanmedian(np.abs(values - np.nanmedian(values))))


def rms(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan
    return float(np.sqrt(np.nanmean(values**2)))


def robust_z(values):
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values)
    scale = 1.4826 * mad(values)
    if not np.isfinite(scale) or scale <= 0:
        return np.zeros_like(values, dtype=float)
    return (values - median) / scale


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


def bandpass(values, sample_rate_hz, band):
    from scipy import signal

    values = np.asarray(values, dtype=float)
    nyquist = 0.5 * sample_rate_hz
    low = band[0] / nyquist
    high = band[1] / nyquist
    b_coeff, a_coeff = signal.butter(3, [low, high], btype="bandpass")
    return signal.filtfilt(b_coeff, a_coeff, values)


def piecewise_spo2(input_r, clip=True):
    r_values = np.asarray(input_r, dtype=float)
    b0, b1, b2, b3, b4, b5 = PIECEWISE_MODEL_COEFFS
    spo2 = np.full_like(r_values, np.nan, dtype=float)

    first = r_values <= b2
    second = (r_values > b2) & (r_values <= b5)
    third = r_values > b5

    spo2[first] = b0 + b1 * r_values[first]
    spo2[second] = b0 + b1 * b2 + b3 * (r_values[second] - b2)
    spo2[third] = b0 + b1 * b2 + b3 * (b5 - b2) + b4 * (r_values[third] - b5)

    if clip:
        spo2 = np.clip(spo2, SPO2_CLIP_RANGE[0], SPO2_CLIP_RANGE[1])
    return spo2


def quadratic_spo2(input_r, clip=True):
    r_values = np.asarray(input_r, dtype=float)
    a2, a1, a0 = QUADRATIC_COEFFS
    spo2 = a2 * r_values**2 + a1 * r_values + a0
    if clip:
        spo2 = np.clip(spo2, SPO2_CLIP_RANGE[0], SPO2_CLIP_RANGE[1])
    return spo2


def calibrated_spo2(input_r, clip=True):
    if CALIBRATION_MODEL == "quadratic":
        return quadratic_spo2(input_r, clip=clip)
    if CALIBRATION_MODEL == "piecewise":
        return piecewise_spo2(input_r, clip=clip)
    raise ValueError(f"Unsupported CALIBRATION_MODEL: {CALIBRATION_MODEL}")


def calibration_label():
    if CALIBRATION_MODEL == "quadratic":
        a2, a1, a0 = QUADRATIC_COEFFS
        return f"quadratic: {a2:.6g}R^2 + {a1:.6g}R + {a0:.6g}"
    if CALIBRATION_MODEL == "piecewise":
        return "piecewise"
    return CALIBRATION_MODEL


def in_range(values, value_range):
    values = np.asarray(values, dtype=float)
    return np.isfinite(values) & (values >= value_range[0]) & (values <= value_range[1])


def build_context_signals(cleaned, preprocessed):
    sample_rate_hz = float(cleaned["sample_rate_hz"])
    red_slow = cleaned["red_clean_slow"].astype(float)
    ir_slow = cleaned["ir_clean_slow"].astype(float)
    green_slow = cleaned["green_clean_slow"].astype(float)
    slow_strength_series = (np.abs(red_slow) + np.abs(ir_slow) + np.abs(green_slow)) / 3.0

    acc_mag = preprocessed["acc_mag"].astype(float)
    acc_motion_series = np.abs(bandpass(acc_mag, sample_rate_hz, ACC_MOTION_BAND))
    return slow_strength_series, acc_motion_series


def window_rms(time_seconds, values, start, end):
    mask = (time_seconds >= start) & (time_seconds < end)
    if np.sum(mask) == 0:
        return np.nan
    return rms(values[mask])


def build_calibrated_rows(ratio_rows, ratio_features, cleaned, preprocessed):
    time_seconds = cleaned["time_seconds"].astype(float)
    slow_strength_series, acc_motion_series = build_context_signals(cleaned, preprocessed)
    calibrated_rows = []

    for row in ratio_rows:
        r_star = row["r_star"]
        r_proj = row["r_proj_median"]
        spo2_star_unclamped = calibrated_spo2([r_star], clip=False)[0]
        spo2_star = calibrated_spo2([r_star], clip=True)[0]
        spo2_proj_unclamped = calibrated_spo2([r_proj], clip=False)[0]
        spo2_proj = calibrated_spo2([r_proj], clip=True)[0]
        spo2_clamped = bool(np.isfinite(spo2_star_unclamped) and abs(spo2_star - spo2_star_unclamped) > 1e-9)

        calibrated_rows.append(
            {
                "window_start_seconds": row["window_start_seconds"],
                "window_end_seconds": row["window_end_seconds"],
                "window_center_seconds": row["window_center_seconds"],
                "accepted": row["accepted"],
                "reject_reason": row["reject_reason"],
                "valid_fraction": row["valid_fraction"],
                "confidence": row["confidence"],
                "r_star": r_star,
                "r_proj_median": r_proj,
                "window_r_proj_cv": row["r_proj_cv"],
                "agreement_with_projection": row["agreement_with_projection"],
                "spo2_from_r_star_unclamped": spo2_star_unclamped,
                "spo2_from_r_star": spo2_star,
                "spo2_from_r_proj_unclamped": spo2_proj_unclamped,
                "spo2_from_r_proj": spo2_proj,
                "spo2_star_minus_projection": spo2_star - spo2_proj,
                "r_star_in_calibration_range": bool(in_range([r_star], CALIBRATION_VALID_R_RANGE)[0]),
                "spo2_in_physiological_range": bool(in_range([spo2_star], PHYSIOLOGICAL_SPO2_RANGE)[0]),
                "spo2_in_normal_resting_range": bool(in_range([spo2_star], NORMAL_RESTING_SPO2_RANGE)[0]),
                "spo2_was_clamped": spo2_clamped,
                "slow_strength_rms": window_rms(
                    time_seconds,
                    slow_strength_series,
                    row["window_start_seconds"],
                    row["window_end_seconds"],
                ),
                "acc_motion_rms": window_rms(
                    time_seconds,
                    acc_motion_series,
                    row["window_start_seconds"],
                    row["window_end_seconds"],
                ),
                "spo2_step_from_previous_pp": np.nan,
                "spo2_step_per_10s_pp": np.nan,
            }
        )

    accepted_indexes = [
        index
        for index, row in enumerate(calibrated_rows)
        if row["accepted"] and np.isfinite(row["spo2_from_r_star"])
    ]
    accepted_indexes = sorted(accepted_indexes, key=lambda index: calibrated_rows[index]["window_center_seconds"])
    for previous_index, current_index in zip(accepted_indexes[:-1], accepted_indexes[1:]):
        previous = calibrated_rows[previous_index]
        current = calibrated_rows[current_index]
        dt_seconds = current["window_center_seconds"] - previous["window_center_seconds"]
        jump = abs(current["spo2_from_r_star"] - previous["spo2_from_r_star"])
        current["spo2_step_from_previous_pp"] = jump
        current["spo2_step_per_10s_pp"] = jump / max(dt_seconds / 10.0, 1e-12)

    spo2_series_unclamped = calibrated_spo2(ratio_features["ratio_series"], clip=False)
    spo2_series = calibrated_spo2(ratio_features["ratio_series"], clip=True)

    return calibrated_rows, {
        "time_seconds": time_seconds,
        "spo2_series": spo2_series,
        "spo2_series_unclamped": spo2_series_unclamped,
        "slow_strength_series": slow_strength_series,
        "acc_motion_series": acc_motion_series,
    }


def compute_summary(calibrated_rows, calibrated_series, ratio_metrics):
    accepted_rows = [row for row in calibrated_rows if row["accepted"]]
    accepted_r = np.asarray([row["r_star"] for row in accepted_rows], dtype=float)
    accepted_spo2 = np.asarray([row["spo2_from_r_star"] for row in accepted_rows], dtype=float)
    accepted_spo2_unclamped = np.asarray([row["spo2_from_r_star_unclamped"] for row in accepted_rows], dtype=float)
    accepted_slow = np.asarray([row["slow_strength_rms"] for row in accepted_rows], dtype=float)
    accepted_acc = np.asarray([row["acc_motion_rms"] for row in accepted_rows], dtype=float)
    accepted_jumps = np.asarray([row["spo2_step_from_previous_pp"] for row in accepted_rows], dtype=float)
    accepted_jumps_per_10s = np.asarray([row["spo2_step_per_10s_pp"] for row in accepted_rows], dtype=float)
    accepted_projection_spo2_delta = np.asarray(
        [abs(row["spo2_star_minus_projection"]) for row in accepted_rows],
        dtype=float,
    )

    ratio_ready = bool(ratio_metrics.get("summary", {}).get("global_ratio_ready_recommended", False))
    accepted_window_fraction = len(accepted_rows) / max(len(calibrated_rows), 1)
    r_in_range_fraction = stat(
        [row["r_star_in_calibration_range"] for row in accepted_rows],
        np.nanmean,
    )
    physiological_fraction = stat(
        [row["spo2_in_physiological_range"] for row in accepted_rows],
        np.nanmean,
    )
    normal_resting_fraction = stat(
        [row["spo2_in_normal_resting_range"] for row in accepted_rows],
        np.nanmean,
    )
    clamped_fraction = stat([row["spo2_was_clamped"] for row in accepted_rows], np.nanmean)

    r_star_cv = stat(accepted_r, np.nanstd) / (stat(accepted_r, np.nanmean) + 1e-12)
    spo2_slow_coupling = safe_corrcoef(accepted_spo2, accepted_slow)
    spo2_acc_coupling = safe_corrcoef(accepted_spo2, accepted_acc)

    ready_checks = {
        "ratio_ready_recommended": ratio_ready,
        "accepted_window_fraction_ok": accepted_window_fraction >= MIN_ACCEPTED_WINDOW_FRACTION,
        "r_star_cv_ok": r_star_cv <= MAX_R_STAR_CV,
        "r_in_calibration_range_ok": r_in_range_fraction >= MIN_R_IN_CALIBRATION_RANGE_FRACTION,
        "physiological_spo2_range_ok": physiological_fraction >= MIN_PHYSIOLOGICAL_SPO2_FRACTION,
        "clamped_spo2_fraction_ok": clamped_fraction <= MAX_CLAMPED_SPO2_FRACTION,
        "spo2_jump_p95_ok": stat(accepted_jumps_per_10s, lambda values: np.nanpercentile(values, 95))
        <= MAX_SPO2_WINDOW_JUMP_P95,
        "spo2_slow_coupling_ok": abs(spo2_slow_coupling) <= MAX_ABS_SPO2_SLOW_COUPLING,
        "spo2_acc_coupling_ok": abs(spo2_acc_coupling) <= MAX_ABS_SPO2_ACC_COUPLING,
    }
    if NORMAL_RESTING_RANGE_IS_REQUIRED_FOR_READY:
        ready_checks["normal_resting_spo2_range_ok"] = normal_resting_fraction >= MIN_PHYSIOLOGICAL_SPO2_FRACTION

    warnings = []
    if normal_resting_fraction < 0.5:
        warnings.append("estimated_spo2_mostly_below_normal_resting_range")
    if clamped_fraction > 0:
        warnings.append("some_estimated_spo2_values_were_clamped")
    if not ratio_ready:
        warnings.append("stage7_ratio_ready_was_false")

    return {
        "window_count": int(len(calibrated_rows)),
        "accepted_window_count": int(len(accepted_rows)),
        "accepted_window_fraction": float(accepted_window_fraction),
        "r_star_median": stat(accepted_r, np.nanmedian),
        "r_star_mean": stat(accepted_r, np.nanmean),
        "r_star_std": stat(accepted_r, np.nanstd),
        "r_star_cv": r_star_cv,
        "r_star_mad": mad(accepted_r),
        "r_star_p05": stat(accepted_r, lambda values: np.nanpercentile(values, 5)),
        "r_star_p95": stat(accepted_r, lambda values: np.nanpercentile(values, 95)),
        "r_in_calibration_range_fraction": r_in_range_fraction,
        "spo2_median": stat(accepted_spo2, np.nanmedian),
        "spo2_mean": stat(accepted_spo2, np.nanmean),
        "spo2_std": stat(accepted_spo2, np.nanstd),
        "spo2_cv": stat(accepted_spo2, np.nanstd) / (stat(accepted_spo2, np.nanmean) + 1e-12),
        "spo2_mad": mad(accepted_spo2),
        "spo2_p05": stat(accepted_spo2, lambda values: np.nanpercentile(values, 5)),
        "spo2_p95": stat(accepted_spo2, lambda values: np.nanpercentile(values, 95)),
        "spo2_unclamped_min": stat(accepted_spo2_unclamped, np.nanmin),
        "spo2_unclamped_max": stat(accepted_spo2_unclamped, np.nanmax),
        "spo2_in_physiological_range_fraction": physiological_fraction,
        "spo2_in_normal_resting_range_fraction": normal_resting_fraction,
        "spo2_clamped_fraction": clamped_fraction,
        "spo2_step_from_previous_median_pp": stat(accepted_jumps, np.nanmedian),
        "spo2_step_from_previous_p95_pp": stat(accepted_jumps, lambda values: np.nanpercentile(values, 95)),
        "spo2_step_from_previous_max_pp": stat(accepted_jumps, np.nanmax),
        "spo2_step_per_10s_p95_pp": stat(accepted_jumps_per_10s, lambda values: np.nanpercentile(values, 95)),
        "spo2_projection_agreement_median_pp": stat(accepted_projection_spo2_delta, np.nanmedian),
        "spo2_projection_agreement_p95_pp": stat(accepted_projection_spo2_delta, lambda values: np.nanpercentile(values, 95)),
        "r_star_slow_coupling": safe_corrcoef(accepted_r, accepted_slow),
        "r_star_acc_coupling": safe_corrcoef(accepted_r, accepted_acc),
        "spo2_slow_coupling": spo2_slow_coupling,
        "spo2_acc_coupling": spo2_acc_coupling,
        "spo2_series_available_fraction": float(np.mean(np.isfinite(calibrated_series["spo2_series"]))),
        "ready_checks": ready_checks,
        "spo2_calibration_ready_recommended": bool(all(ready_checks.values())),
        "warnings": warnings,
    }


def save_features(path, ratio_features, calibrated_rows, calibrated_series):
    np.savez(
        path,
        time_seconds=calibrated_series["time_seconds"],
        ratio_series=ratio_features["ratio_series"],
        confidence_series=ratio_features["confidence_series"],
        spo2_series=calibrated_series["spo2_series"],
        spo2_series_unclamped=calibrated_series["spo2_series_unclamped"],
        slow_strength_series=calibrated_series["slow_strength_series"],
        acc_motion_series=calibrated_series["acc_motion_series"],
        window_centers=np.asarray([row["window_center_seconds"] for row in calibrated_rows], dtype=float),
        window_accepted=np.asarray([row["accepted"] for row in calibrated_rows], dtype=bool),
        window_r_star=np.asarray([row["r_star"] for row in calibrated_rows], dtype=float),
        window_r_proj=np.asarray([row["r_proj_median"] for row in calibrated_rows], dtype=float),
        window_spo2_from_r_star=np.asarray([row["spo2_from_r_star"] for row in calibrated_rows], dtype=float),
        window_spo2_from_r_proj=np.asarray([row["spo2_from_r_proj"] for row in calibrated_rows], dtype=float),
        window_spo2_step_per_10s_pp=np.asarray([row["spo2_step_per_10s_pp"] for row in calibrated_rows], dtype=float),
        calibration_model=np.asarray(CALIBRATION_MODEL),
        quadratic_coeffs=QUADRATIC_COEFFS,
        piecewise_model_coeffs=PIECEWISE_MODEL_COEFFS,
    )


def plot_dashboard(path, ratio_features, calibrated_rows, calibrated_series, cleaned, summary):
    time_seconds = calibrated_series["time_seconds"]
    start = PLOT_START_SECONDS
    end = PLOT_START_SECONDS + PLOT_DURATION_SECONDS
    plot_mask = (time_seconds >= start) & (time_seconds <= end)

    centers = np.asarray([row["window_center_seconds"] for row in calibrated_rows], dtype=float)
    accepted = np.asarray([row["accepted"] for row in calibrated_rows], dtype=bool)
    r_star = np.asarray([row["r_star"] for row in calibrated_rows], dtype=float)
    r_proj = np.asarray([row["r_proj_median"] for row in calibrated_rows], dtype=float)
    spo2_star = np.asarray([row["spo2_from_r_star"] for row in calibrated_rows], dtype=float)
    spo2_proj = np.asarray([row["spo2_from_r_proj"] for row in calibrated_rows], dtype=float)
    spo2_jump = np.asarray([row["spo2_step_per_10s_pp"] for row in calibrated_rows], dtype=float)
    slow_strength = np.asarray([row["slow_strength_rms"] for row in calibrated_rows], dtype=float)
    acc_motion = np.asarray([row["acc_motion_rms"] for row in calibrated_rows], dtype=float)

    fig, axes = plt.subplots(5, 1, figsize=(16, 15), sharex=False)
    fig.suptitle("SpO2 calibration readiness dashboard", fontsize=16)

    axes[0].plot(
        time_seconds[plot_mask],
        robust_z(cleaned["red_clean_heart"][plot_mask]),
        color=CHANNEL_COLORS["red"],
        linewidth=1.0,
        label="red heart",
    )
    axes[0].plot(
        time_seconds[plot_mask],
        robust_z(cleaned["ir_clean_heart"][plot_mask]),
        color=CHANNEL_COLORS["ir"],
        linewidth=1.0,
        label="IR heart",
    )
    axes[0].plot(
        time_seconds[plot_mask],
        robust_z(cleaned["green_clean_heart"][plot_mask]),
        color=CHANNEL_COLORS["green"],
        linewidth=1.0,
        label="green heart",
    )
    axes[0].set_title("R-ready heart-band waveform input")
    axes[0].set_ylabel("z-score")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper right")

    axes[1].axhspan(*CALIBRATION_VALID_R_RANGE, color="tab:green", alpha=0.10, label="valid R range")
    if CALIBRATION_MODEL == "piecewise":
        axes[1].axhline(PIECEWISE_MODEL_COEFFS[2], color="tab:gray", linestyle=":", linewidth=1.0, label="breakpoint 1")
        axes[1].axhline(PIECEWISE_MODEL_COEFFS[5], color="tab:gray", linestyle="--", linewidth=1.0, label="breakpoint 2")
    axes[1].plot(centers, r_proj, color="0.55", linewidth=1.0, label="stage5 Rproj")
    axes[1].plot(centers, r_star, color="tab:blue", linewidth=1.0, label="r_star")
    axes[1].scatter(centers[accepted], r_star[accepted], color="tab:green", s=18, label="accepted")
    axes[1].scatter(centers[~accepted], r_star[~accepted], color="tab:red", s=18, marker="x", label="rejected")
    axes[1].set_title("R timeline before calibration")
    axes[1].set_ylabel("R")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="upper right", ncol=2)

    axes[2].axhspan(*PHYSIOLOGICAL_SPO2_RANGE, color="tab:green", alpha=0.08, label="physiological range")
    axes[2].axhspan(*NORMAL_RESTING_SPO2_RANGE, color="tab:blue", alpha=0.08, label="normal resting range")
    axes[2].plot(
        time_seconds[plot_mask],
        calibrated_series["spo2_series"][plot_mask],
        color="tab:purple",
        linewidth=1.2,
        label="SpO2 series from r_star",
    )
    axes[2].plot(centers, spo2_proj, color="0.55", linewidth=1.0, label="SpO2 from Rproj")
    axes[2].scatter(centers[accepted], spo2_star[accepted], color="tab:green", s=18, label="accepted window SpO2")
    axes[2].scatter(centers[~accepted], spo2_star[~accepted], color="tab:red", s=18, marker="x", label="rejected window SpO2")
    axes[2].set_title(f"Estimated SpO2 after {calibration_label()} calibration")
    axes[2].set_ylabel("SpO2 (%)")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(loc="upper right", ncol=2)

    axes[3].plot(centers, spo2_jump, color="tab:orange", linewidth=1.0, marker="o", markersize=3)
    axes[3].axhline(MAX_SPO2_WINDOW_JUMP_P95, color="tab:red", linestyle="--", linewidth=1.0, label="jump p95 limit")
    axes[3].set_title("SpO2 window-to-window jump")
    axes[3].set_ylabel("pp / 10s")
    axes[3].grid(True, alpha=0.25)
    axes[3].legend(loc="upper right")

    axes[4].plot(centers, robust_z(spo2_star), color="tab:purple", linewidth=1.2, label="SpO2 z")
    axes[4].plot(centers, robust_z(slow_strength), color="tab:orange", linewidth=1.0, label="slow strength z")
    axes[4].plot(centers, robust_z(acc_motion), color="tab:gray", linewidth=1.0, label="ACC motion z")
    axes[4].set_title(
        "SpO2 vs slow/ACC context "
        f"(slow corr={summary['spo2_slow_coupling']:.3f}, acc corr={summary['spo2_acc_coupling']:.3f})"
    )
    axes[4].set_ylabel("robust z")
    axes[4].set_xlabel("Time (s)")
    axes[4].grid(True, alpha=0.25)
    axes[4].legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=160)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    ratio_rows = load_ratio_rows(RATIO_WINDOW_CSV_FILE)
    ratio_features = load_npz(RATIO_FEATURES_FILE)
    ratio_metrics = load_json(RATIO_METRICS_FILE)
    cleaned = load_npz(CLEANED_INPUT_FILE)
    preprocessed = load_npz(PREPROCESSED_INPUT_FILE)

    calibrated_rows, calibrated_series = build_calibrated_rows(
        ratio_rows,
        ratio_features,
        cleaned,
        preprocessed,
    )
    summary = compute_summary(calibrated_rows, calibrated_series, ratio_metrics)

    metrics = {
        "config": {
            "ratio_window_csv_file": RATIO_WINDOW_CSV_FILE,
            "ratio_features_file": RATIO_FEATURES_FILE,
            "ratio_metrics_file": RATIO_METRICS_FILE,
            "cleaned_input_file": CLEANED_INPUT_FILE,
            "preprocessed_input_file": PREPROCESSED_INPUT_FILE,
            "calibration_model": CALIBRATION_MODEL,
            "quadratic_coeffs": QUADRATIC_COEFFS,
            "piecewise_model_coeffs": PIECEWISE_MODEL_COEFFS,
            "spo2_clip_range": SPO2_CLIP_RANGE,
            "calibration_valid_r_range": CALIBRATION_VALID_R_RANGE,
            "physiological_spo2_range": PHYSIOLOGICAL_SPO2_RANGE,
            "normal_resting_spo2_range": NORMAL_RESTING_SPO2_RANGE,
            "normal_resting_range_is_required_for_ready": NORMAL_RESTING_RANGE_IS_REQUIRED_FOR_READY,
            "slow_modulation_band": SLOW_MODULATION_BAND,
            "acc_motion_band": ACC_MOTION_BAND,
            "min_accepted_window_fraction": MIN_ACCEPTED_WINDOW_FRACTION,
            "min_r_in_calibration_range_fraction": MIN_R_IN_CALIBRATION_RANGE_FRACTION,
            "min_physiological_spo2_fraction": MIN_PHYSIOLOGICAL_SPO2_FRACTION,
            "max_clamped_spo2_fraction": MAX_CLAMPED_SPO2_FRACTION,
            "max_r_star_cv": MAX_R_STAR_CV,
            "max_spo2_window_jump_p95": MAX_SPO2_WINDOW_JUMP_P95,
            "max_abs_spo2_slow_coupling": MAX_ABS_SPO2_SLOW_COUPLING,
            "max_abs_spo2_acc_coupling": MAX_ABS_SPO2_ACC_COUPLING,
        },
        "summary": summary,
    }

    metrics_path = output_dir / METRICS_JSON_FILE
    with metrics_path.open("w", encoding="utf-8") as file_obj:
        json.dump(serializable(metrics), file_obj, indent=2, ensure_ascii=False)

    window_csv_path = output_dir / WINDOW_METRICS_CSV_FILE
    write_csv(window_csv_path, calibrated_rows)

    features_path = output_dir / FEATURES_NPZ_FILE
    save_features(features_path, ratio_features, calibrated_rows, calibrated_series)

    dashboard_path = output_dir / DASHBOARD_PLOT_FILE
    plot_dashboard(dashboard_path, ratio_features, calibrated_rows, calibrated_series, cleaned, summary)

    print("=== SpO2 calibration readiness summary ===")
    print(
        f"accepted_windows: {summary['accepted_window_count']}/{summary['window_count']} "
        f"({summary['accepted_window_fraction']:.3f})"
    )
    print(
        f"r_star median: {summary['r_star_median']:.3f}; "
        f"CV: {summary['r_star_cv']:.3f}; "
        f"in calibration range: {summary['r_in_calibration_range_fraction']:.3f}"
    )
    print(
        f"SpO2 median: {summary['spo2_median']:.2f}%; "
        f"p05-p95: {summary['spo2_p05']:.2f}-{summary['spo2_p95']:.2f}%; "
        f"jump p95: {summary['spo2_step_per_10s_p95_pp']:.2f} pp/10s"
    )
    print(
        f"SpO2 slow coupling: {summary['spo2_slow_coupling']:.3f}; "
        f"ACC coupling: {summary['spo2_acc_coupling']:.3f}; "
        f"calibration_ready_recommended: {summary['spo2_calibration_ready_recommended']}"
    )
    if summary["warnings"]:
        print("warnings: " + ", ".join(summary["warnings"]))
    print(f"metrics_json: {metrics_path.resolve()}")
    print(f"window_csv: {window_csv_path.resolve()}")
    print(f"features_npz: {features_path.resolve()}")
    print(f"dashboard_plot: {dashboard_path.resolve()}")


if __name__ == "__main__":
    main()
