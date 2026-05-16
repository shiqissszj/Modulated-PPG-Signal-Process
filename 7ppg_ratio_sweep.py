"""Sweep red/IR ratio candidates and build the final R-ready confidence dashboard."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CLEANED_INPUT_FILE = "slow_modulation_outputs/recommended_cleaned_ppg.npz"
PROJECTION_FEATURES_FILE = "projection_refinement_outputs/projection_refinement_features.npz"
PROJECTION_METRICS_FILE = "projection_refinement_outputs/projection_refinement_metrics.json"
WINDOW_R_CSV_FILE = "projection_refinement_outputs/window_r_features.csv"
OUTPUT_DIR = "ratio_sweep_outputs"

METRICS_JSON_FILE = "ratio_sweep_metrics.json"
WINDOW_METRICS_CSV_FILE = "ratio_sweep_window_metrics.csv"
CURVE_CSV_FILE = "ratio_sweep_curve.csv"
FEATURES_NPZ_FILE = "ratio_sweep_features.npz"
READY_PPG_FILE = "ratio_ready_ppg.npz"
DASHBOARD_PLOT_FILE = "ratio_sweep_dashboard.png"
SCORE_GALLERY_PLOT_FILE = "ratio_sweep_score_gallery.png"
PSD_PLOT_FILE = "ratio_sweep_psd_compare.png"
SHOW_PLOT = False

RED_HEART_KEY = "red_clean_heart"
IR_HEART_KEY = "ir_clean_heart"
GREEN_HEART_KEY = "green_clean_heart"

RATIO_CANDIDATES = np.round(np.arange(0.20, 1.401, 0.02), 2)
WINDOW_SECONDS = 30.0
STEP_SECONDS = 10.0
MIN_VALID_BEATS = 8
MIN_VALID_FRACTION = 0.70
MIN_CONFIDENCE = 0.50
MAX_AGREEMENT_DELTA = 0.12
MAX_EDGE_MARGIN = 2
MIN_WAVE_REDUCTION_RATIO = 0.92
MIN_AMP_REDUCTION_RATIO = 0.92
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


def load_window_rows(path):
    rows = []
    with Path(path).open("r", encoding="utf-8") as file_obj:
        reader = csv.DictReader(file_obj)
        for row in reader:
            rows.append(
                {
                    "window_start_seconds": float(row["window_start_seconds"]),
                    "window_end_seconds": float(row["window_end_seconds"]),
                    "window_center_seconds": float(row["window_center_seconds"]),
                    "total_beat_count": int(float(row["total_beat_count"])),
                    "valid_beat_count": int(float(row["valid_beat_count"])),
                    "valid_fraction": float(row["valid_fraction"]),
                    "r_proj_median": float(row["r_proj_median"]),
                    "r_proj_weighted_mean": float(row["r_proj_weighted_mean"]),
                    "r_proj_mad": float(row["r_proj_mad"]),
                    "r_proj_cv": float(row["r_proj_cv"]),
                    "r_proj_p05": float(row["r_proj_p05"]),
                    "r_proj_p95": float(row["r_proj_p95"]),
                    "base_r_proj_median": float(row["base_r_proj_median"]),
                    "base_r_proj_mad": float(row["base_r_proj_mad"]),
                    "base_valid_fraction": float(row["base_valid_fraction"]),
                    "base_p2p_r_median": float(row["base_p2p_r_median"]),
                    "base_p2p_r_mad": float(row["base_p2p_r_mad"]),
                    "red_lag_median_ms": float(row["red_lag_median_ms"]),
                    "ir_lag_median_ms": float(row["ir_lag_median_ms"]),
                    "red_template_corr_median": float(row["red_template_corr_median"]),
                    "ir_template_corr_median": float(row["ir_template_corr_median"]),
                }
            )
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


def centered(values):
    values = np.asarray(values, dtype=float)
    return values - np.nanmean(values)


def rms(values):
    values = np.asarray(values, dtype=float)
    return float(np.sqrt(np.nanmean(values**2)))


def mad(values):
    values = np.asarray(values, dtype=float)
    return float(np.nanmedian(np.abs(values - np.nanmedian(values))))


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


def stat(values, fn, default=np.nan):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return default
    return float(fn(values))


def flatten_segments(segments):
    segments = np.asarray(segments, dtype=float)
    if segments.ndim != 2:
        return np.array([], dtype=float)
    valid_rows = np.all(np.isfinite(segments), axis=1)
    if not np.any(valid_rows):
        return np.array([], dtype=float)
    return segments[valid_rows].reshape(-1)


def candidate_components(red_flat, ir_flat, green_flat, red_amp, ir_amp, candidates):
    red_scale = rms(red_flat) + 1e-12
    amp_scale = rms(red_amp) + 1e-12
    wave_residual_norm = []
    amp_residual_norm = []
    green_residual_corr = []
    for ratio in candidates:
        residual = red_flat - ratio * ir_flat
        wave_residual_norm.append(rms(residual) / red_scale)
        amp_residual_norm.append(rms(red_amp - ratio * ir_amp) / amp_scale)
        green_residual_corr.append(abs(safe_corrcoef(residual, green_flat)))
    return (
        np.asarray(wave_residual_norm, dtype=float),
        np.asarray(amp_residual_norm, dtype=float),
        np.asarray(green_residual_corr, dtype=float),
    )


def combined_score(wave_residual_norm, amp_residual_norm, green_residual_corr):
    wave_z = robust_z(wave_residual_norm)
    amp_z = robust_z(amp_residual_norm)
    green_z = robust_z(green_residual_corr)
    score = 0.50 * wave_z + 0.35 * amp_z + 0.15 * green_z
    return score, wave_z, amp_z, green_z


def window_score_stats(scores, candidates, selected_index):
    finite_scores = np.asarray(scores, dtype=float)
    best_score = float(finite_scores[selected_index])
    sorted_scores = np.sort(finite_scores[np.isfinite(finite_scores)])
    if len(sorted_scores) >= 2:
        second_best = float(sorted_scores[1])
    else:
        second_best = best_score
    score_range = float(sorted_scores[-1] - sorted_scores[0]) if len(sorted_scores) else 0.0
    margin = second_best - best_score
    margin_fraction = np.clip(margin / (score_range + 1e-12), 0.0, 1.0)

    threshold = best_score + 0.10 * score_range
    selected = candidates[finite_scores <= threshold]
    if len(selected) >= 2:
        width = float(np.max(selected) - np.min(selected))
    else:
        width = 0.0
    span = float(candidates[-1] - candidates[0]) + 1e-12
    width_fraction = np.clip(width / span, 0.0, 1.0)
    sharpness_fraction = 1.0 - width_fraction
    confidence = 0.5 * margin_fraction + 0.5 * sharpness_fraction
    return {
        "best_score": best_score,
        "second_best_score": second_best,
        "score_range": score_range,
        "score_margin": margin,
        "score_margin_fraction": float(margin_fraction),
        "score_width": width,
        "score_width_fraction": float(width_fraction),
        "confidence": float(np.clip(confidence, 0.0, 1.0)),
    }


def rolling_ratio_series(time_seconds, window_rows, accepted_mask):
    centers = np.asarray([row["window_center_seconds"] for row in window_rows], dtype=float)
    values = np.asarray([row["r_star"] for row in window_rows], dtype=float)
    confidence = np.asarray([row["confidence"] for row in window_rows], dtype=float)
    if np.sum(accepted_mask) >= 2:
        centers_use = centers[accepted_mask]
        values_use = values[accepted_mask]
        confidence_use = confidence[accepted_mask]
    elif len(values) >= 2:
        centers_use = centers
        values_use = values
        confidence_use = confidence
    else:
        return np.full_like(time_seconds, np.nan, dtype=float), np.full_like(time_seconds, np.nan, dtype=float)

    order = np.argsort(centers_use)
    centers_use = centers_use[order]
    values_use = values_use[order]
    confidence_use = confidence_use[order]

    if len(centers_use) == 1:
        ratio_series = np.full_like(time_seconds, values_use[0], dtype=float)
        conf_series = np.full_like(time_seconds, confidence_use[0], dtype=float)
        return ratio_series, conf_series

    ratio_series = np.interp(time_seconds, centers_use, values_use, left=values_use[0], right=values_use[-1])
    conf_series = np.interp(time_seconds, centers_use, confidence_use, left=confidence_use[0], right=confidence_use[-1])
    return ratio_series, conf_series


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def compute_ratio_sweep(cleaned, projection, projection_metrics, stage5_rows):
    sample_rate_hz = float(cleaned["sample_rate_hz"])
    time_seconds = cleaned["time_seconds"].astype(float)
    peak_times = projection["valid_peak_times_seconds"].astype(float)
    valid_mask = projection["is_valid_refined"].astype(bool)
    red_segments = projection["red_aligned_segments"][valid_mask].astype(float)
    ir_segments = projection["ir_aligned_segments"][valid_mask].astype(float)
    green_segments = projection["green_segments"][valid_mask].astype(float)
    red_amp = np.abs(projection["red_projection_amplitude"][valid_mask].astype(float))
    ir_amp = np.abs(projection["ir_projection_amplitude"][valid_mask].astype(float))
    r_proj = projection["r_proj"][valid_mask].astype(float)

    red_heart = cleaned[RED_HEART_KEY].astype(float)
    ir_heart = cleaned[IR_HEART_KEY].astype(float)
    green_heart = cleaned[GREEN_HEART_KEY].astype(float)

    curve_rows = []
    window_rows = []

    for window_index, stage5_row in enumerate(stage5_rows):
        start = stage5_row["window_start_seconds"]
        end = stage5_row["window_end_seconds"]
        center = stage5_row["window_center_seconds"]
        window_mask = (peak_times >= start) & (peak_times < end)
        valid_count = int(np.sum(window_mask))
        total_count = int(stage5_row["total_beat_count"])
        valid_fraction = float(stage5_row["valid_fraction"])
        if valid_count < MIN_VALID_BEATS or valid_fraction < MIN_VALID_FRACTION:
            row = {
                **stage5_row,
                "r_star_wave": np.nan,
                "r_star_amp": np.nan,
                "r_star": np.nan,
                "best_score": np.nan,
                "second_best_score": np.nan,
                "score_range": np.nan,
                "score_margin": np.nan,
                "score_margin_fraction": np.nan,
                "score_width": np.nan,
                "score_width_fraction": np.nan,
                "confidence": 0.0,
                "agreement_with_projection": np.nan,
                "wave_residual_ratio_to_unity": np.nan,
                "amp_residual_ratio_to_unity": np.nan,
                "green_residual_corr_at_r_star": np.nan,
                "accepted": False,
                "reject_reason": "insufficient_beats",
            }
            window_rows.append(row)
            continue

        red_window_segments = red_segments[window_mask]
        ir_window_segments = ir_segments[window_mask]
        green_window_segments = green_segments[window_mask]
        red_window_amp = red_amp[window_mask]
        ir_window_amp = ir_amp[window_mask]

        red_flat = flatten_segments(red_window_segments)
        ir_flat = flatten_segments(ir_window_segments)
        green_flat = flatten_segments(green_window_segments)
        finite_amp = np.isfinite(red_window_amp) & np.isfinite(ir_window_amp)
        red_window_amp = red_window_amp[finite_amp]
        ir_window_amp = ir_window_amp[finite_amp]
        if len(red_flat) == 0 or len(ir_flat) == 0 or len(green_flat) == 0 or len(red_window_amp) == 0:
            row = {
                **stage5_row,
                "r_star_wave": np.nan,
                "r_star_amp": np.nan,
                "r_star": np.nan,
                "best_score": np.nan,
                "second_best_score": np.nan,
                "score_range": np.nan,
                "score_margin": np.nan,
                "score_margin_fraction": np.nan,
                "score_width": np.nan,
                "score_width_fraction": np.nan,
                "confidence": 0.0,
                "agreement_with_projection": np.nan,
                "wave_residual_ratio_to_unity": np.nan,
                "amp_residual_ratio_to_unity": np.nan,
                "green_residual_corr_at_r_star": np.nan,
                "accepted": False,
                "reject_reason": "invalid_segments",
            }
            window_rows.append(row)
            continue

        wave_residual_norm, amp_residual_norm, green_residual_corr = candidate_components(
            red_flat,
            ir_flat,
            green_flat,
            red_window_amp,
            ir_window_amp,
            RATIO_CANDIDATES,
        )
        score, wave_z, amp_z, green_z = combined_score(wave_residual_norm, amp_residual_norm, green_residual_corr)
        best_index = int(np.nanargmin(score))
        r_star = float(RATIO_CANDIDATES[best_index])
        r_star_wave = float(RATIO_CANDIDATES[int(np.nanargmin(wave_residual_norm))])
        r_star_amp = float(RATIO_CANDIDATES[int(np.nanargmin(amp_residual_norm))])
        score_stats = window_score_stats(score, RATIO_CANDIDATES, best_index)
        wave_unity = float(wave_residual_norm[int(np.argmin(np.abs(RATIO_CANDIDATES - 1.0)))])
        amp_unity = float(amp_residual_norm[int(np.argmin(np.abs(RATIO_CANDIDATES - 1.0)))])
        green_at_star = float(green_residual_corr[best_index])
        wave_ratio = float(wave_residual_norm[best_index] / (wave_unity + 1e-12))
        amp_ratio = float(amp_residual_norm[best_index] / (amp_unity + 1e-12))
        agreement = float(abs(r_star - stage5_row["r_proj_median"]))
        edge_hit = bool(best_index <= MAX_EDGE_MARGIN or best_index >= len(RATIO_CANDIDATES) - 1 - MAX_EDGE_MARGIN)
        accepted = bool(
            valid_count >= MIN_VALID_BEATS
            and valid_fraction >= MIN_VALID_FRACTION
            and score_stats["confidence"] >= MIN_CONFIDENCE
            and agreement <= MAX_AGREEMENT_DELTA
            and not edge_hit
            and wave_ratio <= MIN_WAVE_REDUCTION_RATIO
            and amp_ratio <= MIN_AMP_REDUCTION_RATIO
        )
        reject_reasons = []
        if valid_count < MIN_VALID_BEATS:
            reject_reasons.append("insufficient_beats")
        if valid_fraction < MIN_VALID_FRACTION:
            reject_reasons.append("low_valid_fraction")
        if score_stats["confidence"] < MIN_CONFIDENCE:
            reject_reasons.append("low_confidence")
        if agreement > MAX_AGREEMENT_DELTA:
            reject_reasons.append("disagree_with_projection")
        if edge_hit:
            reject_reasons.append("edge_solution")
        if wave_ratio > MIN_WAVE_REDUCTION_RATIO:
            reject_reasons.append("weak_wave_improvement")
        if amp_ratio > MIN_AMP_REDUCTION_RATIO:
            reject_reasons.append("weak_amp_improvement")

        row = {
            **stage5_row,
            "r_star_wave": r_star_wave,
            "r_star_amp": r_star_amp,
            "r_star": r_star,
            "best_score": score_stats["best_score"],
            "second_best_score": score_stats["second_best_score"],
            "score_range": score_stats["score_range"],
            "score_margin": score_stats["score_margin"],
            "score_margin_fraction": score_stats["score_margin_fraction"],
            "score_width": score_stats["score_width"],
            "score_width_fraction": score_stats["score_width_fraction"],
            "confidence": score_stats["confidence"],
            "agreement_with_projection": agreement,
            "wave_residual_ratio_to_unity": wave_ratio,
            "amp_residual_ratio_to_unity": amp_ratio,
            "green_residual_corr_at_r_star": green_at_star,
            "accepted": accepted,
            "reject_reason": "accepted" if accepted else "|".join(reject_reasons),
        }
        window_rows.append(row)

        for ratio_index, ratio in enumerate(RATIO_CANDIDATES):
            curve_rows.append(
                {
                    "window_index": window_index,
                    "window_center_seconds": center,
                    "candidate_ratio": float(ratio),
                    "wave_residual_norm": float(wave_residual_norm[ratio_index]),
                    "amp_residual_norm": float(amp_residual_norm[ratio_index]),
                    "green_residual_corr": float(green_residual_corr[ratio_index]),
                    "combined_score": float(score[ratio_index]),
                    "wave_z": float(wave_z[ratio_index]),
                    "amp_z": float(amp_z[ratio_index]),
                    "green_z": float(green_z[ratio_index]),
                }
            )

    accepted_mask = np.asarray([row["accepted"] for row in window_rows], dtype=bool)
    ratio_series, confidence_series = rolling_ratio_series(time_seconds, window_rows, accepted_mask)
    scaled_ir_series = ratio_series * ir_heart
    residual_series = red_heart - scaled_ir_series
    ratio_scaled_red_series = red_heart / np.maximum(ratio_series, 1e-12)

    return {
        "window_rows": window_rows,
        "curve_rows": curve_rows,
        "accepted_mask": accepted_mask,
        "ratio_series": ratio_series,
        "confidence_series": confidence_series,
        "scaled_ir_series": scaled_ir_series,
        "residual_series": residual_series,
        "ratio_scaled_red_series": ratio_scaled_red_series,
        "time_seconds": time_seconds,
        "red_heart": red_heart,
        "ir_heart": ir_heart,
        "green_heart": green_heart,
        "r_proj_reference": np.asarray([row["r_proj_median"] for row in window_rows], dtype=float),
        "window_centers": np.asarray([row["window_center_seconds"] for row in window_rows], dtype=float),
    }


def compute_global_metrics(result, projection_metrics, stage5_rows):
    window_rows = result["window_rows"]
    accepted_mask = result["accepted_mask"]
    accepted_rows = [row for row in window_rows if row["accepted"]]
    accepted_r = np.asarray([row["r_star"] for row in accepted_rows], dtype=float)
    accepted_confidence = np.asarray([row["confidence"] for row in accepted_rows], dtype=float)
    accepted_agreement = np.asarray([row["agreement_with_projection"] for row in accepted_rows], dtype=float)
    accepted_wave_ratio = np.asarray([row["wave_residual_ratio_to_unity"] for row in accepted_rows], dtype=float)
    accepted_amp_ratio = np.asarray([row["amp_residual_ratio_to_unity"] for row in accepted_rows], dtype=float)
    accepted_valid_fraction = np.asarray([row["valid_fraction"] for row in accepted_rows], dtype=float)
    accepted_r_proj = np.asarray([row["r_proj_median"] for row in accepted_rows], dtype=float)

    all_r = np.asarray([row["r_star"] for row in window_rows if np.isfinite(row["r_star"])], dtype=float)
    all_confidence = np.asarray([row["confidence"] for row in window_rows if np.isfinite(row["confidence"])], dtype=float)
    all_valid_fraction = np.asarray([row["valid_fraction"] for row in window_rows], dtype=float)
    all_ratio_rows = np.asarray([row["wave_residual_ratio_to_unity"] for row in accepted_rows], dtype=float)
    all_amp_rows = np.asarray([row["amp_residual_ratio_to_unity"] for row in accepted_rows], dtype=float)

    ratio_ready_recommended = bool(
        len(accepted_rows) > 0
        and np.nanmedian(accepted_confidence) >= MIN_CONFIDENCE
        and np.nanmedian(accepted_agreement) <= MAX_AGREEMENT_DELTA
        and np.nanmedian(accepted_wave_ratio) <= MIN_WAVE_REDUCTION_RATIO
        and np.nanmedian(accepted_amp_ratio) <= MIN_AMP_REDUCTION_RATIO
        and np.nanmedian(accepted_valid_fraction) >= MIN_VALID_FRACTION
    )

    return {
        "window_count": int(len(window_rows)),
        "candidate_window_count": int(np.sum(np.isfinite(all_r))),
        "accepted_window_count": int(np.sum(accepted_mask)),
        "accepted_window_fraction": float(np.mean(accepted_mask)) if len(window_rows) else np.nan,
        "global_r_star_median": stat(accepted_r, np.nanmedian),
        "global_r_star_mean": stat(accepted_r, np.nanmean),
        "global_r_star_std": stat(accepted_r, np.nanstd),
        "global_r_star_cv": stat(accepted_r, np.nanstd) / (stat(accepted_r, np.nanmean) + 1e-12),
        "global_r_star_mad": mad(accepted_r) if len(accepted_r) else np.nan,
        "global_r_star_p05": stat(accepted_r, lambda values: np.nanpercentile(values, 5)),
        "global_r_star_p95": stat(accepted_r, lambda values: np.nanpercentile(values, 95)),
        "global_confidence_median": stat(accepted_confidence, np.nanmedian),
        "global_confidence_p05": stat(accepted_confidence, lambda values: np.nanpercentile(values, 5)),
        "global_score_margin_median": stat([row["score_margin"] for row in accepted_rows], np.nanmedian),
        "global_score_width_median": stat([row["score_width"] for row in accepted_rows], np.nanmedian),
        "global_agreement_with_projection_median": stat(accepted_agreement, np.nanmedian),
        "global_agreement_with_projection_p95": stat(accepted_agreement, lambda values: np.nanpercentile(values, 95)),
        "global_wave_residual_ratio_median": stat(accepted_wave_ratio, np.nanmedian),
        "global_amp_residual_ratio_median": stat(accepted_amp_ratio, np.nanmedian),
        "global_valid_fraction_median": stat(accepted_valid_fraction, np.nanmedian),
        "global_r_proj_reference_median": stat(accepted_r_proj, np.nanmedian),
        "global_ratio_series_available_fraction": float(np.mean(np.isfinite(result["ratio_series"]))),
        "global_ratio_ready_recommended": ratio_ready_recommended,
        "global_sample_ready_fraction": float(np.mean(np.isfinite(result["scaled_ir_series"]))),
        "stage5_reference": {
            "r_proj_median": projection_metrics.get("recommended", {}).get("r_proj_median"),
            "r_proj_cv": projection_metrics.get("recommended", {}).get("r_proj_cv"),
            "valid_projection_fraction": projection_metrics.get("recommended", {}).get("valid_projection_fraction"),
        },
    }


def save_features(path, result):
    np.savez(
        path,
        time_seconds=result["time_seconds"],
        red_clean_heart=result["red_heart"],
        ir_clean_heart=result["ir_heart"],
        green_clean_heart=result["green_heart"],
        ratio_series=result["ratio_series"],
        confidence_series=result["confidence_series"],
        scaled_ir_series=result["scaled_ir_series"],
        residual_series=result["residual_series"],
        ratio_scaled_red_series=result["ratio_scaled_red_series"],
        window_centers=result["window_centers"],
        accepted_mask=result["accepted_mask"],
        r_proj_reference=result["r_proj_reference"],
    )


def plot_dashboard(path, result, stage5_rows):
    time_seconds = result["time_seconds"]
    start = PLOT_START_SECONDS
    end = PLOT_START_SECONDS + PLOT_DURATION_SECONDS
    mask = (time_seconds >= start) & (time_seconds <= end)

    window_centers = result["window_centers"]
    ratio_series = result["ratio_series"]
    confidence_series = result["confidence_series"]
    accepted_mask = result["accepted_mask"]
    r_proj_reference = result["r_proj_reference"]
    window_confidence = np.asarray([row["confidence"] for row in result["window_rows"]], dtype=float)

    fig, axes = plt.subplots(5, 1, figsize=(16, 14), sharex=False)
    fig.suptitle("Ratio sweep and R-ready waveform dashboard", fontsize=16)

    axes[0].plot(time_seconds[mask], robust_z(result["red_heart"][mask]), color=CHANNEL_COLORS["red"], linewidth=1.0, label="red")
    axes[0].plot(time_seconds[mask], robust_z(result["ir_heart"][mask]), color=CHANNEL_COLORS["ir"], linewidth=1.0, label="ir")
    axes[0].plot(time_seconds[mask], robust_z(result["green_heart"][mask]), color=CHANNEL_COLORS["green"], linewidth=1.0, label="green")
    axes[0].set_title("Cleaned heart-band PPG after stage 5")
    axes[0].set_ylabel("z-score")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend(loc="upper right")

    representative_idx = int(np.nanargmax(window_confidence)) if np.any(np.isfinite(window_confidence)) else 0
    rep_center = window_centers[representative_idx]
    rep_row = stage5_rows[representative_idx]
    rep_mask = (time_seconds >= rep_row["window_start_seconds"]) & (time_seconds < rep_row["window_end_seconds"])
    axes[1].plot(time_seconds[rep_mask], robust_z(result["red_heart"][rep_mask]), color=CHANNEL_COLORS["red"], linewidth=1.0, label="red")
    axes[1].plot(
        time_seconds[rep_mask],
        robust_z(result["scaled_ir_series"][rep_mask]),
        color=CHANNEL_COLORS["ir"],
        linewidth=1.0,
        label="r*(ir)",
    )
    axes[1].plot(
        time_seconds[rep_mask],
        robust_z(result["residual_series"][rep_mask]),
        color="tab:purple",
        linewidth=1.0,
        label="red - r*ir",
    )
    axes[1].set_title(
        f"Representative window overlay: center={rep_center:.2f}s, r*={result['window_rows'][representative_idx]['r_star']:.3f}"
    )
    axes[1].set_ylabel("z-score")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend(loc="upper right")

    curve_candidates = RATIO_CANDIDATES
    curve_rows = [row for row in result["window_rows"] if row["accepted"]]
    if curve_rows:
        curve_row = max(curve_rows, key=lambda row: row["confidence"])
    else:
        curve_row = max(result["window_rows"], key=lambda row: row["confidence"])
    curve_index = next(
        index for index, row in enumerate(result["window_rows"]) if row["window_center_seconds"] == curve_row["window_center_seconds"]
    )
    curve_mask = (window_centers >= curve_row["window_center_seconds"] - 0.01) & (
        window_centers <= curve_row["window_center_seconds"] + 0.01
    )
    curve_data = [row for row in result["curve_rows"] if row["window_index"] == curve_index]
    curve_data = sorted(curve_data, key=lambda row: row["candidate_ratio"])
    axes[2].plot(
        [row["candidate_ratio"] for row in curve_data],
        [row["combined_score"] for row in curve_data],
        color="black",
        linewidth=1.2,
        label="combined score",
    )
    axes[2].plot(
        [row["candidate_ratio"] for row in curve_data],
        [row["wave_residual_norm"] for row in curve_data],
        color=CHANNEL_COLORS["red"],
        alpha=0.8,
        linewidth=1.0,
        label="wave residual norm",
    )
    axes[2].plot(
        [row["candidate_ratio"] for row in curve_data],
        [row["amp_residual_norm"] for row in curve_data],
        color=CHANNEL_COLORS["ir"],
        alpha=0.8,
        linewidth=1.0,
        label="amp residual norm",
    )
    axes[2].axvline(curve_row["r_star"], color="tab:green", linestyle="--", linewidth=1.0, label="r*")
    axes[2].axvline(curve_row["r_proj_median"], color="tab:gray", linestyle=":", linewidth=1.0, label="stage5 r_proj")
    axes[2].set_title("Representative ratio sweep curve")
    axes[2].set_xlabel("ratio candidate")
    axes[2].set_ylabel("score / norm")
    axes[2].grid(True, alpha=0.25)
    axes[2].legend(loc="upper right")

    axes[3].plot(window_centers, r_proj_reference, color="tab:gray", linewidth=1.0, label="stage5 r_proj median")
    axes[3].plot(window_centers, [row["r_star"] for row in result["window_rows"]], color="tab:blue", linewidth=1.1, label="ratio sweep r*")
    ax3 = axes[3].twinx()
    ax3.plot(window_centers, window_confidence, color="tab:purple", linewidth=1.0, alpha=0.8, label="confidence")
    axes[3].set_ylabel("R")
    ax3.set_ylabel("confidence")
    axes[3].set_title("Window-level R and confidence timeline")
    axes[3].grid(True, alpha=0.25)
    lines1, labels1 = axes[3].get_legend_handles_labels()
    lines2, labels2 = ax3.get_legend_handles_labels()
    axes[3].legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    accepted_bar = np.zeros_like(time_seconds, dtype=float)
    for row in result["window_rows"]:
        if not row["accepted"]:
            continue
        mask_row = (time_seconds >= row["window_start_seconds"]) & (time_seconds < row["window_end_seconds"])
        accepted_bar[mask_row] = 1.0
    axes[4].fill_between(time_seconds[mask], 0, 1, where=accepted_bar[mask] > 0, color="tab:green", alpha=0.25, label="accepted")
    axes[4].set_title("Accepted ratio windows")
    axes[4].set_yticks([0, 1])
    axes[4].set_yticklabels(["", "accepted"])
    axes[4].set_xlabel("Time (s)")
    axes[4].grid(True, alpha=0.25)
    axes[4].legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=160)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


def plot_score_gallery(path, result, stage5_rows):
    window_rows = result["window_rows"]
    accepted = [row for row in window_rows if row["accepted"]]
    rejected = [row for row in window_rows if not row["accepted"]]
    window_indexes_with_curve = {
        row["window_index"] for row in result["curve_rows"]
    }

    def has_curve(row):
        return next(
            (
                True
                for index, candidate in enumerate(window_rows)
                if candidate["window_center_seconds"] == row["window_center_seconds"]
                and index in window_indexes_with_curve
            ),
            False,
        )

    curve_ready = [row for row in window_rows if has_curve(row)]
    if accepted:
        best = max(accepted, key=lambda row: row["confidence"])
        accepted_curve_ready = [row for row in accepted if has_curve(row)]
        if accepted_curve_ready:
            median_conf = np.median([r["confidence"] for r in accepted_curve_ready])
            mid = sorted(accepted_curve_ready, key=lambda row: abs(row["confidence"] - median_conf))[0]
        else:
            mid = best
        examples = [best, mid]
    else:
        examples = [max(window_rows, key=lambda row: row["confidence"])]
    rejected_curve_ready = [row for row in rejected if has_curve(row)]
    if rejected_curve_ready:
        examples.append(min(rejected_curve_ready, key=lambda row: row["confidence"]))
    elif curve_ready:
        examples.append(min(curve_ready, key=lambda row: row["confidence"]))
    else:
        examples.append(min(window_rows, key=lambda row: row["confidence"]))

    fig, axes = plt.subplots(len(examples), 1, figsize=(16, 4.5 * len(examples)), sharex=False)
    if len(examples) == 1:
        axes = [axes]
    fig.suptitle("Ratio sweep score gallery", fontsize=16)

    for axis, example in zip(axes, examples):
        index = next(i for i, row in enumerate(window_rows) if row["window_center_seconds"] == example["window_center_seconds"])
        curve_data = [row for row in result["curve_rows"] if row["window_index"] == index]
        curve_data = sorted(curve_data, key=lambda row: row["candidate_ratio"])
        ratios = [row["candidate_ratio"] for row in curve_data]
        axis.plot(ratios, [row["combined_score"] for row in curve_data], color="black", linewidth=1.2, label="combined score")
        axis.plot(ratios, [row["wave_residual_norm"] for row in curve_data], color=CHANNEL_COLORS["red"], alpha=0.8, label="wave residual norm")
        axis.plot(ratios, [row["amp_residual_norm"] for row in curve_data], color=CHANNEL_COLORS["ir"], alpha=0.8, label="amp residual norm")
        axis.plot(ratios, [row["green_residual_corr"] for row in curve_data], color=CHANNEL_COLORS["green"], alpha=0.8, label="residual-green corr")
        axis.axvline(example["r_star"], color="tab:blue", linestyle="--", linewidth=1.0, label="r*")
        axis.axvline(example["r_proj_median"], color="tab:gray", linestyle=":", linewidth=1.0, label="stage5 r_proj")
        axis.set_title(
            f"Window center {example['window_center_seconds']:.2f}s | confidence={example['confidence']:.3f} | accepted={example['accepted']}"
        )
        axis.set_ylabel("score / norm")
        axis.grid(True, alpha=0.25)
        axis.legend(loc="upper right", ncol=2)

    axes[-1].set_xlabel("ratio candidate")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=160)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


def plot_psd_compare(path, result):
    from scipy import signal

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    fig.suptitle("Ratio sweep PSD compare", fontsize=16)
    sample_rate_hz = 50.0
    signals = {
        "red": result["red_heart"],
        "ir": result["ir_heart"],
        "green": result["green_heart"],
        "residual": result["residual_series"],
    }
    colors = {
        "red": CHANNEL_COLORS["red"],
        "ir": CHANNEL_COLORS["ir"],
        "green": CHANNEL_COLORS["green"],
        "residual": "tab:purple",
    }
    for axis, (label, values) in zip(axes, signals.items()):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        values = signal.detrend(values)
        nperseg = min(4096, len(values))
        frequencies, power = signal.welch(values, fs=sample_rate_hz, nperseg=nperseg, noverlap=nperseg // 2)
        axis.semilogy(frequencies, power, color=colors[label], linewidth=1.0)
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.25)
        axis.axvspan(0.15, 0.45, color="tab:orange", alpha=0.10)
        axis.axvspan(0.70, 1.80, color="tab:green", alpha=0.10)
    axes[-1].set_xlabel("Frequency (Hz)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=160)
    if SHOW_PLOT:
        plt.show()
    plt.close(fig)


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    cleaned = load_npz(CLEANED_INPUT_FILE)
    projection = load_npz(PROJECTION_FEATURES_FILE)
    projection_metrics = load_json(PROJECTION_METRICS_FILE)
    stage5_rows = load_window_rows(WINDOW_R_CSV_FILE)

    result = compute_ratio_sweep(cleaned, projection, projection_metrics, stage5_rows)
    summary = compute_global_metrics(result, projection_metrics, stage5_rows)

    metrics = {
        "config": {
            "cleaned_input_file": CLEANED_INPUT_FILE,
            "projection_features_file": PROJECTION_FEATURES_FILE,
            "projection_metrics_file": PROJECTION_METRICS_FILE,
            "window_r_csv_file": WINDOW_R_CSV_FILE,
            "ratio_candidates": [float(v) for v in RATIO_CANDIDATES],
            "window_seconds": WINDOW_SECONDS,
            "step_seconds": STEP_SECONDS,
            "min_valid_beats": MIN_VALID_BEATS,
            "min_valid_fraction": MIN_VALID_FRACTION,
            "min_confidence": MIN_CONFIDENCE,
            "max_agreement_delta": MAX_AGREEMENT_DELTA,
            "max_edge_margin": MAX_EDGE_MARGIN,
            "min_wave_reduction_ratio": MIN_WAVE_REDUCTION_RATIO,
            "min_amp_reduction_ratio": MIN_AMP_REDUCTION_RATIO,
        },
        "summary": summary,
    }
    metrics_path = output_dir / METRICS_JSON_FILE
    with metrics_path.open("w", encoding="utf-8") as file_obj:
        json.dump(serializable(metrics), file_obj, indent=2, ensure_ascii=False)

    window_csv_path = output_dir / WINDOW_METRICS_CSV_FILE
    curve_csv_path = output_dir / CURVE_CSV_FILE
    write_csv(window_csv_path, result["window_rows"])
    write_csv(curve_csv_path, result["curve_rows"])

    features_path = output_dir / FEATURES_NPZ_FILE
    save_features(features_path, result)

    ready_ppg_path = output_dir / READY_PPG_FILE
    np.savez(
        ready_ppg_path,
        sample_rate_hz=cleaned["sample_rate_hz"],
        time_seconds=cleaned["time_seconds"],
        red_clean_heart=result["red_heart"],
        ir_clean_heart=result["ir_heart"],
        green_clean_heart=result["green_heart"],
        ratio_series=result["ratio_series"],
        confidence_series=result["confidence_series"],
        scaled_ir_series=result["scaled_ir_series"],
        residual_series=result["residual_series"],
        ratio_scaled_red_series=result["ratio_scaled_red_series"],
    )

    dashboard_path = output_dir / DASHBOARD_PLOT_FILE
    score_gallery_path = output_dir / SCORE_GALLERY_PLOT_FILE
    psd_path = output_dir / PSD_PLOT_FILE
    plot_dashboard(dashboard_path, result, stage5_rows)
    plot_score_gallery(score_gallery_path, result, stage5_rows)
    plot_psd_compare(psd_path, result)

    accepted_rows = [row for row in result["window_rows"] if row["accepted"]]
    print("=== Ratio sweep summary ===")
    print(
        f"accepted_windows: {summary['accepted_window_count']}/{summary['window_count']} "
        f"({summary['accepted_window_fraction']:.3f})"
    )
    print(
        f"r_star median: {summary['global_r_star_median']:.3f}; "
        f"CV: {summary['global_r_star_cv']:.3f}; "
        f"MAD: {summary['global_r_star_mad']:.3f}"
    )
    print(
        f"confidence median: {summary['global_confidence_median']:.3f}; "
        f"agreement median: {summary['global_agreement_with_projection_median']:.3f}; "
        f"wave ratio median: {summary['global_wave_residual_ratio_median']:.3f}; "
        f"amp ratio median: {summary['global_amp_residual_ratio_median']:.3f}"
    )
    print(f"ratio_ready_recommended: {summary['global_ratio_ready_recommended']}")
    print(f"metrics_json: {metrics_path.resolve()}")
    print(f"window_csv: {window_csv_path.resolve()}")
    print(f"curve_csv: {curve_csv_path.resolve()}")
    print(f"features_npz: {features_path.resolve()}")
    print(f"ready_ppg_npz: {ready_ppg_path.resolve()}")
    print(f"dashboard_plot: {dashboard_path.resolve()}")
    print(f"score_gallery_plot: {score_gallery_path.resolve()}")
    print(f"psd_plot: {psd_path.resolve()}")


if __name__ == "__main__":
    main()
