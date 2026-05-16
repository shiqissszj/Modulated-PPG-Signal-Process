"""Suppress common slow PPG modulation and compare waveform/R-proxy quality metrics."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal


PREPROCESSED_INPUT_FILE = "preprocess_outputs/preprocessed_ppg.npz"
OUTPUT_DIR = "slow_modulation_outputs"
METRICS_JSON_FILE = "slow_modulation_metrics.json"
R_PROXY_CSV_FILE = "r_proxy_window_metrics.csv"
RECOMMENDED_NPZ_FILE = "recommended_cleaned_ppg.npz"
ALL_METHODS_NPZ_FILE = "all_slow_suppression_methods.npz"
SUMMARY_PLOT_FILE = "slow_modulation_method_summary.png"
RECOMMENDED_DASHBOARD_FILE = "recommended_slow_suppression_dashboard.png"
ALIGNED_AC_COMPARISON_FILE = "aligned_ac_before_after.png"
SHOW_PLOT = False

SLOW_MODULATION_BAND = (0.15, 0.45)
HEART_BAND = (0.70, 1.80)
PSD_MAX_HZ = 2.2
WELCH_NPERSEG = 4096
WINDOW_SECONDS = 30.0
STEP_SECONDS = 10.0
DASHBOARD_START_SECONDS = 200.0
DASHBOARD_DURATION_SECONDS = 85.0
MAX_LAG_SECONDS = 0.50

PARTIAL_SLOW_SUBTRACTION_STRENGTH = 0.75
COMMON_MODE_SUBTRACTION_STRENGTH = 0.95

CHANNELS = [
    ("red", "tab:blue"),
    ("ir", "tab:orange"),
    ("green", "tab:green"),
]

METHOD_LABELS = {
    "input_ac": "input AC",
    "partial_slow_subtraction": "partial slow subtraction",
    "bandstop_full": "full bandstop",
    "common_mode_removal": "common-mode removal",
}


def robust_zscore(values):
    values = np.asarray(values, dtype=float)
    centered = values - np.median(values)
    scale = np.std(centered)
    if scale <= 0:
        return centered
    return centered / scale


def scale_with_reference(values, reference):
    values = np.asarray(values, dtype=float)
    reference = np.asarray(reference, dtype=float)
    scale = np.std(reference - np.median(reference))
    if scale <= 0:
        return values - np.median(values)
    return (values - np.median(values)) / scale


def rms(values):
    return float(np.sqrt(np.mean(np.asarray(values, dtype=float) ** 2)))


def mad(values):
    values = np.asarray(values, dtype=float)
    return float(np.median(np.abs(values - np.median(values))))


def bandpass(values, sample_rate_hz, band):
    nyquist = sample_rate_hz / 2.0
    sos = signal.butter(
        3,
        [band[0] / nyquist, band[1] / nyquist],
        btype="bandpass",
        output="sos",
    )
    return signal.sosfiltfilt(sos, values.astype(float) - np.median(values.astype(float)))


def bandstop(values, sample_rate_hz, band):
    nyquist = sample_rate_hz / 2.0
    sos = signal.butter(
        3,
        [band[0] / nyquist, band[1] / nyquist],
        btype="bandstop",
        output="sos",
    )
    return signal.sosfiltfilt(sos, values.astype(float))


def welch_psd(values, sample_rate_hz):
    values = signal.detrend(values.astype(float))
    nperseg = min(WELCH_NPERSEG, len(values))
    return signal.welch(values, fs=sample_rate_hz, nperseg=nperseg, noverlap=nperseg // 2)


def band_power(frequencies, power, band):
    mask = (frequencies >= band[0]) & (frequencies <= band[1])
    if not np.any(mask):
        return np.nan
    return float(np.trapz(power[mask], frequencies[mask]))


def peak_in_band(frequencies, power, band):
    mask = (frequencies >= band[0]) & (frequencies <= band[1])
    if not np.any(mask):
        return np.nan, np.nan
    band_frequencies = frequencies[mask]
    band_power_values = power[mask]
    peak_index = int(np.argmax(band_power_values))
    return float(band_frequencies[peak_index]), float(band_power_values[peak_index])


def peak_prominence_db(frequencies, power, band, peak_hz, peak_power):
    mask = (frequencies >= band[0]) & (frequencies <= band[1])
    if not np.any(mask) or not np.isfinite(peak_hz) or not np.isfinite(peak_power):
        return np.nan
    background_mask = mask & ((frequencies < peak_hz - 0.10) | (frequencies > peak_hz + 0.10))
    if not np.any(background_mask):
        background_mask = mask
    background = float(np.median(power[background_mask]))
    return float(10.0 * np.log10((peak_power + 1e-12) / (background + 1e-12)))


def frequency_metrics(values, sample_rate_hz):
    slow_signal = bandpass(values, sample_rate_hz, SLOW_MODULATION_BAND)
    heart_signal = bandpass(values, sample_rate_hz, HEART_BAND)
    slow_power = float(np.mean(slow_signal**2))
    heart_power = float(np.mean(heart_signal**2))

    frequencies, power = welch_psd(robust_zscore(values), sample_rate_hz)
    slow_peak_hz, slow_peak_power = peak_in_band(frequencies, power, SLOW_MODULATION_BAND)
    heart_peak_hz, heart_peak_power = peak_in_band(frequencies, power, HEART_BAND)
    return {
        "slow_peak_hz": slow_peak_hz,
        "slow_peak_period_seconds": 1.0 / slow_peak_hz if slow_peak_hz > 0 else np.nan,
        "heart_peak_hz": heart_peak_hz,
        "estimated_hr_bpm": heart_peak_hz * 60.0 if np.isfinite(heart_peak_hz) else np.nan,
        "slow_power": slow_power,
        "heart_power": heart_power,
        "slow_band_rms": rms(slow_signal),
        "heart_band_rms": rms(heart_signal),
        "slow_to_heart_power_ratio": slow_power / (heart_power + 1e-12),
        "heart_peak_prominence_db": peak_prominence_db(
            frequencies,
            power,
            HEART_BAND,
            heart_peak_hz,
            heart_peak_power,
        ),
        "frequencies": frequencies,
        "power": power,
    }


def serializable_metrics(metrics):
    clean = {}
    for key, value in metrics.items():
        if key in {"frequencies", "power"}:
            continue
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            value = None
        clean[key] = value
    return clean


def matrix_to_dict(matrix):
    labels = [label for label, _ in CHANNELS]
    return {
        row_label: {
            col_label: float(matrix[row_index, col_index])
            for col_index, col_label in enumerate(labels)
        }
        for row_index, row_label in enumerate(labels)
    }


def load_preprocessed(path):
    data = np.load(path)
    return {key: data[key] for key in data.files}


def input_ac_signals(preprocessed):
    return {label: preprocessed[f"{label}_ac"].astype(float) for label, _ in CHANNELS}


def make_suppression_methods(ac_signals, sample_rate_hz):
    methods = {"input_ac": ac_signals}

    partial = {}
    for label, values in ac_signals.items():
        slow = bandpass(values, sample_rate_hz, SLOW_MODULATION_BAND)
        partial[label] = values - PARTIAL_SLOW_SUBTRACTION_STRENGTH * slow
    methods["partial_slow_subtraction"] = partial

    methods["bandstop_full"] = {
        label: bandstop(values, sample_rate_hz, SLOW_MODULATION_BAND)
        for label, values in ac_signals.items()
    }

    slow_stack = []
    for label, values in ac_signals.items():
        slow_stack.append(robust_zscore(bandpass(values, sample_rate_hz, SLOW_MODULATION_BAND)))
    common_mode = np.mean(np.vstack(slow_stack), axis=0)

    common_removed = {}
    denominator = float(np.dot(common_mode, common_mode)) + 1e-12
    for label, values in ac_signals.items():
        slow = bandpass(values, sample_rate_hz, SLOW_MODULATION_BAND)
        alpha = float(np.dot(slow, common_mode) / denominator)
        common_removed[label] = values - COMMON_MODE_SUBTRACTION_STRENGTH * alpha * common_mode
    methods["common_mode_removal"] = common_removed

    return methods


def channel_band_signals(method_signals, sample_rate_hz):
    return {
        label: {
            "slow": bandpass(values, sample_rate_hz, SLOW_MODULATION_BAND),
            "heart": bandpass(values, sample_rate_hz, HEART_BAND),
        }
        for label, values in method_signals.items()
    }


def red_ir_heart_lag_ms(red_heart, ir_heart, sample_rate_hz):
    max_lag = int(round(MAX_LAG_SECONDS * sample_rate_hz))
    red_centered = red_heart - np.mean(red_heart)
    ir_centered = ir_heart - np.mean(ir_heart)
    corr = signal.correlate(red_centered, ir_centered, mode="full")
    lags = signal.correlation_lags(len(red_centered), len(ir_centered), mode="full")
    mask = np.abs(lags) <= max_lag
    best_lag = int(lags[mask][np.argmax(corr[mask])])
    return float(best_lag / sample_rate_hz * 1000.0)


def r_proxy_windows(method_signals, sample_rate_hz):
    total_samples = len(next(iter(method_signals.values())))
    window_size = int(round(WINDOW_SECONDS * sample_rate_hz))
    step_size = int(round(STEP_SECONDS * sample_rate_hz))
    rows = []
    if window_size <= 0 or step_size <= 0:
        return rows

    red_heart_full = bandpass(method_signals["red"], sample_rate_hz, HEART_BAND)
    ir_heart_full = bandpass(method_signals["ir"], sample_rate_hz, HEART_BAND)
    red_slow_full = bandpass(method_signals["red"], sample_rate_hz, SLOW_MODULATION_BAND)
    ir_slow_full = bandpass(method_signals["ir"], sample_rate_hz, SLOW_MODULATION_BAND)

    for start in range(0, max(total_samples - window_size + 1, 1), step_size):
        end = min(start + window_size, total_samples)
        if end - start < max(8, window_size // 2):
            continue
        red_rms = rms(red_heart_full[start:end])
        ir_rms = rms(ir_heart_full[start:end])
        r_value = red_rms / (ir_rms + 1e-12)
        slow_strength = 0.5 * (rms(red_slow_full[start:end]) + rms(ir_slow_full[start:end]))
        rows.append(
            {
                "window_start_seconds": start / sample_rate_hz,
                "window_end_seconds": end / sample_rate_hz,
                "window_center_seconds": (start + end) / (2.0 * sample_rate_hz),
                "r_heart_rms": r_value,
                "red_heart_rms": red_rms,
                "ir_heart_rms": ir_rms,
                "red_ir_slow_strength": slow_strength,
            }
        )
    return rows


def r_proxy_summary(rows):
    if not rows:
        return {
            "r_heart_rms_mean": np.nan,
            "r_heart_rms_std": np.nan,
            "r_heart_rms_cv": np.nan,
            "r_heart_rms_mad": np.nan,
            "r_slow_coupling": np.nan,
        }
    r_values = np.array([row["r_heart_rms"] for row in rows], dtype=float)
    slow_values = np.array([row["red_ir_slow_strength"] for row in rows], dtype=float)
    if len(r_values) > 1 and np.std(r_values) > 0 and np.std(slow_values) > 0:
        coupling = float(np.corrcoef(r_values, slow_values)[0, 1])
    else:
        coupling = np.nan
    return {
        "r_heart_rms_mean": float(np.mean(r_values)),
        "r_heart_rms_std": float(np.std(r_values)),
        "r_heart_rms_cv": float(np.std(r_values) / (np.mean(r_values) + 1e-12)),
        "r_heart_rms_mad": mad(r_values),
        "r_slow_coupling": coupling,
    }


def compute_method_metrics(methods, sample_rate_hz):
    metrics = {}
    baseline_channel_metrics = {}
    baseline_bands = channel_band_signals(methods["input_ac"], sample_rate_hz)
    for label, values in methods["input_ac"].items():
        baseline_channel_metrics[label] = frequency_metrics(values, sample_rate_hz)

    for method_name, method_signals in methods.items():
        method_bands = channel_band_signals(method_signals, sample_rate_hz)
        channel_metrics = {}
        for label, values in method_signals.items():
            current = frequency_metrics(values, sample_rate_hz)
            baseline = baseline_channel_metrics[label]
            channel_metrics[label] = {
                **serializable_metrics(current),
                "residual_slow_fraction": current["slow_power"] / (baseline["slow_power"] + 1e-12),
                "heart_power_retention": current["heart_power"] / (baseline["heart_power"] + 1e-12),
                "heart_peak_shift_bpm": (
                    current["heart_peak_hz"] - baseline["heart_peak_hz"]
                )
                * 60.0,
            }

        slow_stack = np.vstack([method_bands[label]["slow"] for label, _ in CHANNELS])
        heart_stack = np.vstack([method_bands[label]["heart"] for label, _ in CHANNELS])
        window_rows = r_proxy_windows(method_signals, sample_rate_hz)
        r_summary = r_proxy_summary(window_rows)
        red_ir_corr = float(np.corrcoef(method_bands["red"]["heart"], method_bands["ir"]["heart"])[0, 1])
        red_ir_lag = red_ir_heart_lag_ms(
            method_bands["red"]["heart"],
            method_bands["ir"]["heart"],
            sample_rate_hz,
        )

        metrics[method_name] = {
            "channels": channel_metrics,
            "slow_band_corr": matrix_to_dict(np.corrcoef(slow_stack)),
            "heart_band_corr": matrix_to_dict(np.corrcoef(heart_stack)),
            "r_proxy": r_summary,
            "red_ir_heart_corr": red_ir_corr,
            "red_ir_heart_lag_ms": red_ir_lag,
            "_plot": {
                label: frequency_metrics(values, sample_rate_hz)
                for label, values in method_signals.items()
            },
            "_bands": method_bands,
            "_window_rows": window_rows,
        }

    baseline_r_cv = metrics["input_ac"]["r_proxy"]["r_heart_rms_cv"]
    for method_name, method_metrics in metrics.items():
        method_metrics["method_score"] = method_score(method_metrics, metrics["input_ac"], baseline_r_cv)
    return metrics


def method_score(method_metrics, baseline_metrics, baseline_r_cv):
    if method_metrics is baseline_metrics:
        return 0.0
    target_labels = ["red", "ir"]
    slow_reduction_values = []
    heart_retention_values = []
    for label in target_labels:
        channel = method_metrics["channels"][label]
        slow_reduction_values.append(1.0 - channel["residual_slow_fraction"])
        heart_retention_values.append(min(channel["heart_power_retention"], 1.0))

    green_retention = min(method_metrics["channels"]["green"]["heart_power_retention"], 1.0)
    method_r_cv = method_metrics["r_proxy"]["r_heart_rms_cv"]
    if np.isfinite(baseline_r_cv) and baseline_r_cv > 0 and np.isfinite(method_r_cv):
        r_cv_improvement = 1.0 - method_r_cv / baseline_r_cv
    else:
        r_cv_improvement = 0.0

    slow_score = float(np.clip(np.mean(slow_reduction_values), 0.0, 1.0))
    heart_score = float(np.clip(np.mean(heart_retention_values), 0.0, 1.0))
    green_score = float(np.clip(green_retention, 0.0, 1.0))
    r_score = float(np.clip(r_cv_improvement, -1.0, 1.0))
    return float(100.0 * (0.45 * slow_score + 0.25 * heart_score + 0.15 * green_score + 0.15 * r_score))


def choose_recommended_method(metrics):
    candidates = [name for name in metrics.keys() if name != "input_ac"]
    return max(candidates, key=lambda name: metrics[name]["method_score"])


def public_metrics(metrics, recommended_method):
    public = {
        "config": {
            "preprocessed_input_file": PREPROCESSED_INPUT_FILE,
            "slow_modulation_band_hz": list(SLOW_MODULATION_BAND),
            "heart_band_hz": list(HEART_BAND),
            "window_seconds": WINDOW_SECONDS,
            "step_seconds": STEP_SECONDS,
            "partial_slow_subtraction_strength": PARTIAL_SLOW_SUBTRACTION_STRENGTH,
            "common_mode_subtraction_strength": COMMON_MODE_SUBTRACTION_STRENGTH,
        },
        "recommended_method": recommended_method,
        "methods": {},
    }
    for method_name, method_metrics in metrics.items():
        public["methods"][method_name] = {
            "label": METHOD_LABELS.get(method_name, method_name),
            "method_score": method_metrics["method_score"],
            "channels": method_metrics["channels"],
            "slow_band_corr": method_metrics["slow_band_corr"],
            "heart_band_corr": method_metrics["heart_band_corr"],
            "r_proxy": method_metrics["r_proxy"],
            "red_ir_heart_corr": method_metrics["red_ir_heart_corr"],
            "red_ir_heart_lag_ms": method_metrics["red_ir_heart_lag_ms"],
        }
    return public


def write_metrics_json(metrics, recommended_method, output_path):
    with output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(public_metrics(metrics, recommended_method), file_obj, ensure_ascii=False, indent=2)


def write_r_proxy_csv(metrics, output_path):
    fieldnames = [
        "method",
        "window_start_seconds",
        "window_end_seconds",
        "window_center_seconds",
        "r_heart_rms",
        "red_heart_rms",
        "ir_heart_rms",
        "red_ir_slow_strength",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fieldnames)
        writer.writeheader()
        for method_name, method_metrics in metrics.items():
            for row in method_metrics["_window_rows"]:
                writer.writerow({"method": method_name, **row})


def write_method_npz(preprocessed, methods, recommended_method, output_dir):
    common = {
        "sample_rate_hz": preprocessed["sample_rate_hz"],
        "time_seconds": preprocessed["time_seconds"],
        "sample_index": preprocessed["sample_index"],
        "observed_mask": preprocessed["observed_mask"],
    }
    recommended_payload = {**common}
    for label, values in methods[recommended_method].items():
        recommended_payload[f"{label}_clean_ac"] = values
        recommended_payload[f"{label}_clean_slow"] = bandpass(values, preprocessed["sample_rate_hz"], SLOW_MODULATION_BAND)
        recommended_payload[f"{label}_clean_heart"] = bandpass(values, preprocessed["sample_rate_hz"], HEART_BAND)
    np.savez_compressed(output_dir / RECOMMENDED_NPZ_FILE, **recommended_payload)

    all_payload = {**common}
    for method_name, method_signals in methods.items():
        for label, values in method_signals.items():
            all_payload[f"{method_name}_{label}_ac"] = values
    np.savez_compressed(output_dir / ALL_METHODS_NPZ_FILE, **all_payload)


def plot_method_summary(metrics, output_path):
    method_names = list(metrics.keys())
    candidate_names = [name for name in method_names if name != "input_ac"]
    labels = [METHOD_LABELS.get(name, name) for name in method_names]
    x = np.arange(len(method_names))
    width = 0.24

    fig, axes = plt.subplots(nrows=3, ncols=1, figsize=(14, 12))
    fig.suptitle("Slow modulation suppression method summary", fontsize=15, y=0.995)

    for offset, (channel, color) in zip([-width, 0.0, width], CHANNELS):
        ratios = [metrics[name]["channels"][channel]["slow_to_heart_power_ratio"] for name in method_names]
        axes[0].bar(x + offset, ratios, width=width, label=channel, color=color, alpha=0.86)
    axes[0].set_title("Lower is better: slow/heart power ratio")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=12, ha="right")
    axes[0].set_ylabel("Power ratio")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(loc="upper right", ncols=3)

    for offset, (channel, color) in zip([-width, 0.0, width], CHANNELS):
        retentions = [metrics[name]["channels"][channel]["heart_power_retention"] for name in method_names]
        axes[1].bar(x + offset, retentions, width=width, label=channel, color=color, alpha=0.86)
    axes[1].axhline(0.90, color="black", linestyle="--", linewidth=0.9, alpha=0.7, label="0.90 retention")
    axes[1].set_title("Protect the heart band: heart-power retention")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=12, ha="right")
    axes[1].set_ylabel("Retention vs input AC")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(loc="upper right", ncols=4)

    scores = [metrics[name]["method_score"] for name in method_names]
    r_cvs = [metrics[name]["r_proxy"]["r_heart_rms_cv"] for name in method_names]
    score_colors = ["0.70" if name == "input_ac" else "tab:purple" for name in method_names]
    axes[2].bar(x - width / 2, scores, width=width, color=score_colors, alpha=0.82, label="method score")
    axes_r = axes[2].twinx()
    axes_r.plot(x + width / 2, r_cvs, marker="o", color="tab:red", linewidth=1.8, label="R proxy CV")
    axes[2].set_title("Composite score and R-proxy variability")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=12, ha="right")
    axes[2].set_ylabel("Method score")
    axes_r.set_ylabel("R proxy CV")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(loc="upper left")
    axes_r.legend(loc="upper right")

    if candidate_names:
        best = max(candidate_names, key=lambda name: metrics[name]["method_score"])
        best_index = method_names.index(best)
        for axis in axes:
            axis.axvspan(best_index - 0.5, best_index + 0.5, color="tab:green", alpha=0.08)

    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def plot_recommended_dashboard(preprocessed, methods, metrics, recommended_method, output_path):
    sample_rate_hz = float(preprocessed["sample_rate_hz"])
    time_seconds = preprocessed["time_seconds"]
    start_seconds = DASHBOARD_START_SECONDS
    end_seconds = start_seconds + DASHBOARD_DURATION_SECONDS
    mask = (time_seconds >= start_seconds) & (time_seconds <= end_seconds)
    if np.sum(mask) < sample_rate_hz * 5:
        mask = np.ones_like(time_seconds, dtype=bool)
        start_seconds = float(time_seconds[0])
        end_seconds = float(time_seconds[-1])

    before = methods["input_ac"]
    after = methods[recommended_method]
    before_bands = metrics["input_ac"]["_bands"]
    after_bands = metrics[recommended_method]["_bands"]

    fig, axes = plt.subplots(nrows=6, ncols=1, figsize=(15, 19))
    method_label = METHOD_LABELS.get(recommended_method, recommended_method)
    fig.suptitle(f"Recommended slow modulation suppression: {method_label}", fontsize=16, y=0.995)

    for label, color in CHANNELS:
        axes[0].plot(time_seconds[mask], robust_zscore(before[label][mask]), label=label, color=color, linewidth=0.9)
    axes[0].set_title(f"Before: input AC ({start_seconds:.1f}-{end_seconds:.1f}s)")
    axes[0].set_ylabel("z-score")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    for label, color in CHANNELS:
        axes[1].plot(time_seconds[mask], robust_zscore(after[label][mask]), label=label, color=color, linewidth=0.9)
    axes[1].set_title("After: cleaned AC")
    axes[1].set_ylabel("z-score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    for label, color in CHANNELS:
        before_slow = before_bands[label]["slow"][mask]
        after_slow = after_bands[label]["slow"][mask]
        axes[2].plot(
            time_seconds[mask],
            scale_with_reference(before_slow, before_slow),
            label=f"{label} before",
            color=color,
            linewidth=0.9,
            alpha=0.45,
        )
        axes[2].plot(
            time_seconds[mask],
            scale_with_reference(after_slow, before_slow),
            label=f"{label} after",
            color=color,
            linewidth=1.1,
        )
    axes[2].set_title("Slow band before/after: 0.15-0.45 Hz")
    axes[2].set_ylabel("z-score")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right", ncols=3)

    for label, color in CHANNELS:
        before_heart = before_bands[label]["heart"][mask]
        after_heart = after_bands[label]["heart"][mask]
        axes[3].plot(
            time_seconds[mask],
            scale_with_reference(before_heart, before_heart),
            label=f"{label} before",
            color=color,
            linewidth=0.9,
            alpha=0.35,
        )
        axes[3].plot(
            time_seconds[mask],
            scale_with_reference(after_heart, before_heart),
            label=f"{label} after",
            color=color,
            linewidth=1.0,
        )
    axes[3].set_title("Heart band before/after: 0.70-1.80 Hz")
    axes[3].set_ylabel("z-score")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="upper right", ncols=3)

    for label, color in CHANNELS:
        before_psd = metrics["input_ac"]["_plot"][label]
        after_psd = metrics[recommended_method]["_plot"][label]
        axes[4].semilogy(before_psd["frequencies"], before_psd["power"], color=color, alpha=0.32, linewidth=0.9)
        axes[4].semilogy(after_psd["frequencies"], after_psd["power"], label=label, color=color, linewidth=1.1)
    axes[4].axvspan(*SLOW_MODULATION_BAND, color="tab:orange", alpha=0.16, label="slow band")
    axes[4].axvspan(*HEART_BAND, color="tab:green", alpha=0.10, label="heart band")
    axes[4].set_xlim(0.05, PSD_MAX_HZ)
    axes[4].set_title("PSD before/after; faint lines are before, solid lines are after")
    axes[4].set_ylabel("PSD")
    axes[4].grid(True, alpha=0.3)
    axes[4].legend(loc="upper right", ncols=2)

    for method_name, linestyle, alpha in [
        ("input_ac", "--", 0.7),
        (recommended_method, "-", 1.0),
    ]:
        rows = metrics[method_name]["_window_rows"]
        centers = [row["window_center_seconds"] for row in rows]
        r_values = [row["r_heart_rms"] for row in rows]
        axes[5].plot(
            centers,
            r_values,
            linestyle=linestyle,
            alpha=alpha,
            linewidth=1.5,
            label=METHOD_LABELS.get(method_name, method_name),
        )
    axes[5].set_title("Window-level R proxy: RMS(red heart) / RMS(IR heart)")
    axes[5].set_xlabel("Time (s)")
    axes[5].set_ylabel("R proxy")
    axes[5].grid(True, alpha=0.3)
    axes[5].legend(loc="upper right")

    ratio_text = "\n".join(
        f"{label}: {metrics['input_ac']['channels'][label]['slow_to_heart_power_ratio']:.1f}x -> "
        f"{metrics[recommended_method]['channels'][label]['slow_to_heart_power_ratio']:.1f}x, "
        f"heart {metrics[recommended_method]['channels'][label]['heart_power_retention']:.2f}"
        for label, _ in CHANNELS
    )
    axes[4].text(
        0.99,
        0.05,
        ratio_text,
        ha="right",
        va="bottom",
        transform=axes[4].transAxes,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "0.75"},
    )

    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def plot_aligned_ac_comparison(preprocessed, methods, recommended_method, output_path):
    sample_rate_hz = float(preprocessed["sample_rate_hz"])
    time_seconds = preprocessed["time_seconds"]
    start_seconds = DASHBOARD_START_SECONDS
    end_seconds = start_seconds + DASHBOARD_DURATION_SECONDS
    mask = (time_seconds >= start_seconds) & (time_seconds <= end_seconds)
    if np.sum(mask) < sample_rate_hz * 5:
        mask = np.ones_like(time_seconds, dtype=bool)
        start_seconds = float(time_seconds[0])
        end_seconds = float(time_seconds[-1])

    before = methods["input_ac"]
    after = methods[recommended_method]
    method_label = METHOD_LABELS.get(recommended_method, recommended_method)

    fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(17, 7.2), sharex=True)
    fig.suptitle(
        f"Aligned AC before/after slow modulation suppression: {method_label}",
        fontsize=15,
        y=0.995,
    )

    for col_index, (label, color) in enumerate(CHANNELS):
        before_scaled = scale_with_reference(before[label][mask], before[label][mask])
        after_scaled = scale_with_reference(after[label][mask], before[label][mask])
        combined = np.concatenate([before_scaled, after_scaled])
        finite = combined[np.isfinite(combined)]
        if finite.size:
            limit = float(np.nanpercentile(np.abs(finite), 99.0))
            limit = max(1.0, min(limit * 1.15, 5.0))
        else:
            limit = 3.0

        axes[0, col_index].plot(
            time_seconds[mask],
            before_scaled,
            color=color,
            linewidth=0.9,
        )
        axes[0, col_index].set_title(f"Before {label} AC")
        axes[0, col_index].set_ylabel("z-score vs before")
        axes[0, col_index].set_ylim(-limit, limit)
        axes[0, col_index].grid(True, alpha=0.3)

        axes[1, col_index].plot(
            time_seconds[mask],
            after_scaled,
            color=color,
            linewidth=0.9,
        )
        axes[1, col_index].set_title(f"After {label} AC")
        axes[1, col_index].set_xlabel("Time (s)")
        axes[1, col_index].set_ylabel("z-score vs before")
        axes[1, col_index].set_ylim(-limit, limit)
        axes[1, col_index].grid(True, alpha=0.3)

    for axis in axes.ravel():
        axis.set_xlim(start_seconds, end_seconds)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def print_summary(metrics, recommended_method):
    print("=== Slow modulation suppression summary ===")
    print(f"recommended_method: {recommended_method} ({METHOD_LABELS.get(recommended_method, recommended_method)})")
    print()
    for method_name, method_metrics in metrics.items():
        print(f"[{method_name}] score={method_metrics['method_score']:.1f}")
        for label, _ in CHANNELS:
            channel = method_metrics["channels"][label]
            print(
                f"  {label:>5}: slow/heart={channel['slow_to_heart_power_ratio']:.2f}x, "
                f"residual_slow={channel['residual_slow_fraction']:.3f}, "
                f"heart_retention={channel['heart_power_retention']:.3f}, "
                f"heart_peak={channel['heart_peak_hz']:.3f} Hz"
            )
        r_proxy = method_metrics["r_proxy"]
        print(
            f"  R proxy: mean={r_proxy['r_heart_rms_mean']:.4f}, "
            f"cv={r_proxy['r_heart_rms_cv']:.4f}, "
            f"mad={r_proxy['r_heart_rms_mad']:.4f}, "
            f"slow_coupling={r_proxy['r_slow_coupling']:.3f}"
        )
        print(
            f"  red_ir_heart_corr={method_metrics['red_ir_heart_corr']:.3f}, "
            f"red_ir_heart_lag_ms={method_metrics['red_ir_heart_lag_ms']:.1f}"
        )
        print()


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    preprocessed = load_preprocessed(PREPROCESSED_INPUT_FILE)
    sample_rate_hz = float(preprocessed["sample_rate_hz"])
    ac_signals = input_ac_signals(preprocessed)
    methods = make_suppression_methods(ac_signals, sample_rate_hz)
    metrics = compute_method_metrics(methods, sample_rate_hz)
    recommended_method = choose_recommended_method(metrics)

    write_metrics_json(metrics, recommended_method, output_dir / METRICS_JSON_FILE)
    write_r_proxy_csv(metrics, output_dir / R_PROXY_CSV_FILE)
    write_method_npz(preprocessed, methods, recommended_method, output_dir)
    plot_method_summary(metrics, output_dir / SUMMARY_PLOT_FILE)
    plot_recommended_dashboard(preprocessed, methods, metrics, recommended_method, output_dir / RECOMMENDED_DASHBOARD_FILE)
    plot_aligned_ac_comparison(preprocessed, methods, recommended_method, output_dir / ALIGNED_AC_COMPARISON_FILE)

    print_summary(metrics, recommended_method)
    print(f"metrics_json: {(output_dir / METRICS_JSON_FILE).resolve()}")
    print(f"r_proxy_csv: {(output_dir / R_PROXY_CSV_FILE).resolve()}")
    print(f"recommended_npz: {(output_dir / RECOMMENDED_NPZ_FILE).resolve()}")
    print(f"all_methods_npz: {(output_dir / ALL_METHODS_NPZ_FILE).resolve()}")
    print(f"summary_plot: {(output_dir / SUMMARY_PLOT_FILE).resolve()}")
    print(f"dashboard_plot: {(output_dir / RECOMMENDED_DASHBOARD_FILE).resolve()}")
    print(f"aligned_ac_plot: {(output_dir / ALIGNED_AC_COMPARISON_FILE).resolve()}")


if __name__ == "__main__":
    main()
