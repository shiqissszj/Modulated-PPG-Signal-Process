"""Compute baseline PPG quality metrics and dashboard before any signal cleanup."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

import ppg_raw_analysis as raw


INPUT_FILE = "/Users/shiqissszj/Desktop/Sleepon/PPG_Modulated_Signal/Modulated Data/8min_data.txt"
OUTPUT_DIR = "baseline_outputs"
SUMMARY_JSON_FILE = "baseline_metrics_summary.json"
WINDOW_CSV_FILE = "baseline_window_metrics.csv"
DASHBOARD_FILE = "baseline_dashboard.png"
SHOW_PLOT = False

SLOW_MODULATION_BAND = (0.15, 0.45)
HEART_BAND = (0.70, 1.80)
WINDOW_SECONDS = 30.0
STEP_SECONDS = 10.0
DASHBOARD_START_SECONDS = 200.0
DASHBOARD_DURATION_SECONDS = 85.0
WELCH_NPERSEG = 4096

CHANNELS = [
    ("ppg_r", "red", "tab:blue"),
    ("ppg_ir", "ir", "tab:orange"),
    ("ppg_g", "green", "tab:green"),
]


def robust_zscore(values):
    values = np.asarray(values, dtype=float)
    centered = values - np.median(values)
    scale = np.std(centered)
    if scale <= 0:
        return centered
    return centered / scale


def bandpass(values, sample_rate_hz, band):
    nyquist = sample_rate_hz / 2.0
    sos = signal.butter(
        3,
        [band[0] / nyquist, band[1] / nyquist],
        btype="bandpass",
        output="sos",
    )
    return signal.sosfiltfilt(sos, values.astype(float) - np.median(values.astype(float)))


def welch_psd(values, sample_rate_hz, nperseg=WELCH_NPERSEG):
    values = signal.detrend(values.astype(float))
    actual_nperseg = min(nperseg, len(values))
    if actual_nperseg < 8:
        return np.array([]), np.array([])
    return signal.welch(
        values,
        fs=sample_rate_hz,
        nperseg=actual_nperseg,
        noverlap=actual_nperseg // 2,
    )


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


def channel_metrics(values, sample_rate_hz, nperseg=WELCH_NPERSEG):
    frequencies, power = welch_psd(robust_zscore(values), sample_rate_hz, nperseg=nperseg)
    if len(frequencies) == 0:
        return empty_channel_metrics()

    slow_peak_hz, slow_peak_power = peak_in_band(frequencies, power, SLOW_MODULATION_BAND)
    heart_peak_hz, heart_peak_power = peak_in_band(frequencies, power, HEART_BAND)
    slow_power = band_power(frequencies, power, SLOW_MODULATION_BAND)
    heart_power = band_power(frequencies, power, HEART_BAND)
    slow_to_heart = slow_power / (heart_power + 1e-12)
    heart_prominence_db = peak_prominence_db(
        frequencies,
        power,
        HEART_BAND,
        heart_peak_hz,
        heart_peak_power,
    )

    return {
        "slow_peak_hz": slow_peak_hz,
        "slow_peak_period_seconds": 1.0 / slow_peak_hz if slow_peak_hz > 0 else np.nan,
        "heart_peak_hz": heart_peak_hz,
        "estimated_hr_bpm": heart_peak_hz * 60.0 if np.isfinite(heart_peak_hz) else np.nan,
        "slow_power": slow_power,
        "heart_power": heart_power,
        "slow_to_heart_power_ratio": slow_to_heart,
        "heart_peak_prominence_db": heart_prominence_db,
        "quality_score": quality_score(slow_to_heart, heart_prominence_db),
        "frequencies": frequencies,
        "power": power,
    }


def empty_channel_metrics():
    return {
        "slow_peak_hz": np.nan,
        "slow_peak_period_seconds": np.nan,
        "heart_peak_hz": np.nan,
        "estimated_hr_bpm": np.nan,
        "slow_power": np.nan,
        "heart_power": np.nan,
        "slow_to_heart_power_ratio": np.nan,
        "heart_peak_prominence_db": np.nan,
        "quality_score": np.nan,
        "frequencies": np.array([]),
        "power": np.array([]),
    }


def quality_score(slow_to_heart_ratio, heart_prominence_db):
    if not np.isfinite(slow_to_heart_ratio) or not np.isfinite(heart_prominence_db):
        return np.nan
    prominence_score = np.clip((heart_prominence_db - 3.0) / 15.0, 0.0, 1.0)
    slow_penalty_score = 1.0 / (1.0 + slow_to_heart_ratio / 5.0)
    return float(100.0 * (0.70 * prominence_score + 0.30 * slow_penalty_score))


def finite_float(value):
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def serializable_metrics(metrics):
    return {
        key: finite_float(value)
        for key, value in metrics.items()
        if key not in {"frequencies", "power"}
    }


def band_correlation_matrix(parsed_data, sample_rate_hz, band):
    filtered = []
    for key, _, _ in CHANNELS:
        filtered.append(bandpass(parsed_data[key], sample_rate_hz, band))
    return np.corrcoef(np.vstack(filtered))


def compute_global_metrics(parsed_data, timing):
    sample_rate_hz = timing["sample_rate_hz"]
    global_metrics = {}
    for key, label, _ in CHANNELS:
        global_metrics[label] = channel_metrics(parsed_data[key], sample_rate_hz)

    return {
        "timing": {
            "sample_rate_hz": timing["sample_rate_hz"],
            "duration_seconds": timing["duration_seconds"],
            "count_based_sample_rate_hz": timing["count_based_sample_rate_hz"],
            "seq_based_sample_rate_hz": timing["seq_based_sample_rate_hz"],
            "log_median_interval_seconds": timing["log_median_interval_seconds"],
            "log_median_sample_rate_hz": timing["log_median_sample_rate_hz"],
            "bad_gap_count": timing["bad_gap_count"],
            "missing_sample_count": timing["missing_sample_count"],
        },
        "channels": {
            label: serializable_metrics(metrics)
            for label, metrics in global_metrics.items()
        },
        "slow_band_corr": matrix_to_dict(band_correlation_matrix(parsed_data, sample_rate_hz, SLOW_MODULATION_BAND)),
        "heart_band_corr": matrix_to_dict(band_correlation_matrix(parsed_data, sample_rate_hz, HEART_BAND)),
        "_plot_metrics": global_metrics,
    }


def matrix_to_dict(matrix):
    labels = [label for _, label, _ in CHANNELS]
    return {
        row_label: {
            col_label: float(matrix[row_index, col_index])
            for col_index, col_label in enumerate(labels)
        }
        for row_index, row_label in enumerate(labels)
    }


def compute_window_metrics(parsed_data, timing):
    sample_rate_hz = timing["sample_rate_hz"]
    total_samples = len(parsed_data["timestamps"])
    window_size = int(round(WINDOW_SECONDS * sample_rate_hz))
    step_size = int(round(STEP_SECONDS * sample_rate_hz))
    if window_size <= 0 or step_size <= 0:
        return []

    rows = []
    for start in range(0, max(total_samples - window_size + 1, 1), step_size):
        end = min(start + window_size, total_samples)
        if end - start < max(8, window_size // 2):
            continue
        row = {
            "window_start_seconds": start / sample_rate_hz,
            "window_end_seconds": end / sample_rate_hz,
            "window_center_seconds": (start + end) / (2.0 * sample_rate_hz),
        }

        for key, label, _ in CHANNELS:
            metrics = channel_metrics(
                parsed_data[key][start:end],
                sample_rate_hz,
                nperseg=min(WELCH_NPERSEG, end - start),
            )
            for metric_key, value in serializable_metrics(metrics).items():
                row[f"{label}_{metric_key}"] = value

        rows.append(row)

    return rows


def write_json(summary, output_path):
    public_summary = {
        key: value
        for key, value in summary.items()
        if key != "_plot_metrics"
    }
    with output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(public_summary, file_obj, ensure_ascii=False, indent=2)


def write_window_csv(rows, output_path):
    if not rows:
        return
    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary, window_rows):
    timing = summary["timing"]
    print("=== Baseline timing ===")
    print(f"sample_rate_hz: {timing['sample_rate_hz']:.3f}")
    print(f"duration_seconds: {timing['duration_seconds']:.3f}")
    print(f"count_based_sample_rate_hz: {timing['count_based_sample_rate_hz']:.3f}")
    print(f"seq_based_sample_rate_hz: {timing['seq_based_sample_rate_hz']:.3f}")
    print(f"log_median_sample_rate_hz_if_misused: {timing['log_median_sample_rate_hz']:.3f}")
    print()

    print("=== Baseline channel metrics ===")
    for _, label, _ in CHANNELS:
        metrics = summary["channels"][label]
        print(
            f"{label:>5}: slow_peak={metrics['slow_peak_hz']:.3f} Hz, "
            f"heart_peak={metrics['heart_peak_hz']:.3f} Hz "
            f"({metrics['estimated_hr_bpm']:.1f} bpm), "
            f"slow/heart={metrics['slow_to_heart_power_ratio']:.2f}x, "
            f"heart_prom={metrics['heart_peak_prominence_db']:.2f} dB, "
            f"quality={metrics['quality_score']:.1f}"
        )
    print()

    print("=== Correlation matrices ===")
    print("slow band 0.15-0.45 Hz:")
    print_matrix(summary["slow_band_corr"])
    print("heart band 0.70-1.80 Hz:")
    print_matrix(summary["heart_band_corr"])
    print()

    if window_rows:
        print(f"window_count: {len(window_rows)}")
        for _, label, _ in CHANNELS:
            ratios = np.array(
                [
                    row[f"{label}_slow_to_heart_power_ratio"]
                    for row in window_rows
                    if row[f"{label}_slow_to_heart_power_ratio"] is not None
                ],
                dtype=float,
            )
            if len(ratios):
                print(
                    f"{label:>5} window slow/heart median={np.median(ratios):.2f}x, "
                    f"p25={np.percentile(ratios, 25):.2f}x, p75={np.percentile(ratios, 75):.2f}x"
                )


def print_matrix(matrix_dict):
    labels = [label for _, label, _ in CHANNELS]
    print("          " + " ".join(f"{label:>7}" for label in labels))
    for row_label in labels:
        print(
            f"{row_label:>7}: "
            + " ".join(f"{matrix_dict[row_label][col_label]:7.3f}" for col_label in labels)
        )


def plot_dashboard(parsed_data, timing, summary, window_rows, output_path):
    sample_rate_hz = timing["sample_rate_hz"]
    sample_index = timing["sample_index"]
    time_seconds = sample_index.astype(float) / sample_rate_hz
    start_seconds = DASHBOARD_START_SECONDS
    end_seconds = start_seconds + DASHBOARD_DURATION_SECONDS
    mask = (time_seconds >= start_seconds) & (time_seconds <= end_seconds)
    if np.sum(mask) < sample_rate_hz * 5:
        mask = np.ones_like(time_seconds, dtype=bool)
        start_seconds = float(time_seconds[0])
        end_seconds = float(time_seconds[-1])

    fig, axes = plt.subplots(nrows=5, ncols=1, figsize=(15, 16))
    fig.suptitle("PPG baseline metrics dashboard", fontsize=16)

    for key, label, color in CHANNELS:
        axes[0].plot(
            time_seconds[mask],
            robust_zscore(parsed_data[key][mask]),
            label=label,
            color=color,
            linewidth=0.9,
        )
    axes[0].set_title(f"Raw PPG normalized ({start_seconds:.1f}-{end_seconds:.1f}s)")
    axes[0].set_ylabel("z-score")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    for key, label, color in CHANNELS:
        slow = bandpass(parsed_data[key], sample_rate_hz, SLOW_MODULATION_BAND)
        axes[1].plot(
            time_seconds[mask],
            robust_zscore(slow[mask]),
            label=label,
            color=color,
            linewidth=0.9,
        )
    axes[1].set_title("Slow modulation band: 0.15-0.45 Hz")
    axes[1].set_ylabel("z-score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    for key, label, color in CHANNELS:
        heart = bandpass(parsed_data[key], sample_rate_hz, HEART_BAND)
        axes[2].plot(
            time_seconds[mask],
            robust_zscore(heart[mask]),
            label=label,
            color=color,
            linewidth=0.9,
        )
    axes[2].set_title("Heart band: 0.70-1.80 Hz")
    axes[2].set_ylabel("z-score")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    plot_metrics = summary["_plot_metrics"]
    slow_peaks = []
    heart_peaks = []
    for _, label, color in CHANNELS:
        metrics = plot_metrics[label]
        slow_peaks.append(metrics["slow_peak_hz"])
        heart_peaks.append(metrics["heart_peak_hz"])
        axes[3].semilogy(
            metrics["frequencies"],
            metrics["power"],
            label=label,
            color=color,
            linewidth=0.9,
        )
    common_slow = float(np.nanmedian(slow_peaks))
    common_heart = float(np.nanmedian(heart_peaks))
    axes[3].axvspan(*SLOW_MODULATION_BAND, color="tab:orange", alpha=0.16, label="slow band")
    axes[3].axvspan(*HEART_BAND, color="tab:green", alpha=0.10, label="heart band")
    axes[3].axvline(common_slow, color="black", linestyle="--", linewidth=1.1)
    axes[3].axvline(common_heart, color="tab:red", linestyle="--", linewidth=1.1)
    axes[3].set_xlim(0.05, 2.2)
    axes[3].set_title(f"PSD baseline: slow ~{common_slow:.3f} Hz, heart ~{common_heart:.3f} Hz")
    axes[3].set_ylabel("PSD")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="upper right", ncols=2)

    if window_rows:
        centers = np.array([row["window_center_seconds"] for row in window_rows])
        for _, label, color in CHANNELS:
            ratios = np.array([row[f"{label}_slow_to_heart_power_ratio"] for row in window_rows], dtype=float)
            axes[4].plot(centers, ratios, label=f"{label} slow/heart", color=color, linewidth=1.0)
        axes[4].axhline(5.0, color="black", linestyle="--", linewidth=0.9, alpha=0.7, label="target 5x")
    axes[4].set_title(f"Rolling slow/heart ratio ({WINDOW_SECONDS:.0f}s window, {STEP_SECONDS:.0f}s step)")
    axes[4].set_xlabel("Time (s)")
    axes[4].set_ylabel("Power ratio")
    axes[4].grid(True, alpha=0.3)
    axes[4].legend(loc="upper right", ncols=2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    parsed_data = raw.parse_light114st_file(INPUT_FILE)
    timing = raw.infer_sample_timing(parsed_data["timestamps"], parsed_data["seq_ids"])
    summary = compute_global_metrics(parsed_data, timing)
    window_rows = compute_window_metrics(parsed_data, timing)

    summary_json_path = output_dir / SUMMARY_JSON_FILE
    window_csv_path = output_dir / WINDOW_CSV_FILE
    dashboard_path = output_dir / DASHBOARD_FILE

    write_json(summary, summary_json_path)
    write_window_csv(window_rows, window_csv_path)
    plot_dashboard(parsed_data, timing, summary, window_rows, dashboard_path)

    print_summary(summary, window_rows)
    print()
    print(f"summary_json: {summary_json_path.resolve()}")
    print(f"window_csv: {window_csv_path.resolve()}")
    print(f"dashboard_png: {dashboard_path.resolve()}")


if __name__ == "__main__":
    main()
