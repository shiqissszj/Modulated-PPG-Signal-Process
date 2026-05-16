"""Preprocess raw PPG into uniform 50 Hz raw/DC/AC/slow/heart-band signals."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage, signal

import ppg_raw_analysis as raw


INPUT_FILE = "/Users/shiqissszj/Desktop/Sleepon/PPG_Modulated_Signal/Modulated Data/8min_data.txt"
OUTPUT_DIR = "preprocess_outputs"
PREPROCESSED_NPZ_FILE = "preprocessed_ppg.npz"
PREPROCESSED_CSV_FILE = "preprocessed_ppg_preview.csv"
METRICS_JSON_FILE = "preprocess_metrics_summary.json"
DASHBOARD_FILE = "preprocess_frequency_view.png"
SHOW_PLOT = False
WRITE_PREPROCESSED_CSV = True

DC_MEDIAN_WINDOW_SECONDS = 8.0
SLOW_MODULATION_BAND = (0.15, 0.45)
HEART_BAND = (0.70, 1.80)
PSD_MAX_HZ = 2.2
WELCH_NPERSEG = 4096

DASHBOARD_START_SECONDS = 200.0
DASHBOARD_DURATION_SECONDS = 85.0

CHANNELS = [
    ("ppg_r", "red", "tab:blue"),
    ("ppg_ir", "ir", "tab:orange"),
    ("ppg_g", "green", "tab:green"),
]

ACC_CHANNELS = ["acc_x", "acc_y", "acc_z"]


def odd_window_size(seconds, sample_rate_hz):
    size = max(3, int(round(seconds * sample_rate_hz)))
    if size % 2 == 0:
        size += 1
    return size


def robust_zscore(values):
    values = np.asarray(values, dtype=float)
    centered = values - np.median(values)
    scale = np.std(centered)
    if scale <= 0:
        return centered
    return centered / scale


def interpolate_to_uniform_grid(values, sample_index):
    values = np.asarray(values, dtype=float)
    sample_index = np.asarray(sample_index, dtype=int)
    full_index = np.arange(sample_index[0], sample_index[-1] + 1, dtype=int)
    unique_index, unique_positions = np.unique(sample_index, return_index=True)
    uniform_values = np.interp(full_index, unique_index, values[unique_positions])

    observed_mask = np.zeros(len(full_index), dtype=bool)
    observed_mask[unique_index - full_index[0]] = True
    return full_index, uniform_values, observed_mask


def estimate_dc(values, sample_rate_hz):
    window_size = odd_window_size(DC_MEDIAN_WINDOW_SECONDS, sample_rate_hz)
    dc = ndimage.median_filter(values.astype(float), size=window_size, mode="nearest")
    return np.maximum(dc, 1.0)


def bandpass(values, sample_rate_hz, band):
    nyquist = sample_rate_hz / 2.0
    sos = signal.butter(
        3,
        [band[0] / nyquist, band[1] / nyquist],
        btype="bandpass",
        output="sos",
    )
    return signal.sosfiltfilt(sos, values.astype(float) - np.median(values.astype(float)))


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
    frequencies, power = welch_psd(robust_zscore(values), sample_rate_hz)
    slow_peak_hz, slow_peak_power = peak_in_band(frequencies, power, SLOW_MODULATION_BAND)
    heart_peak_hz, heart_peak_power = peak_in_band(frequencies, power, HEART_BAND)
    slow_power = band_power(frequencies, power, SLOW_MODULATION_BAND)
    heart_power = band_power(frequencies, power, HEART_BAND)
    heart_prominence = peak_prominence_db(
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
        "slow_to_heart_power_ratio": slow_power / (heart_power + 1e-12),
        "heart_peak_prominence_db": heart_prominence,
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
    labels = [label for _, label, _ in CHANNELS]
    return {
        row_label: {
            col_label: float(matrix[row_index, col_index])
            for col_index, col_label in enumerate(labels)
        }
        for row_index, row_label in enumerate(labels)
    }


def preprocess(parsed_data, timing):
    sample_rate_hz = timing["sample_rate_hz"]
    sample_index = timing["sample_index"]

    full_index, _, observed_mask = interpolate_to_uniform_grid(
        np.zeros(len(sample_index), dtype=float),
        sample_index,
    )
    time_seconds = full_index.astype(float) / sample_rate_hz

    preprocessed = {
        "sample_rate_hz": sample_rate_hz,
        "time_seconds": time_seconds,
        "sample_index": full_index,
        "observed_mask": observed_mask,
    }

    for key, label, _ in CHANNELS:
        _, raw_uniform, _ = interpolate_to_uniform_grid(parsed_data[key], sample_index)
        dc = estimate_dc(raw_uniform, sample_rate_hz)
        ac = (raw_uniform - dc) / dc
        log_od = -np.log(np.maximum(raw_uniform, 1.0) / dc)
        slow = bandpass(ac, sample_rate_hz, SLOW_MODULATION_BAND)
        heart = bandpass(ac, sample_rate_hz, HEART_BAND)

        preprocessed[f"{label}_raw"] = raw_uniform
        preprocessed[f"{label}_dc"] = dc
        preprocessed[f"{label}_ac"] = ac
        preprocessed[f"{label}_log_od"] = log_od
        preprocessed[f"{label}_slow"] = slow
        preprocessed[f"{label}_heart"] = heart

    for acc_key in ACC_CHANNELS:
        _, acc_uniform, _ = interpolate_to_uniform_grid(parsed_data[acc_key], sample_index)
        preprocessed[acc_key] = acc_uniform

    acc_mag = np.sqrt(sum(preprocessed[key] ** 2 for key in ACC_CHANNELS))
    preprocessed["acc_mag"] = acc_mag
    return preprocessed


def compute_metrics(preprocessed, timing):
    sample_rate_hz = preprocessed["sample_rate_hz"]
    metrics = {
        "config": {
            "input_file": INPUT_FILE,
            "dc_median_window_seconds": DC_MEDIAN_WINDOW_SECONDS,
            "slow_modulation_band_hz": list(SLOW_MODULATION_BAND),
            "heart_band_hz": list(HEART_BAND),
        },
        "timing": {
            "sample_rate_hz": timing["sample_rate_hz"],
            "duration_seconds": timing["duration_seconds"],
            "count_based_sample_rate_hz": timing["count_based_sample_rate_hz"],
            "seq_based_sample_rate_hz": timing["seq_based_sample_rate_hz"],
            "log_median_sample_rate_hz": timing["log_median_sample_rate_hz"],
            "bad_gap_count": timing["bad_gap_count"],
            "missing_sample_count_from_seq": timing["missing_sample_count"],
            "interpolated_sample_count": int(np.sum(~preprocessed["observed_mask"])),
        },
        "channels": {},
        "_plot": {},
    }

    slow_stack = []
    heart_stack = []
    for _, label, _ in CHANNELS:
        raw_metrics = frequency_metrics(preprocessed[f"{label}_raw"], sample_rate_hz)
        ac_metrics = frequency_metrics(preprocessed[f"{label}_ac"], sample_rate_hz)
        metrics["channels"][label] = {
            "raw": serializable_metrics(raw_metrics),
            "ac_normalized": serializable_metrics(ac_metrics),
            "dc_mean": float(np.mean(preprocessed[f"{label}_dc"])),
            "dc_std": float(np.std(preprocessed[f"{label}_dc"])),
            "ac_std": float(np.std(preprocessed[f"{label}_ac"])),
            "log_od_std": float(np.std(preprocessed[f"{label}_log_od"])),
        }
        metrics["_plot"][label] = {
            "raw": raw_metrics,
            "ac": ac_metrics,
        }
        slow_stack.append(preprocessed[f"{label}_slow"])
        heart_stack.append(preprocessed[f"{label}_heart"])

    metrics["slow_band_corr_ac"] = matrix_to_dict(np.corrcoef(np.vstack(slow_stack)))
    metrics["heart_band_corr_ac"] = matrix_to_dict(np.corrcoef(np.vstack(heart_stack)))
    return metrics


def write_npz(preprocessed, output_path):
    np.savez_compressed(output_path, **preprocessed)


def write_csv(preprocessed, output_path):
    labels = [label for _, label, _ in CHANNELS]
    fields = ["time_seconds", "sample_index", "observed_sample"]
    for label in labels:
        fields.extend(
            [
                f"{label}_raw",
                f"{label}_dc",
                f"{label}_ac",
                f"{label}_log_od",
                f"{label}_slow",
                f"{label}_heart",
            ]
        )
    fields.extend(["acc_x", "acc_y", "acc_z", "acc_mag"])

    with output_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.writer(file_obj)
        writer.writerow(fields)
        for index in range(len(preprocessed["time_seconds"])):
            row = [
                preprocessed["time_seconds"][index],
                int(preprocessed["sample_index"][index]),
                int(preprocessed["observed_mask"][index]),
            ]
            for label in labels:
                row.extend(
                    [
                        preprocessed[f"{label}_raw"][index],
                        preprocessed[f"{label}_dc"][index],
                        preprocessed[f"{label}_ac"][index],
                        preprocessed[f"{label}_log_od"][index],
                        preprocessed[f"{label}_slow"][index],
                        preprocessed[f"{label}_heart"][index],
                    ]
                )
            row.extend(
                [
                    preprocessed["acc_x"][index],
                    preprocessed["acc_y"][index],
                    preprocessed["acc_z"][index],
                    preprocessed["acc_mag"][index],
                ]
            )
            writer.writerow(row)


def write_metrics(metrics, output_path):
    public_metrics = {
        key: value
        for key, value in metrics.items()
        if key != "_plot"
    }
    with output_path.open("w", encoding="utf-8") as file_obj:
        json.dump(public_metrics, file_obj, ensure_ascii=False, indent=2)


def plot_dashboard(preprocessed, metrics, output_path):
    sample_rate_hz = preprocessed["sample_rate_hz"]
    time_seconds = preprocessed["time_seconds"]
    start_seconds = DASHBOARD_START_SECONDS
    end_seconds = start_seconds + DASHBOARD_DURATION_SECONDS
    mask = (time_seconds >= start_seconds) & (time_seconds <= end_seconds)
    if np.sum(mask) < sample_rate_hz * 5:
        mask = np.ones_like(time_seconds, dtype=bool)
        start_seconds = float(time_seconds[0])
        end_seconds = float(time_seconds[-1])

    fig, axes = plt.subplots(nrows=6, ncols=1, figsize=(15, 19))
    fig.suptitle("PPG preprocessing and frequency view", fontsize=16, y=0.995)

    for _, label, color in CHANNELS:
        axes[0].plot(
            time_seconds[mask],
            robust_zscore(preprocessed[f"{label}_raw"][mask]),
            label=label,
            color=color,
            linewidth=0.9,
        )
    axes[0].set_title(f"Raw PPG on uniform 50 Hz grid ({start_seconds:.1f}-{end_seconds:.1f}s)")
    axes[0].set_ylabel("z-score")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    for _, label, color in CHANNELS:
        axes[1].plot(
            time_seconds[mask],
            robust_zscore(preprocessed[f"{label}_dc"][mask]),
            label=f"{label} dc",
            color=color,
            linewidth=0.9,
        )
    axes[1].set_title(f"DC / envelope estimate, median window {DC_MEDIAN_WINDOW_SECONDS:.1f}s")
    axes[1].set_ylabel("z-score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    for _, label, color in CHANNELS:
        axes[2].plot(
            time_seconds[mask],
            robust_zscore(preprocessed[f"{label}_ac"][mask]),
            label=f"{label} ac",
            color=color,
            linewidth=0.9,
        )
    axes[2].set_title("AC normalized: (raw - dc) / dc")
    axes[2].set_ylabel("z-score")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    for _, label, color in CHANNELS:
        axes[3].plot(
            time_seconds[mask],
            robust_zscore(preprocessed[f"{label}_slow"][mask]),
            label=label,
            color=color,
            linewidth=0.9,
        )
    axes[3].set_title("Slow modulation band from AC: 0.15-0.45 Hz")
    axes[3].set_ylabel("z-score")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="upper right")

    for _, label, color in CHANNELS:
        axes[4].plot(
            time_seconds[mask],
            robust_zscore(preprocessed[f"{label}_heart"][mask]),
            label=label,
            color=color,
            linewidth=0.9,
        )
    axes[4].set_title("Heart band from AC: 0.70-1.80 Hz")
    axes[4].set_ylabel("z-score")
    axes[4].grid(True, alpha=0.3)
    axes[4].legend(loc="upper right")

    slow_peaks = []
    heart_peaks = []
    for _, label, color in CHANNELS:
        ac_metrics = metrics["_plot"][label]["ac"]
        slow_peaks.append(ac_metrics["slow_peak_hz"])
        heart_peaks.append(ac_metrics["heart_peak_hz"])
        axes[5].semilogy(
            ac_metrics["frequencies"],
            ac_metrics["power"],
            label=label,
            color=color,
            linewidth=0.9,
        )
    common_slow = float(np.nanmedian(slow_peaks))
    common_heart = float(np.nanmedian(heart_peaks))
    axes[5].axvspan(*SLOW_MODULATION_BAND, color="tab:orange", alpha=0.16, label="slow band")
    axes[5].axvspan(*HEART_BAND, color="tab:green", alpha=0.10, label="heart band")
    axes[5].axvline(common_slow, color="black", linestyle="--", linewidth=1.1)
    axes[5].axvline(common_heart, color="tab:red", linestyle="--", linewidth=1.1)
    axes[5].set_xlim(0.05, PSD_MAX_HZ)
    axes[5].set_title(f"AC PSD: slow ~{common_slow:.3f} Hz, heart ~{common_heart:.3f} Hz")
    axes[5].set_xlabel("Frequency (Hz)")
    axes[5].set_ylabel("PSD")
    axes[5].grid(True, alpha=0.3)
    axes[5].legend(loc="upper right", ncols=2)

    ratio_text = "\n".join(
        f"{label}: raw {metrics['channels'][label]['raw']['slow_to_heart_power_ratio']:.1f}x -> "
        f"ac {metrics['channels'][label]['ac_normalized']['slow_to_heart_power_ratio']:.1f}x"
        for _, label, _ in CHANNELS
    )
    axes[5].text(
        0.99,
        0.05,
        ratio_text,
        ha="right",
        va="bottom",
        transform=axes[5].transAxes,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.86, "edgecolor": "0.75"},
    )

    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close(fig)


def print_summary(metrics):
    timing = metrics["timing"]
    print("=== Preprocess timing ===")
    print(f"sample_rate_hz: {timing['sample_rate_hz']:.3f}")
    print(f"duration_seconds: {timing['duration_seconds']:.3f}")
    print(f"log_median_sample_rate_hz_if_misused: {timing['log_median_sample_rate_hz']:.3f}")
    print(f"missing_sample_count_from_seq: {timing['missing_sample_count_from_seq']}")
    print(f"interpolated_sample_count: {timing['interpolated_sample_count']}")
    print()

    print("=== Raw -> AC normalized frequency check ===")
    for _, label, _ in CHANNELS:
        raw_metrics = metrics["channels"][label]["raw"]
        ac_metrics = metrics["channels"][label]["ac_normalized"]
        print(
            f"{label:>5}: "
            f"raw slow/heart={raw_metrics['slow_to_heart_power_ratio']:.2f}x, "
            f"ac slow/heart={ac_metrics['slow_to_heart_power_ratio']:.2f}x, "
            f"ac slow_peak={ac_metrics['slow_peak_hz']:.3f} Hz, "
            f"ac heart_peak={ac_metrics['heart_peak_hz']:.3f} Hz "
            f"({ac_metrics['estimated_hr_bpm']:.1f} bpm), "
            f"heart_prom={ac_metrics['heart_peak_prominence_db']:.2f} dB"
        )
    print()

    print("=== AC band correlation ===")
    print("slow band 0.15-0.45 Hz:")
    print_matrix(metrics["slow_band_corr_ac"])
    print("heart band 0.70-1.80 Hz:")
    print_matrix(metrics["heart_band_corr_ac"])


def print_matrix(matrix_dict):
    labels = [label for _, label, _ in CHANNELS]
    print("          " + " ".join(f"{label:>7}" for label in labels))
    for row_label in labels:
        print(
            f"{row_label:>7}: "
            + " ".join(f"{matrix_dict[row_label][col_label]:7.3f}" for col_label in labels)
        )


def main():
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    parsed_data = raw.parse_light114st_file(INPUT_FILE)
    timing = raw.infer_sample_timing(parsed_data["timestamps"], parsed_data["seq_ids"])
    preprocessed = preprocess(parsed_data, timing)
    metrics = compute_metrics(preprocessed, timing)

    npz_path = output_dir / PREPROCESSED_NPZ_FILE
    csv_path = output_dir / PREPROCESSED_CSV_FILE
    metrics_path = output_dir / METRICS_JSON_FILE
    dashboard_path = output_dir / DASHBOARD_FILE

    write_npz(preprocessed, npz_path)
    if WRITE_PREPROCESSED_CSV:
        write_csv(preprocessed, csv_path)
    write_metrics(metrics, metrics_path)
    plot_dashboard(preprocessed, metrics, dashboard_path)

    print_summary(metrics)
    print()
    print(f"preprocessed_npz: {npz_path.resolve()}")
    if WRITE_PREPROCESSED_CSV:
        print(f"preprocessed_csv: {csv_path.resolve()}")
    print(f"metrics_json: {metrics_path.resolve()}")
    print(f"dashboard_png: {dashboard_path.resolve()}")


if __name__ == "__main__":
    main()
