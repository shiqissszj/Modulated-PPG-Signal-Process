"""Diagnose common low-frequency modulation that hides heart-rate components in PPG."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

import ppg_raw_analysis as raw


INPUT_FILE = "/Users/shiqissszj/Desktop/Sleepon/PPG_Modulated_Signal/Modulated Data/8min_data.txt"
OUTPUT_FILE = "ppg_modulation_diagnosis.png"
SHOW_PLOT = False
PLOT_START_SECONDS = 200.0
PLOT_DURATION_SECONDS = 85.0
SLOW_MODULATION_BAND = (0.15, 0.45)
HEART_BAND = (0.70, 1.80)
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


def welch_psd(values, sample_rate_hz):
    values = signal.detrend(values.astype(float))
    nperseg = min(4096, len(values))
    return signal.welch(values, fs=sample_rate_hz, nperseg=nperseg, noverlap=nperseg // 2)


def band_power(frequencies, power, band):
    mask = (frequencies >= band[0]) & (frequencies <= band[1])
    if not np.any(mask):
        return 0.0
    return float(np.trapz(power[mask], frequencies[mask]))


def peak_in_band(frequencies, power, band):
    mask = (frequencies >= band[0]) & (frequencies <= band[1])
    if not np.any(mask):
        return np.nan, np.nan
    band_frequencies = frequencies[mask]
    band_power_values = power[mask]
    peak_index = int(np.argmax(band_power_values))
    return float(band_frequencies[peak_index]), float(band_power_values[peak_index])


def analyse_channel(values, sample_rate_hz):
    frequencies, power = welch_psd(robust_zscore(values), sample_rate_hz)
    slow_peak_hz, slow_peak_power = peak_in_band(frequencies, power, SLOW_MODULATION_BAND)
    heart_peak_hz, heart_peak_power = peak_in_band(frequencies, power, HEART_BAND)
    slow_power = band_power(frequencies, power, SLOW_MODULATION_BAND)
    heart_power = band_power(frequencies, power, HEART_BAND)
    return {
        "frequencies": frequencies,
        "power": power,
        "slow_peak_hz": slow_peak_hz,
        "slow_peak_power": slow_peak_power,
        "heart_peak_hz": heart_peak_hz,
        "heart_peak_power": heart_peak_power,
        "slow_power": slow_power,
        "heart_power": heart_power,
        "slow_to_heart_power_ratio": slow_power / (heart_power + 1e-12),
    }


def print_timing_summary(timing):
    print("=== 采样时间轴复核 ===")
    print(f"日志覆盖时长: {timing['duration_seconds']:.3f} s")
    print(f"包数/时长采样率估计: {timing['count_based_sample_rate_hz']:.3f} Hz")
    print(f"序号/时长采样率估计: {timing['seq_based_sample_rate_hz']:.3f} Hz")
    print(f"本脚本使用采样率: {timing['sample_rate_hz']:.3f} Hz")
    print(
        "日志相邻时间戳中位间隔: "
        f"{timing['log_median_interval_seconds']:.6f} s "
        f"=> {timing['log_median_sample_rate_hz']:.3f} Hz"
    )
    print(
        "结论: 该日志时间戳存在突发/成簇写入，不能用相邻 timestamp 中位数代表采样率。"
    )
    print()


def print_frequency_summary(results, slow_corr):
    print("=== 全文件频域诊断 ===")
    for _, label, _ in CHANNELS:
        result = results[label]
        slow_period = 1.0 / result["slow_peak_hz"] if result["slow_peak_hz"] > 0 else np.nan
        heart_bpm = result["heart_peak_hz"] * 60.0
        print(
            f"{label:>5}: 慢调制峰 {result['slow_peak_hz']:.3f} Hz "
            f"(周期 {slow_period:.2f} s), "
            f"心搏峰 {result['heart_peak_hz']:.3f} Hz ({heart_bpm:.1f} bpm), "
            f"慢调制/心搏带功率比 {result['slow_to_heart_power_ratio']:.2f}x"
        )

    print()
    print("=== 0.15-0.45 Hz 慢调制带跨通道相关性 ===")
    print("          red      ir   green")
    for row_label, row in zip(["red", "ir", "green"], slow_corr):
        print(f"{row_label:>5}: " + " ".join(f"{value:7.3f}" for value in row))

    slow_peaks = np.array([results[label]["slow_peak_hz"] for _, label, _ in CHANNELS])
    common_slow_peak = float(np.median(slow_peaks))
    print()
    print(
        f"结论: 三通道共同慢调制峰约 {common_slow_peak:.3f} Hz，"
        f"约每 {1.0 / common_slow_peak:.2f} s 一个大峰。"
    )
    print("      red/ir 中慢调制带功率远高于心搏带，因此视觉上会表现为 3-4 s 大波峰压住约 1 s 心搏。")
    print()


def plot_diagnosis(parsed_data, timing, results, output_file, show_plot, start_sec, duration_sec):
    sample_rate_hz = timing["sample_rate_hz"]
    sample_index = timing["sample_index"]
    time_seconds = sample_index.astype(float) / sample_rate_hz
    end_sec = start_sec + duration_sec
    window_mask = (time_seconds >= start_sec) & (time_seconds <= end_sec)
    if np.sum(window_mask) < sample_rate_hz * 5:
        window_mask = np.ones_like(time_seconds, dtype=bool)
        start_sec = float(time_seconds[0])
        end_sec = float(time_seconds[-1])

    fig, axes = plt.subplots(nrows=4, ncols=1, figsize=(14, 13))
    fig.suptitle("PPG common slow modulation diagnosis", fontsize=15)

    for key, label, color in CHANNELS:
        axes[0].plot(
            time_seconds[window_mask],
            robust_zscore(parsed_data[key][window_mask]),
            label=label,
            color=color,
            linewidth=0.9,
        )
    axes[0].set_title(f"Raw PPG, normalized ({start_sec:.1f}-{end_sec:.1f}s)")
    axes[0].set_ylabel("z-score")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    slow_filtered = {}
    heart_filtered = {}
    for key, label, color in CHANNELS:
        slow_filtered[label] = bandpass(parsed_data[key], sample_rate_hz, SLOW_MODULATION_BAND)
        heart_filtered[label] = bandpass(parsed_data[key], sample_rate_hz, HEART_BAND)
        axes[1].plot(
            time_seconds[window_mask],
            robust_zscore(slow_filtered[label][window_mask]),
            label=label,
            color=color,
            linewidth=1.0,
        )
        axes[2].plot(
            time_seconds[window_mask],
            robust_zscore(heart_filtered[label][window_mask]),
            label=label,
            color=color,
            linewidth=0.9,
        )

    axes[1].set_title("Extracted slow modulation band: 0.15-0.45 Hz")
    axes[1].set_ylabel("z-score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    axes[2].set_title("Extracted heart band: 0.70-1.80 Hz")
    axes[2].set_ylabel("z-score")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(loc="upper right")

    common_slow_peak = float(np.median([results[label]["slow_peak_hz"] for _, label, _ in CHANNELS]))
    common_heart_peak = float(np.median([results[label]["heart_peak_hz"] for _, label, _ in CHANNELS]))
    for _, label, color in CHANNELS:
        axes[3].semilogy(
            results[label]["frequencies"],
            results[label]["power"],
            label=label,
            color=color,
            linewidth=0.9,
        )

    axes[3].axvspan(*SLOW_MODULATION_BAND, color="tab:orange", alpha=0.16, label="slow band")
    axes[3].axvspan(*HEART_BAND, color="tab:green", alpha=0.10, label="heart band")
    axes[3].axvline(common_slow_peak, color="black", linestyle="--", linewidth=1.1)
    axes[3].axvline(common_heart_peak, color="tab:red", linestyle="--", linewidth=1.1)
    axes[3].set_xlim(0.05, 2.2)
    axes[3].set_title(
        f"Welch PSD: common slow peak ~{common_slow_peak:.3f} Hz, "
        f"heart peak ~{common_heart_peak:.3f} Hz"
    )
    axes[3].set_xlabel("Frequency (Hz)")
    axes[3].set_ylabel("PSD")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(loc="upper right", ncols=2)

    ratio_text = "\n".join(
        f"{label}: slow/heart={results[label]['slow_to_heart_power_ratio']:.1f}x"
        for _, label, _ in CHANNELS
    )
    axes[3].text(
        0.99,
        0.05,
        ratio_text,
        ha="right",
        va="bottom",
        transform=axes[3].transAxes,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85, "edgecolor": "0.75"},
    )

    fig.tight_layout()
    if output_file:
        output_path = Path(output_file)
        fig.savefig(output_path, dpi=200, bbox_inches="tight")
        print(f"诊断图已保存: {output_path.resolve()}")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def main():
    parsed_data = raw.parse_light114st_file(INPUT_FILE)
    timing = raw.infer_sample_timing(parsed_data["timestamps"], parsed_data["seq_ids"])
    sample_rate_hz = timing["sample_rate_hz"]

    print_timing_summary(timing)

    results = {}
    slow_filtered = []
    for key, label, _ in CHANNELS:
        results[label] = analyse_channel(parsed_data[key], sample_rate_hz)
        slow_filtered.append(bandpass(parsed_data[key], sample_rate_hz, SLOW_MODULATION_BAND))
    slow_corr = np.corrcoef(np.vstack(slow_filtered))
    print_frequency_summary(results, slow_corr)

    plot_diagnosis(
        parsed_data,
        timing,
        results,
        OUTPUT_FILE,
        show_plot=SHOW_PLOT,
        start_sec=PLOT_START_SECONDS,
        duration_sec=PLOT_DURATION_SECONDS,
    )


if __name__ == "__main__":
    main()
