"""Parse and plot raw light114ST PPG packets using a corrected uniform sample clock."""

import datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "Helvetica", "PingFang SC"]
plt.rcParams["axes.unicode_minus"] = False


# INPUT_FILE = "/Users/shiqissszj/Desktop/Sleepon/PPG_Modulated_Signal/Modulated Data/lightXYX114ST.txt"
INPUT_FILE = "/Users/shiqissszj/Desktop/Sleepon/PPG_Modulated_Signal/Modulated Data/8min_data.txt"
OUTPUT_FILE = None
SHOW_PLOT = True
NOMINAL_SAMPLE_RATE_HZ = 50.0
MOTION_WINDOW_SECONDS = 1.0


def parse_timestamp(timestamp_str):
    timestamp_str = timestamp_str.strip()
    time_formats = [
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
    ]

    for time_format in time_formats:
        try:
            return datetime.datetime.strptime(timestamp_str, time_format)
        except ValueError:
            continue

    raise ValueError(f"无法解析时间格式: {timestamp_str}")


def parse_u24(byte_list):
    return (byte_list[0] << 16) | (byte_list[1] << 8) | byte_list[2]


def parse_s16(high_byte, low_byte):
    value = (high_byte << 8) | low_byte
    if value >= 0x8000:
        value -= 0x10000
    return value


def rolling_std(values, window_size):
    if window_size <= 1:
        return np.zeros_like(values, dtype=float)

    values = values.astype(float)
    half_window = window_size // 2
    padded_values = np.pad(values, (half_window, window_size - half_window - 1), mode="edge")
    kernel = np.ones(window_size) / window_size
    rolling_mean = np.convolve(padded_values, kernel, mode="valid")
    rolling_mean_square = np.convolve(padded_values**2, kernel, mode="valid")
    variance = np.maximum(rolling_mean_square - rolling_mean**2, 0)
    return np.sqrt(variance)


def build_sample_index(seq_ids, max_reasonable_gap=128):
    """Build a hardware-like sample index from the packet sequence byte."""
    seq_ids = np.asarray(seq_ids, dtype=int)
    if len(seq_ids) == 0:
        return np.array([], dtype=int), {}
    if len(seq_ids) == 1:
        return np.array([0], dtype=int), {
            "bad_gap_count": 0,
            "missing_sample_count": 0,
            "invalid_gap_count": 0,
        }

    raw_gaps = np.diff(seq_ids) % 256
    usable_gaps = (raw_gaps >= 1) & (raw_gaps <= max_reasonable_gap)
    sample_gaps = np.where(usable_gaps, raw_gaps, 1)
    sample_index = np.concatenate([[0], np.cumsum(sample_gaps)]).astype(int)

    return sample_index, {
        "bad_gap_count": int(np.sum(raw_gaps != 1)),
        "missing_sample_count": int(np.sum(np.maximum(sample_gaps - 1, 0))),
        "invalid_gap_count": int(np.sum(~usable_gaps)),
    }


def infer_sample_timing(timestamps, seq_ids, nominal_sample_rate_hz=NOMINAL_SAMPLE_RATE_HZ):
    """Infer the sampling clock without trusting bursty log timestamp intervals."""
    sample_index, seq_stats = build_sample_index(seq_ids)
    if len(timestamps) <= 1:
        return {
            "sample_rate_hz": nominal_sample_rate_hz,
            "duration_seconds": 0.0,
            "count_based_sample_rate_hz": np.nan,
            "seq_based_sample_rate_hz": np.nan,
            "log_median_interval_seconds": np.nan,
            "log_median_sample_rate_hz": np.nan,
            "sample_index": sample_index,
            **seq_stats,
        }

    elapsed_seconds = np.array([(ts - timestamps[0]).total_seconds() for ts in timestamps])
    duration_seconds = float(elapsed_seconds[-1])
    positive_intervals = np.diff(elapsed_seconds)
    positive_intervals = positive_intervals[positive_intervals > 0]
    log_median_interval = float(np.median(positive_intervals)) if len(positive_intervals) else np.nan
    log_median_sample_rate = 1.0 / log_median_interval if log_median_interval > 0 else np.nan

    count_based_sample_rate = (len(timestamps) - 1) / duration_seconds if duration_seconds > 0 else np.nan
    seq_based_sample_rate = sample_index[-1] / duration_seconds if duration_seconds > 0 and len(sample_index) else np.nan

    if np.isfinite(seq_based_sample_rate):
        duration_based_sample_rate = seq_based_sample_rate
    else:
        duration_based_sample_rate = count_based_sample_rate

    if (
        np.isfinite(duration_based_sample_rate)
        and abs(duration_based_sample_rate - nominal_sample_rate_hz) / nominal_sample_rate_hz <= 0.05
    ):
        sample_rate_hz = nominal_sample_rate_hz
    else:
        sample_rate_hz = duration_based_sample_rate

    return {
        "sample_rate_hz": float(sample_rate_hz),
        "duration_seconds": duration_seconds,
        "count_based_sample_rate_hz": float(count_based_sample_rate),
        "seq_based_sample_rate_hz": float(seq_based_sample_rate),
        "log_median_interval_seconds": log_median_interval,
        "log_median_sample_rate_hz": float(log_median_sample_rate),
        "sample_index": sample_index,
        **seq_stats,
    }


def make_uniform_timestamps(start_timestamp, sample_index, sample_rate_hz):
    elapsed_seconds = sample_index.astype(float) / sample_rate_hz
    return np.array(
        [start_timestamp + datetime.timedelta(seconds=float(seconds)) for seconds in elapsed_seconds]
    )


def parse_light114st_file(file_path):
    timestamps = []
    seq_ids = []
    ppg_r = []
    ppg_ir = []
    ppg_g = []
    acc_x = []
    acc_y = []
    acc_z = []
    dropped_lines = []

    with open(file_path, "r", encoding="utf-8", errors="ignore") as file_obj:
        for line_no, raw_line in enumerate(file_obj, start=1):
            line = raw_line.strip()
            if not line:
                continue

            if ": " not in line:
                dropped_lines.append((line_no, "找不到时间和数据分隔符"))
                continue

            timestamp_str, hex_data = line.split(": ", 1)
            byte_tokens = hex_data.split()

            if len(byte_tokens) != 20:
                dropped_lines.append((line_no, f"字节数不是20，而是{len(byte_tokens)}"))
                continue

            try:
                packet = [int(token, 16) for token in byte_tokens]
                timestamp = parse_timestamp(timestamp_str)
            except ValueError as exc:
                dropped_lines.append((line_no, str(exc)))
                continue

            if packet[0] != 0xA0:
                dropped_lines.append((line_no, f"包头不是A0，而是{packet[0]:02X}"))
                continue

            timestamps.append(timestamp)
            seq_ids.append(packet[1])
            ppg_r.append(parse_u24(packet[5:8]))
            ppg_ir.append(parse_u24(packet[8:11]))
            ppg_g.append(parse_u24(packet[11:14]))
            acc_x.append(parse_s16(packet[14], packet[15]))
            acc_y.append(parse_s16(packet[16], packet[17]))
            acc_z.append(parse_s16(packet[18], packet[19]))

    if not timestamps:
        raise ValueError("没有成功解析到任何有效数据，请检查文件内容。")

    return {
        "timestamps": np.array(timestamps),
        "seq_ids": np.array(seq_ids, dtype=np.uint16),
        "ppg_r": np.array(ppg_r, dtype=np.int32),
        "ppg_ir": np.array(ppg_ir, dtype=np.int32),
        "ppg_g": np.array(ppg_g, dtype=np.int32),
        "acc_x": np.array(acc_x, dtype=np.int16),
        "acc_y": np.array(acc_y, dtype=np.int16),
        "acc_z": np.array(acc_z, dtype=np.int16),
        "dropped_lines": dropped_lines,
    }


def plot_light114st(parsed_data, file_path, output_path=None, show_plot=True):
    timestamps = parsed_data["timestamps"]
    seq_ids = parsed_data["seq_ids"]
    timing = infer_sample_timing(timestamps, seq_ids)
    sample_rate_hz = timing["sample_rate_hz"]
    plot_timestamps = make_uniform_timestamps(timestamps[0], timing["sample_index"], sample_rate_hz)
    acc_x = parsed_data["acc_x"].astype(float)
    acc_y = parsed_data["acc_y"].astype(float)
    acc_z = parsed_data["acc_z"].astype(float)
    acc_mag = np.sqrt(acc_x**2 + acc_y**2 + acc_z**2)

    motion_window_size = max(3, int(round(MOTION_WINDOW_SECONDS * sample_rate_hz)))
    motion_strength = rolling_std(acc_mag, motion_window_size)

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(14, 9), sharex=True)
    fig.suptitle(
        f"SLEEPON light114ST Analysis: {Path(file_path).name} "
        f"(uniform sample time, fs={sample_rate_hz:.2f} Hz)"
    )

    axes[0].plot(plot_timestamps, parsed_data["ppg_r"], label="ppg_r", linewidth=0.8)
    axes[0].plot(plot_timestamps, parsed_data["ppg_ir"], label="ppg_ir", linewidth=0.8)
    axes[0].plot(plot_timestamps, parsed_data["ppg_g"], label="ppg_g", linewidth=0.8)
    axes[0].set_ylabel("PPG")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(
        plot_timestamps,
        motion_strength,
        label=f"ACC motion strength ({MOTION_WINDOW_SECONDS:.1f}s window)",
        linewidth=0.8,
    )
    axes[1].set_ylabel("ACC motion")
    axes[1].set_xlabel("Time")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")

    # 原始三轴加速度图，后续如需看方向变化可以改回这三行。
    # axes[1].plot(timestamps, parsed_data["acc_x"], label="acc_x", linewidth=0.8)
    # axes[1].plot(timestamps, parsed_data["acc_y"], label="acc_y", linewidth=0.8)
    # axes[1].plot(timestamps, parsed_data["acc_z"], label="acc_z", linewidth=0.8)
    # axes[1].set_ylabel("ACC")
    # axes[1].grid(True, alpha=0.3)
    # axes[1].legend(loc="upper right")

    # axes[2].plot(timestamps, seq_ids, label="packet_seq", linewidth=0.8, color="tab:gray")
    # axes[2].set_ylabel("Seq")
    # axes[2].set_xlabel("Time")
    # axes[2].grid(True, alpha=0.3)
    # axes[2].legend(loc="upper right")
    #
    # locator = mdates.AutoDateLocator()
    # formatter = mdates.ConciseDateFormatter(locator)
    # axes[2].xaxis.set_major_locator(locator)
    # axes[2].xaxis.set_major_formatter(formatter)

    fig.autofmt_xdate()
    fig.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=200, bbox_inches="tight")

    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def print_summary(parsed_data):
    dropped_lines = parsed_data["dropped_lines"]
    timestamps = parsed_data["timestamps"]
    timing = infer_sample_timing(timestamps, parsed_data["seq_ids"])

    print(f"成功解析: {len(timestamps)} 行")
    print(f"起始时间: {timestamps[0]}")
    print(f"结束时间: {timestamps[-1]}")
    print(f"日志覆盖时长: {timing['duration_seconds']:.3f} s")
    print(f"包数/时长采样率估计: {timing['count_based_sample_rate_hz']:.3f} Hz")
    print(f"序号/时长采样率估计: {timing['seq_based_sample_rate_hz']:.3f} Hz")
    print(f"使用采样率: {timing['sample_rate_hz']:.3f} Hz")
    print(
        "日志相邻时间戳中位间隔: "
        f"{timing['log_median_interval_seconds']:.6f} s "
        f"(若直接换算会得到 {timing['log_median_sample_rate_hz']:.3f} Hz)"
    )
    print(
        "包序号异常跳变: "
        f"{timing['bad_gap_count']} 次, 估计缺失样本: {timing['missing_sample_count']} 个"
    )
    if (
        np.isfinite(timing["log_median_sample_rate_hz"])
        and abs(timing["log_median_sample_rate_hz"] - timing["sample_rate_hz"]) / timing["sample_rate_hz"] > 0.2
    ):
        print("注意: 日志时间戳呈突发/成簇写入，不应用相邻时间戳中位数作为采样率。")
    print(f"丢弃行数: {len(dropped_lines)}")

    if dropped_lines:
        print("前5条丢弃原因:")
        for line_no, reason in dropped_lines[:5]:
            print(f"  第 {line_no} 行: {reason}")


def main():
    parsed_data = parse_light114st_file(INPUT_FILE)
    print_summary(parsed_data)
    plot_light114st(
        parsed_data,
        file_path=INPUT_FILE,
        output_path=OUTPUT_FILE,
        show_plot=SHOW_PLOT,
    )


if __name__ == "__main__":
    main()
