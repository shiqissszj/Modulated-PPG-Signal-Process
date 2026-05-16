"""Run the complete PPG cleanup, R extraction, and SpO2 calibration pipeline."""

import importlib.util
import json
import shutil
import time
from pathlib import Path


INPUT_FILE = "/Users/shiqissszj/Desktop/Sleepon/PPG_Modulated_Signal/Modulated Data/8min_data.txt"

# Main-chain stages. Stage 6 is kept as an optional diagnostic branch because it was rejected by
# the global protection gate on the previous dataset.
RUN_BASELINE_STAGE = True
RUN_PROTECTED_ANC_DIAGNOSTIC = False
CLEAR_OUTPUT_DIRS_BEFORE_RUN = False

# Use the first piecewise SpO2 calibration as the final curve.
FINAL_CALIBRATION_MODEL = "piecewise"
FINAL_PIECEWISE_MODEL_COEFFS = [113.5, -26.34, 0.7, -54.55, -38.55, 0.87]
FINAL_SPO2_CLIP_RANGE = (65.0, 100.0)

STAGES = [
    {
        "name": "0 baseline metrics",
        "script": "0ppg_baseline_metrics.py",
        "enabled": RUN_BASELINE_STAGE,
        "overrides": {
            "INPUT_FILE": INPUT_FILE,
        },
        "output_dir": "baseline_outputs",
    },
    {
        "name": "1 preprocess",
        "script": "1ppg_preprocess.py",
        "enabled": True,
        "overrides": {
            "INPUT_FILE": INPUT_FILE,
        },
        "output_dir": "preprocess_outputs",
    },
    {
        "name": "2 slow modulation suppression",
        "script": "2ppg_slow_modulation_suppression.py",
        "enabled": True,
        "overrides": {},
        "output_dir": "slow_modulation_outputs",
    },
    {
        "name": "3 green beat anchor",
        "script": "3ppg_green_beat_anchor.py",
        "enabled": True,
        "overrides": {},
        "output_dir": "green_beat_outputs",
    },
    {
        "name": "4 red/IR beat projection",
        "script": "4ppg_red_ir_beat_projection.py",
        "enabled": True,
        "overrides": {},
        "output_dir": "red_ir_projection_outputs",
    },
    {
        "name": "5 projection refinement",
        "script": "5ppg_projection_refinement.py",
        "enabled": True,
        "overrides": {},
        "output_dir": "projection_refinement_outputs",
    },
    {
        "name": "6 protected ANC diagnostic",
        "script": "6ppg_protected_anc.py",
        "enabled": RUN_PROTECTED_ANC_DIAGNOSTIC,
        "overrides": {},
        "output_dir": "protected_anc_outputs",
    },
    {
        "name": "7 ratio sweep",
        "script": "7ppg_ratio_sweep.py",
        "enabled": True,
        "overrides": {},
        "output_dir": "ratio_sweep_outputs",
    },
    {
        "name": "8 SpO2 calibration readiness",
        "script": "8ppg_spo2_calibration_readiness.py",
        "enabled": True,
        "overrides": {
            "CALIBRATION_MODEL": FINAL_CALIBRATION_MODEL,
            "PIECEWISE_MODEL_COEFFS": FINAL_PIECEWISE_MODEL_COEFFS,
            "SPO2_CLIP_RANGE": FINAL_SPO2_CLIP_RANGE,
        },
        "output_dir": "spo2_calibration_outputs",
    },
]


def load_stage_module(script_path, module_index):
    path = Path(script_path).resolve()
    module_name = f"ppg_pipeline_stage_{module_index}_{path.stem.replace('-', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load stage script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def apply_overrides(module, overrides):
    for key, value in overrides.items():
        existing = getattr(module, key, None)
        if hasattr(existing, "shape"):
            import numpy as np

            setattr(module, key, np.asarray(value, dtype=float))
        else:
            setattr(module, key, value)


def maybe_clear_outputs():
    if not CLEAR_OUTPUT_DIRS_BEFORE_RUN:
        return
    for stage in STAGES:
        if not stage["enabled"]:
            continue
        output_dir = Path(stage["output_dir"])
        if output_dir.exists():
            shutil.rmtree(output_dir)


def load_final_summary():
    metrics_path = Path("spo2_calibration_outputs/spo2_calibration_metrics.json")
    if not metrics_path.exists():
        return {}
    with metrics_path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def run_stage(stage, index):
    print(f"\n=== Running {stage['name']} ===")
    start = time.time()
    module = load_stage_module(stage["script"], index)
    apply_overrides(module, stage["overrides"])
    if not hasattr(module, "main"):
        raise RuntimeError(f"{stage['script']} does not expose main()")
    module.main()
    elapsed = time.time() - start
    print(f"=== Finished {stage['name']} in {elapsed:.1f}s ===")


def main():
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        raise FileNotFoundError(f"INPUT_FILE does not exist: {INPUT_FILE}")

    print("=== Full PPG pipeline ===")
    print(f"input_file: {input_path}")
    print(f"final_calibration_model: {FINAL_CALIBRATION_MODEL}")
    print(f"final_piecewise_model_coeffs: {FINAL_PIECEWISE_MODEL_COEFFS}")
    print(f"run_protected_anc_diagnostic: {RUN_PROTECTED_ANC_DIAGNOSTIC}")

    maybe_clear_outputs()
    total_start = time.time()
    for index, stage in enumerate(STAGES):
        if not stage["enabled"]:
            print(f"\n=== Skipping {stage['name']} ===")
            continue
        run_stage(stage, index)

    elapsed = time.time() - total_start
    final_metrics = load_final_summary()
    summary = final_metrics.get("summary", {})

    print("\n=== Final SpO2 summary ===")
    if summary:
        print(f"accepted_windows: {summary['accepted_window_count']}/{summary['window_count']} ({summary['accepted_window_fraction']:.3f})")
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
        if summary.get("warnings"):
            print("warnings: " + ", ".join(summary["warnings"]))
    else:
        print("No final metrics were found.")

    print(f"total_elapsed_seconds: {elapsed:.1f}")
    print(f"final_metrics: {Path('spo2_calibration_outputs/spo2_calibration_metrics.json').resolve()}")
    print(f"final_window_csv: {Path('spo2_calibration_outputs/spo2_calibration_window_metrics.csv').resolve()}")
    print(f"final_features: {Path('spo2_calibration_outputs/spo2_calibration_features.npz').resolve()}")
    print(f"final_dashboard: {Path('spo2_calibration_outputs/spo2_calibration_dashboard.png').resolve()}")


if __name__ == "__main__":
    main()
