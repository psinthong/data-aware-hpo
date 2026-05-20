#!/usr/bin/env python
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    # หาตำแหน่งของ Folder ที่เก็บไฟล์นี้อยู่
    base_dir = Path(__file__).resolve().parent

    model = "dlinear_gluonts"
    data_path = "dataset/weather/weather.csv"
    max_concurrent = 2
    num_trials = 10

    # สร้าง Path สำหรับบันทึกผลลัพธ์
    output_file = (
        base_dir
        / "results"
        / model
        / f"max_concurrent_{max_concurrent}"
        / f"{model}_{Path(data_path).name}"
    )

    # ตรวจสอบว่า Folder ปลายทางมีอยู่จริงไหม ถ้าไม่มีให้สร้างขึ้นมา
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # เตรียมคำสั่งสำหรับรัน experiment
    cmd = [
        sys.executable,
        "run_experiment.py",
        "--model",
        model,
        "--data",
        data_path,
        "--model_config",
        f"configs/{model}_experiment/example_model_config.json",
        "--tune_config",
        f"configs/{model}_experiment/example_tune_config.json",
        "--max_concurrent",
        str(max_concurrent),
        "--log_sys_usage",
        "--time",
        "--num_trials",
        str(num_trials),
        "--output_file",
        str(output_file),
        "--use_shm",
    ]

    print(f"--- Starting Experiment ---")
    print(f"Model: {model}")
    print(f"Max concurrent trials: {max_concurrent}")
    print(f"Output file: {output_file}")
    print(f"Command: {' '.join(cmd)}")
    print(f"---------------------------")

    # รันคำสั่งผ่าน subprocess
    result = subprocess.run(cmd, cwd=base_dir)
    return result.returncode


if __name__ == "__main__":
    # รันฟังก์ชันหลักและคืนค่า exit code ให้ระบบ
    sys.exit(main())
