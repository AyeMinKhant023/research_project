#!/usr/bin/env python3
"""
E5a: Raspberry Pi 5 Offline-Only Feature Extraction Benchmark
=============================================================
Runs offline feature extraction ONLY (0 online FL rounds) on Raspberry Pi 5
for CPU4 vs. EdgeTPU across both backbones (MobileNetV1 and InceptionV3),
seed=42, capturing:
  - Runtime breakdown (Load Base Model, Extract Features, Offline Total)
  - FNIRSI FNB58 power/energy (mJ & avg W) aligned via clock offset
  - Thermal (`vcgencmd measure_temp`) & throttle (`vcgencmd get_throttled`)
  - Pi 5 environment snapshot -> response/env/pi5_env.txt
"""

import argparse
import base64
import csv
import json
import os
import re
import signal
import subprocess
import sys
import time
import pexpect

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
RESPONSE_DIR = os.path.join(PROJECT_ROOT, "response")
sys.path.insert(0, SCRIPT_DIR)

from run_cifar10_v2_benchmarks import (
    BACKBONES,
    DEFAULT_DATA_DIR,
    DEFAULT_PI_PASS,
    DEFAULT_PI_PYTHON,
    check_fnb58_connected,
    measure_clock_offset,
    parse_energy_phases,
    parse_timings_from_log,
)


def ssh_run(host: str, password: str, cmd: str, timeout: int = 600):
    child = pexpect.spawn(
        "ssh",
        ["-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10", host, cmd],
        timeout=timeout,
    )
    idx = child.expect(["[pP]assword:", pexpect.EOF, pexpect.TIMEOUT])
    if idx == 0:
        child.sendline(password)
        child.expect(pexpect.EOF, timeout=timeout)
    out = child.before.decode("utf-8", errors="replace")
    child.close()
    return out, child.exitstatus


def scp_from_pi(host: str, password: str, remote_path: str, local_path: str, timeout: int = 30):
    child = pexpect.spawn(
        "scp",
        ["-o", "StrictHostKeyChecking=no", f"{host}:{remote_path}", local_path],
        timeout=timeout,
    )
    idx = child.expect(["[pP]assword:", pexpect.EOF, pexpect.TIMEOUT])
    if idx == 0:
        child.sendline(password)
        child.expect(pexpect.EOF, timeout=timeout)
    child.close()
    return child.exitstatus == 0


def get_pi_thermal(host: str, password: str) -> dict:
    out, _ = ssh_run(host, password, "vcgencmd measure_temp && vcgencmd get_throttled", timeout=20)
    m_temp = re.search(r"temp=([\d\.]+)'C", out)
    m_thr = re.search(r"throttled=(0x[0-9a-fA-F]+)", out)
    return {
        "raw": out.strip(),
        "temp_c": float(m_temp.group(1)) if m_temp else None,
        "throttled_hex": m_thr.group(1) if m_thr else None,
    }


def capture_pi5_env(host: str, password: str, pi_python: str, out_path: str):
    cmd = (
        "echo '=== os-release ==='; cat /etc/os-release; "
        "echo '=== uname -a ==='; uname -a; "
        f"echo '=== python --version ==='; {pi_python} --version; "
        f"echo '=== pip freeze ==='; {pi_python} -m pip freeze; "
        "echo '=== dpkg (edgetpu|tflite) ==='; dpkg -l | grep -i -E 'edgetpu|tflite'; "
        "echo '=== lsusb -t ==='; lsusb -t; "
        "echo '=== lsusb ==='; lsusb; "
        "echo '=== vcgencmd ==='; vcgencmd measure_temp; vcgencmd get_throttled"
    )
    out, _ = ssh_run(host, password, cmd, timeout=30)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write(out.replace("\r\n", "\n"))
    print(f"[ENV] Saved Pi 5 environment snapshot to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Run E5a offline-only feature extraction benchmark on Pi 5")
    parser.add_argument("--pi_host", default="ayeminkhant@172.20.10.4")
    parser.add_argument("--pi_pass", default=DEFAULT_PI_PASS)
    parser.add_argument("--pi_python", default=DEFAULT_PI_PYTHON)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not check_fnb58_connected():
        print("ERROR: FNIRSI FNB58 not detected via HID!", file=sys.stderr)
        sys.exit(1)

    e5a_dir = os.path.join(RESPONSE_DIR, "E5a")
    os.makedirs(e5a_dir, exist_ok=True)
    venv_py = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
    fnb_script = os.path.join(SCRIPT_DIR, "fnb58_mac_logger.py")

    summary_rows = []
    for model_key in ["mobilenet", "inception_v3"]:
        cfg = BACKBONES[model_key]
        model_out_dir = os.path.join(e5a_dir, model_key)
        os.makedirs(model_out_dir, exist_ok=True)

        for mode_label, model_path_key in [("CPU4", "cpu_model"), ("EdgeTPU", "edgetpu_model")]:
            print(f"\n=== E5a: {model_key} | {mode_label} | seed={args.seed} ===")
            prefix = f"{mode_label}_seed{args.seed}"
            fnb_path = os.path.join(model_out_dir, f"{prefix}_fnb58.txt")
            phases_path = os.path.join(model_out_dir, f"{prefix}_phases.txt")
            pi_log_path = os.path.join(model_out_dir, f"{prefix}_pi_log.txt")
            thermal_path = os.path.join(model_out_dir, f"{prefix}_thermal.json")
            result_path = os.path.join(model_out_dir, f"{prefix}_result.json")

            clock_offset = measure_clock_offset(args.pi_host, args.pi_pass)
            thermal_before = get_pi_thermal(args.pi_host, args.pi_pass)
            print(f"  clock_offset={clock_offset:+.4f}s | before: {thermal_before['temp_c']}C ({thermal_before['throttled_hex']})")

            fnb_proc = subprocess.Popen(
                [venv_py, fnb_script, "--output", fnb_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            time.sleep(1.5)

            py_snippet = f"""
import os, sys, time
sys.path.insert(0, os.getcwd())
import fl_client
fl_client.log_phase_marker("START_FL_CLIENT")
t0 = time.time()
client = fl_client.FederatedClient(
    os.path.expanduser("{cfg[model_path_key]}"),
    "{DEFAULT_DATA_DIR}",
    num_classes=10,
    num_threads=4,
    num_head_layers=0,
    hidden_dim=512,
    local_epochs=10,
    track_accuracy=False,
    seed={args.seed},
    val_percent=0.0,
    test_percent=0.2,
)
t1 = time.time()
fl_client.log_phase_marker("END_FL_CLIENT")
n_test = len(client.test_embeddings) if client.test_embeddings is not None else 0
print(f"[E5A_DONE] n_train={{len(client.train_embeddings)}} n_test={{n_test}} feat_dim={{client.train_embeddings.shape[1]}} wall_sec={{t1-t0:.4f}}")
"""
            b64 = base64.b64encode(py_snippet.encode("utf-8")).decode("ascii")
            remote_cmd = (
                f"cd ~/research_project/flower_project/federated_learning && "
                f"echo {b64} | base64 -d | {args.pi_python} -u"
            )
            pi_out, exit_code = ssh_run(args.pi_host, args.pi_pass, remote_cmd, timeout=600)

            time.sleep(0.5)
            fnb_proc.send_signal(signal.SIGINT)
            try:
                fnb_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                fnb_proc.kill()
                fnb_proc.wait()

            thermal_after = get_pi_thermal(args.pi_host, args.pi_pass)
            scp_from_pi(
                args.pi_host,
                args.pi_pass,
                "~/research_project/flower_project/fnirsi-usb-power-data-logger/phases.txt",
                phases_path,
            )

            with open(pi_log_path, "w") as f:
                f.write(pi_out.replace("\r\n", "\n"))

            timings = parse_timings_from_log(pi_out)
            energy = parse_energy_phases(fnb_path, phases_path, clock_offset)
            off_s = timings["offline_total"]
            off_j = energy["offline_total"] / 1000.0
            avg_w = (off_j / off_s) if off_s > 0 else 0.0

            thermal_info = {
                "before": thermal_before,
                "after": thermal_after,
            }
            with open(thermal_path, "w") as f:
                json.dump(thermal_info, f, indent=2)

            result = {
                "experiment": "E5a",
                "model": model_key,
                "mode": mode_label,
                "seed": args.seed,
                "exit_code": exit_code,
                "clock_offset_s": clock_offset,
                "timings_s": timings,
                "energy_mJ": energy,
                "offline_energy_J": off_j,
                "avg_offline_power_W": avg_w,
                "thermal": thermal_info,
            }
            with open(result_path, "w") as f:
                json.dump(result, f, indent=2)

            print(
                f"  exit={exit_code} | load={timings['load_base_model']:.2f}s | ext={timings['extract_features']:.2f}s | "
                f"offline={off_s:.2f}s | energy={off_j:.2f}J | avgP={avg_w:.2f}W | "
                f"samples={energy['power_samples']} | after={thermal_after['temp_c']}C ({thermal_after['throttled_hex']})"
            )
            if exit_code != 0 or energy["power_samples"] == 0 or off_j <= 0:
                print(f"ERROR in {model_key} {mode_label}! Check {pi_log_path}", file=sys.stderr)
                sys.exit(1)

            summary_rows.append({
                "model": model_key,
                "mode": mode_label,
                "seed": args.seed,
                "load_s": round(timings["load_base_model"], 3),
                "extract_s": round(timings["extract_features"], 3),
                "offline_total_s": round(off_s, 3),
                "load_J": round(energy["load_base_model"] / 1000.0, 3),
                "extract_J": round(energy["extract_features"] / 1000.0, 3),
                "offline_total_J": round(off_j, 3),
                "avg_offline_power_W": round(avg_w, 3),
                "temp_before_C": thermal_before["temp_c"],
                "temp_after_C": thermal_after["temp_c"],
                "throttled_before": thermal_before["throttled_hex"],
                "throttled_after": thermal_after["throttled_hex"],
                "power_samples": energy["power_samples"],
            })

    summary_csv = os.path.join(e5a_dir, "E5a_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\n[DONE] Saved E5a summary to {summary_csv}")

    capture_pi5_env(
        args.pi_host,
        args.pi_pass,
        args.pi_python,
        os.path.join(RESPONSE_DIR, "env", "pi5_env.txt"),
    )


if __name__ == "__main__":
    main()
