#!/usr/bin/env python3
"""
E3: Local Epochs Energy Consumption Benchmark (L = 0, 1 Round, 1 & 5 Epochs)
===========================================================================
Runs 2-client (Pi 5 + MacBook) full FL runs (offline extraction + 1 online
round with FedAvg) on Raspberry Pi 5 for:
  - Backbones: MobileNetV1 & InceptionV3
  - Modes: CPU4 (4 cores) & EdgeTPU (USB 3.0)
  - Head depth: L = 0 (linear softmax)
  - Local epochs: 1 and 5
  - Seeds: [42, 43, 44, 45, 46] (40 runs total)

Captures FNIRSI FNB58 100 Hz energy, per-phase runtime breakdown, and
pre/post thermal/throttling telemetry into response/E3/.
"""

import argparse
import csv
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
import pexpect

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
RESPONSE_E3_DIR = os.path.join(PROJECT_ROOT, "response", "E3")
MAC_CACHE_DIR = "/tmp/e3_mac_cache"
sys.path.insert(0, SCRIPT_DIR)

from run_cifar10_v2_benchmarks import (
    BACKBONES,
    DEFAULT_DATA_DIR,
    DEFAULT_PI_PASS,
    DEFAULT_PI_PYTHON,
    HIDDEN_DIM,
    check_fnb58_connected,
    detect_local_ip_for_peer,
    measure_clock_offset,
    parse_timings_from_log,
)
from run_deterministic_accuracy_v2 import (
    SEEDS,
    ensure_mac_client2_cache,
    kill_port_8080,
    start_flower_server_for_trial,
    start_mac_second_client,
)
from run_e5a_offline import get_pi_thermal, scp_from_pi


def parse_full_e3_phases(power_data_path: str, phases_path: str, clock_offset: float = 0.0) -> dict:
    """Integrates FNB58 power samples P = V * I over all offline & online phase intervals."""
    markers = {}
    pairs = {
        "load": ("START_LOAD_MODEL", "END_LOAD_MODEL"),
        "extract": ("START_EXTRACT_FEATURES", "END_EXTRACT_FEATURES"),
        "train_head": ("START_TRAIN_HEAD", "END_TRAIN_HEAD"),
        "online_total": ("START_FEDERATED_LEARNING", "END_FEDERATED_LEARNING"),
        "e2e_total": ("START_FL_CLIENT", "END_FL_CLIENT"),
    }
    starts = {}
    intervals = {k: [] for k in pairs}
    first_load_ts = None
    end_fl_ts = None

    if os.path.exists(phases_path):
        with open(phases_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line.startswith("#phase"):
                    continue
                parts = line.split()
                if len(parts) < 3:
                    continue
                ts = float(parts[1]) + clock_offset
                marker = parts[2]
                markers[marker] = ts
                if marker == "START_LOAD_MODEL" and first_load_ts is None:
                    first_load_ts = ts
                if marker in ("END_FL_CLIENT", "END_FEDERATED_LEARNING"):
                    end_fl_ts = ts
                for key, (s_tok, e_tok) in pairs.items():
                    if marker == s_tok:
                        starts[key] = ts
                    elif marker == e_tok and key in starts:
                        intervals[key].append((starts.pop(key), ts))

    if not intervals["e2e_total"] and first_load_ts is not None and end_fl_ts is not None and end_fl_ts >= first_load_ts:
        intervals["e2e_total"].append((first_load_ts, end_fl_ts))

    for k in intervals:
        intervals[k].sort()

    def dur_sum(iv_list):
        return sum(max(0.0, b - a) for a, b in iv_list)

    def overlap_fraction(t0: float, t1: float, iv_list) -> float:
        if t1 <= t0:
            return 0.0
        tot = 0.0
        for a, b in iv_list:
            if b <= t0:
                continue
            if a >= t1:
                break
            ov = min(t1, b) - max(t0, a)
            if ov > 0.0:
                tot += ov
        return tot

    energies_mJ = {k: 0.0 for k in pairs}
    sample_count = 0
    prev_t = None

    if os.path.exists(power_data_path):
        with open(power_data_path, "r") as f:
            for line in f:
                if line.startswith("timestamp") or line.startswith("#") or not line.strip():
                    continue
                parts = line.split()
                if len(parts) < 4:
                    continue
                try:
                    t = float(parts[0])
                    v = float(parts[2])
                    i = float(parts[3])
                    p = v * i
                except ValueError:
                    continue

                sample_count += 1
                if prev_t is not None:
                    dt = t - prev_t
                    if 0.0 < dt < 0.5:
                        t_start, t_end = prev_t, t
                    elif dt <= 0.0:
                        t_start, t_end = t - 0.01, t
                    else:
                        t_start, t_end = None, None

                    if t_start is not None:
                        for k, iv_list in intervals.items():
                            ov = overlap_fraction(t_start, t_end, iv_list)
                            if ov > 0.0:
                                energies_mJ[k] += p * ov * 1000.0
                prev_t = t

    load_s = dur_sum(intervals["load"])
    ext_s = dur_sum(intervals["extract"])
    train_s = dur_sum(intervals["train_head"])
    online_s = dur_sum(intervals["online_total"])
    e2e_s = dur_sum(intervals["e2e_total"])
    comm_s = max(0.0, online_s - train_s)

    load_J = energies_mJ["load"] / 1000.0
    ext_J = energies_mJ["extract"] / 1000.0
    train_J = energies_mJ["train_head"] / 1000.0
    online_J = energies_mJ["online_total"] / 1000.0
    e2e_J = energies_mJ["e2e_total"] / 1000.0
    comm_J = max(0.0, online_J - train_J)

    return {
        "load_s": load_s,
        "extract_s": ext_s,
        "offline_s": load_s + ext_s,
        "train_head_s": train_s,
        "comm_s": comm_s,
        "online_total_s": online_s,
        "e2e_s": e2e_s,
        "load_J": load_J,
        "extract_J": ext_J,
        "offline_J": load_J + ext_J,
        "train_head_J": train_J,
        "comm_J": comm_J,
        "online_total_J": online_J,
        "e2e_J": e2e_J,
        "power_samples": sample_count,
    }


def fmt_ms(vals) -> str:
    if not vals:
        return "0.00 ± 0.00"
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.2f} ± {s:.2f}"


def main():
    parser = argparse.ArgumentParser(description="E3: 1-round 2-client FNB58 energy benchmark for 1 and 5 local epochs")
    parser.add_argument("--pi_host", default="ayeminkhant@172.20.10.4")
    parser.add_argument("--pi_pass", default=DEFAULT_PI_PASS)
    parser.add_argument("--pi_python", default=DEFAULT_PI_PYTHON)
    parser.add_argument("--models", nargs="+", default=["mobilenet", "inception_v3"], choices=list(BACKBONES.keys()))
    parser.add_argument("--epochs", type=int, nargs="+", default=[1, 5])
    parser.add_argument("--num_seeds", type=int, default=5)
    parser.add_argument("--ssh_timeout", type=int, default=900)
    args = parser.parse_args()

    if not check_fnb58_connected():
        print("ERROR: FNIRSI FNB58 not detected via HID!", file=sys.stderr)
        sys.exit(1)

    pi_ip = args.pi_host.split("@")[-1]
    mac_ip = detect_local_ip_for_peer(pi_ip)
    server_address = f"{mac_ip}:8080"
    print(f"E3 Config: pi_host={args.pi_host} | server_address={server_address} | models={args.models} | epochs={args.epochs} | seeds={SEEDS[:args.num_seeds]}")

    venv_py = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
    fnb_script = os.path.join(SCRIPT_DIR, "fnb58_mac_logger.py")
    os.makedirs(RESPONSE_E3_DIR, exist_ok=True)
    os.makedirs(MAC_CACHE_DIR, exist_ok=True)

    all_rows = []
    for model_key in args.models:
        cfg = BACKBONES[model_key]
        raw_dir = os.path.join(RESPONSE_E3_DIR, model_key, "raw_logs_E3")
        os.makedirs(raw_dir, exist_ok=True)

        # Pre-populate Mac Client 2 embeddings cache outside response/ before FNB58 starts
        ensure_mac_client2_cache(model_key, MAC_CACHE_DIR)

        for epochs in args.epochs:
            for mode_label, model_path_key in [("CPU4", "cpu_model"), ("EdgeTPU", "edgetpu_model")]:
                for run_idx in range(1, args.num_seeds + 1):
                    seed = SEEDS[run_idx - 1]
                    stem = f"{mode_label}_L0_E{epochs}_run{run_idx}_seed{seed}"
                    fnb_path = os.path.join(raw_dir, f"{stem}_fnb58.txt")
                    phases_path = os.path.join(raw_dir, f"{stem}_phases.txt")
                    pi_log_path = os.path.join(raw_dir, f"{stem}_pi_log.txt")
                    mac_log_path = os.path.join(raw_dir, f"{stem}_mac_log.txt")
                    server_log_path = os.path.join(raw_dir, f"{stem}_server.log")
                    thermal_path = os.path.join(raw_dir, f"{stem}_thermal.json")
                    result_path = os.path.join(raw_dir, f"{stem}_result.json")

                    if os.path.exists(result_path):
                        try:
                            with open(result_path, "r") as f:
                                cached = json.load(f)
                            if cached.get("power_samples", 0) > 0 and cached.get("e2e_J", 0) > 0:
                                print(f"⏭️  [RESUME] Skipping completed {model_key} | {stem}", flush=True)
                                all_rows.append(cached)
                                continue
                        except Exception:
                            pass

                    if model_key == "inception_v3" and mode_label == "CPU4" and run_idx > 1:
                        print("  ⏳ Cooling down Pi 5 for 15s before next InceptionV3 CPU4 run...", flush=True)
                        time.sleep(15)

                    last_err = None
                    for attempt in range(1, 4):
                        print(f"\n=== E3 [{attempt}/3]: {model_key} | {mode_label} | E={epochs} | run {run_idx} (seed={seed}) ===", flush=True)
                        server_proc, server_fp = None, None
                        mac_proc, mac_fp = None, None
                        fnb_proc = None
                        child = None
                        try:
                            clock_offset = measure_clock_offset(args.pi_host, args.pi_pass)
                            thermal_before = get_pi_thermal(args.pi_host, args.pi_pass)

                            server_proc, server_fp = start_flower_server_for_trial(
                                num_rounds=1,
                                min_clients=2,
                                seed=seed,
                                hidden_dim=HIDDEN_DIM,
                                num_classes=10,
                                log_path=server_log_path,
                            )

                            mac_args = SimpleNamespace(
                                num_classes=10,
                                hidden_dim=HIDDEN_DIM,
                                local_epochs=epochs,
                            )
                            mac_proc, mac_fp = start_mac_second_client(
                                backbone_key=model_key,
                                num_layers=0,
                                seed=seed,
                                args=mac_args,
                                raw_dir=MAC_CACHE_DIR,
                                log_path=mac_log_path,
                            )

                            fnb_proc = subprocess.Popen(
                                [venv_py, fnb_script, "--output", fnb_path],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE,
                            )
                            time.sleep(1.5)

                            pi_cmd = (
                                f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 {args.pi_python} -u fl_client.py "
                                f"--embedding_extractor_path {cfg[model_path_key]} "
                                f"--data_dir {DEFAULT_DATA_DIR} "
                                f"--num_classes 10 "
                                f"--server_address {server_address} "
                                f"--num_threads 4 "
                                f"--num_head_layers 0 "
                                f"--hidden_dim {HIDDEN_DIM} "
                                f"--local_epochs {epochs} "
                                f"--seed {seed} "
                                f"--val_percent 0.0 "
                                f"--test_percent 0.2"
                            )

                            with open(pi_log_path, "w", encoding="utf-8", errors="replace", buffering=1) as log_fp:
                                child = pexpect.spawn(
                                    "ssh",
                                    [
                                        "-o", "StrictHostKeyChecking=no",
                                        "-o", "ConnectTimeout=15",
                                        "-o", "ServerAliveInterval=15",
                                        "-o", "ServerAliveCountMax=3",
                                        args.pi_host,
                                        f"cd ~/research_project/flower_project/federated_learning && {pi_cmd}",
                                    ],
                                    timeout=args.ssh_timeout,
                                    encoding="utf-8",
                                    codec_errors="replace",
                                )
                                child.logfile_read = log_fp
                                idx = child.expect(["[pP]assword:", pexpect.EOF, pexpect.TIMEOUT])
                                if idx == 0:
                                    child.sendline(args.pi_pass)
                                    t0 = time.time()
                                    while True:
                                        if time.time() - t0 > args.ssh_timeout:
                                            raise TimeoutError(f"Pi 5 SSH timed out after {args.ssh_timeout}s")
                                        r_idx = child.expect([pexpect.EOF, pexpect.TIMEOUT], timeout=5)
                                        if r_idx == 0:
                                            break
                                        if mac_proc.poll() is not None and mac_proc.returncode != 0:
                                            raise RuntimeError(f"Mac Client 2 exited early ({mac_proc.returncode})")
                                        if server_proc.poll() is not None and server_proc.returncode != 0:
                                            raise RuntimeError(f"Flower server exited early ({server_proc.returncode})")
                                child.close()
                                if child.exitstatus not in (0, None):
                                    raise RuntimeError(f"Pi 5 SSH exited with code {child.exitstatus}")

                            time.sleep(0.5)
                            fnb_proc.send_signal(signal.SIGINT)
                            try:
                                fnb_proc.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                fnb_proc.kill()
                                fnb_proc.wait()
                            fnb_proc = None

                            try:
                                mac_proc.wait(timeout=20)
                            except Exception:
                                mac_proc.kill()
                            try:
                                server_proc.wait(timeout=15)
                            except Exception:
                                server_proc.terminate()
                            kill_port_8080()

                            thermal_after = get_pi_thermal(args.pi_host, args.pi_pass)
                            scp_ok = scp_from_pi(
                                args.pi_host,
                                args.pi_pass,
                                "~/research_project/flower_project/fnirsi-usb-power-data-logger/phases.txt",
                                phases_path,
                            )
                            if not scp_ok:
                                raise RuntimeError("Failed to SCP phases.txt from Pi 5")

                            with open(pi_log_path, "r", encoding="utf-8", errors="replace") as lf:
                                pi_out = lf.read()
                            timings = parse_timings_from_log(pi_out)
                            metrics = parse_full_e3_phases(fnb_path, phases_path, clock_offset)

                            if metrics["power_samples"] == 0 or metrics["e2e_J"] <= 0 or metrics["train_head_s"] <= 0:
                                raise RuntimeError(
                                    f"Incomplete capture: samples={metrics['power_samples']} e2e_J={metrics['e2e_J']:.3f} train_s={metrics['train_head_s']:.3f}"
                                )

                            avg_power_W = metrics["e2e_J"] / metrics["e2e_s"] if metrics["e2e_s"] > 0 else 0.0
                            thermal_info = {"before": thermal_before, "after": thermal_after}
                            with open(thermal_path, "w") as tf:
                                json.dump(thermal_info, tf, indent=2)

                            row = {
                                "model": model_key,
                                "mode": mode_label,
                                "epochs": epochs,
                                "run_idx": run_idx,
                                "seed": seed,
                                "clock_offset_s": round(clock_offset, 4),
                                "load_s": round(timings["load_base_model"], 3),
                                "extract_s": round(timings["extract_features"], 3),
                                "offline_s": round(metrics["offline_s"], 3),
                                "train_head_s": round(timings["train_header"], 3),
                                "comm_s": round(metrics["comm_s"], 3),
                                "online_total_s": round(metrics["online_total_s"], 3),
                                "e2e_s": round(metrics["e2e_s"], 3),
                                "load_J": round(metrics["load_J"], 3),
                                "extract_J": round(metrics["extract_J"], 3),
                                "offline_J": round(metrics["offline_J"], 3),
                                "train_head_J": round(metrics["train_head_J"], 3),
                                "comm_J": round(metrics["comm_J"], 3),
                                "online_total_J": round(metrics["online_total_J"], 3),
                                "e2e_J": round(metrics["e2e_J"], 3),
                                "avg_power_W": round(avg_power_W, 3),
                                "temp_before_C": thermal_before["temp_c"],
                                "temp_after_C": thermal_after["temp_c"],
                                "throttled_before": thermal_before["throttled_hex"],
                                "throttled_after": thermal_after["throttled_hex"],
                                "power_samples": metrics["power_samples"],
                            }
                            with open(result_path, "w") as rf:
                                json.dump(row, rf, indent=2)

                            print(
                                f"  ✅ offline={row['offline_s']}s ({row['offline_J']}J) | "
                                f"head={row['train_head_s']}s ({row['train_head_J']}J) | "
                                f"comm={row['comm_s']}s ({row['comm_J']}J) | "
                                f"e2e={row['e2e_s']}s ({row['e2e_J']}J) | "
                                f"T_after={row['temp_after_C']}C ({row['throttled_after']})",
                                flush=True,
                            )
                            all_rows.append(row)
                            last_err = None
                            break
                        except Exception as e:
                            last_err = e
                            print(f"  ⚠️ Attempt {attempt}/3 failed: {e}", flush=True)
                            time.sleep(5)
                        finally:
                            if child is not None:
                                try:
                                    child.close()
                                except Exception:
                                    pass
                            if fnb_proc is not None and fnb_proc.poll() is None:
                                try:
                                    fnb_proc.send_signal(signal.SIGINT)
                                    fnb_proc.wait(timeout=5)
                                except Exception:
                                    fnb_proc.kill()
                            if mac_proc is not None and mac_proc.poll() is None:
                                mac_proc.kill()
                            if mac_fp is not None:
                                mac_fp.close()
                            if server_proc is not None and server_proc.poll() is None:
                                server_proc.terminate()
                            if server_fp is not None:
                                server_fp.close()
                            kill_port_8080()

                    if last_err is not None:
                        raise last_err

    # Export all 40 runs CSV
    all_csv = os.path.join(RESPONSE_E3_DIR, "E3_all_runs.csv")
    with open(all_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n[DONE] Saved {len(all_rows)} runs to {all_csv}")

    # Export aggregated summary CSV & Markdown
    summary_rows = []
    grouped = {}
    for r in all_rows:
        grouped.setdefault((r["model"], r["epochs"], r["mode"]), []).append(r)

    for model_key in args.models:
        for epochs in args.epochs:
            cpu_grp = grouped.get((model_key, epochs, "CPU4"), [])
            etpu_grp = grouped.get((model_key, epochs, "EdgeTPU"), [])
            cpu_e2e_s = statistics.mean([x["e2e_s"] for x in cpu_grp]) if cpu_grp else 0.0
            cpu_e2e_J = statistics.mean([x["e2e_J"] for x in cpu_grp]) if cpu_grp else 0.0

            for mode_label in ["CPU4", "EdgeTPU"]:
                grp = grouped.get((model_key, epochs, mode_label), [])
                if not grp:
                    continue
                m_s = statistics.mean([x["e2e_s"] for x in grp])
                m_J = statistics.mean([x["e2e_J"] for x in grp])
                sp = (cpu_e2e_s / m_s) if (mode_label == "EdgeTPU" and m_s > 0) else None
                er = (cpu_e2e_J / m_J) if (mode_label == "EdgeTPU" and m_J > 0) else None
                summary_rows.append({
                    "model": model_key,
                    "epochs": epochs,
                    "mode": mode_label,
                    "offline_s": fmt_ms([x["offline_s"] for x in grp]),
                    "train_head_s": fmt_ms([x["train_head_s"] for x in grp]),
                    "comm_s": fmt_ms([x["comm_s"] for x in grp]),
                    "e2e_s": fmt_ms([x["e2e_s"] for x in grp]),
                    "offline_J": fmt_ms([x["offline_J"] for x in grp]),
                    "train_head_J": fmt_ms([x["train_head_J"] for x in grp]),
                    "comm_J": fmt_ms([x["comm_J"] for x in grp]),
                    "e2e_J": fmt_ms([x["e2e_J"] for x in grp]),
                    "avg_power_W": fmt_ms([x["avg_power_W"] for x in grp]),
                    "speedup": f"{sp:.2f}x" if sp else "-",
                    "energy_reduction": f"{er:.2f}x" if er else "-",
                    "max_temp_C": max(x["temp_after_C"] for x in grp if x["temp_after_C"] is not None),
                    "throttled_flags": ",".join(sorted(set(str(x["throttled_after"]) for x in grp))),
                })

    summary_csv = os.path.join(RESPONSE_E3_DIR, "E3_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md_path = os.path.join(RESPONSE_E3_DIR, "E3_summary.md")
    with open(md_path, "w") as f:
        f.write("# E3: Energy & Runtime With 1 and 5 Local Epochs (L = 0, 1 FL Round)\n\n")
        f.write("## Experimental Setup\n")
        f.write("- **Device:** Raspberry Pi 5 (headless, Coral Edge TPU on USB 3.0 `5000M`, `OPENBLAS_NUM_THREADS=1`) + MacBook Client 2\n")
        f.write("- **Protocol:** CIFAR-10 `80-20` split (`2,000` train / `500` test per client), `L = 0` linear head, **1 FL round** full run (offline extraction + 1 online round), **1 & 5 local epochs**, `5` seeds (`42–46`, Mean ± Std)\n")
        f.write("- **Energy Meter:** FNIRSI FNB58 (~100 Hz) + pre/post `vcgencmd` thermal/throttling\n\n")

        for model_key, title in [("mobilenet", "MobileNetV1"), ("inception_v3", "InceptionV3")]:
            f.write(f"## {title}\n\n")
            f.write("| Epochs | Mode | Offline (s) | Head Train (s) | Comm (s) | End-to-End (s) | Offline (J) | Head Train (J) | Comm (J) | End-to-End (J) | Avg Power (W) | Speedup | Energy Red. | Max Temp / Throttled |\n")
            f.write("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
            for sr in summary_rows:
                if sr["model"] != model_key:
                    continue
                f.write(
                    f"| `{sr['epochs']}` | `{sr['mode']}` | {sr['offline_s']} | {sr['train_head_s']} | {sr['comm_s']} | **{sr['e2e_s']}** | "
                    f"{sr['offline_J']} | {sr['train_head_J']} | {sr['comm_J']} | **{sr['e2e_J']}** | "
                    f"{sr['avg_power_W']} | {sr['speedup']} | {sr['energy_reduction']} | `{sr['max_temp_C']}°C` (`{sr['throttled_flags']}`) |\n"
                )
            f.write("\n")

        f.write("## Raw Files\n")
        f.write("- All 40 individual runs CSV: [`E3_all_runs.csv`](./E3_all_runs.csv)\n")
        f.write("- Aggregated summary CSV: [`E3_summary.csv`](./E3_summary.csv)\n")
        for model_key in args.models:
            f.write(f"- {model_key} raw logs & FNB58 traces: [`{model_key}/raw_logs_E3/`](./{model_key}/raw_logs_E3/)\n")

    print(f"[DONE] Saved E3 summary CSV ({summary_csv}) and Markdown ({md_path})")


if __name__ == "__main__":
    main()
