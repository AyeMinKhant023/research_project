#!/usr/bin/env python3
"""
E4: Straggler Test — Pi 5 vs. Slowed MacBook Matching Pi 3B (MobileNetV1, L=0, 10 Rounds)
==========================================================================================
Evaluates heterogeneous synchronous FL when the second client (MacBook) is slowed to
match Raspberry Pi 3B's MobileNetV1 profile:
  - Offline delay: 177.49 s (Table 4 Pi 3B MobileNetV1 offline time)
  - Per-round training time: 1.0105 s/round (Table 4: 40.42 s / 40 rounds)

Separates Pi 5's online communication/idle time into:
  - train_head_s / train_head_J : Pi 5 local SGD head training
  - waiting_s    / waiting_J    : Straggler synchronization wait for MacBook
  - sending_s    / sending_J    : Remaining parameter send/receive + server aggregation time

Runs 10 trials: MobileNetV1, L=0, 10 rounds, 10 epochs, CPU4 & EdgeTPU, seeds [42..46].
"""

import argparse
import csv
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import pexpect

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FL_DIR = os.path.join(PROJECT_ROOT, "flower_project", "federated_learning")
EDGETPU_MODELS_DIR = os.path.join(PROJECT_ROOT, "edgetpu", "retrain-backprop")
RESPONSE_E4_DIR = os.path.join(PROJECT_ROOT, "response", "E4")
MAC_CACHE_DIR = "/tmp/e4_mac_cache"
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
)
from run_e5a_offline import get_pi_thermal, scp_from_pi


def start_straggler_mac_client(
    backbone_key: str,
    seed: int,
    cache_dir: str,
    log_path: str,
    offline_delay: float,
    round_delay: float,
):
    b_info = BACKBONES[backbone_key]
    mac_model_path = os.path.join(EDGETPU_MODELS_DIR, os.path.basename(b_info["cpu_model"]))
    mac_data_dir = os.path.join(FL_DIR, "data", "cifar10", "client2_data")
    mac_cache_path = ensure_mac_client2_cache(backbone_key, cache_dir)

    cmd = [
        os.path.join(PROJECT_ROOT, ".venv", "bin", "python"),
        "-u",
        os.path.join(FL_DIR, "fl_client_Mac.py"),
        "--embedding_extractor_path", mac_model_path,
        "--data_dir", mac_data_dir,
        "--num_classes", "10",
        "--server_address", "127.0.0.1:8080",
        "--num_threads", "4",
        "--num_head_layers", "0",
        "--hidden_dim", str(HIDDEN_DIM),
        "--local_epochs", "10",
        "--seed", str(seed),
        "--val_percent", "0.0",
        "--test_percent", "0.2",
        "--embedding_cache", mac_cache_path,
        "--simulate_offline_delay", str(offline_delay),
        "--simulate_round_delay", str(round_delay),
    ]
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "4"
    env["OMP_NUM_THREADS"] = "4"
    log_fp = open(log_path, "w", buffering=1)
    proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT, env=env)
    return proc, log_fp


def parse_mac_straggler_log(mac_log_path: str):
    with open(mac_log_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    m_conn = re.search(r"\[STRAGGLER\]\s+Mac connecting timestamp=([\d\.]+)", text)
    t_mac_connect = float(m_conn.group(1)) if m_conn else None

    round_fits = {}
    for m in re.finditer(
        r"\[STRAGGLER\]\s+Simulated round delay\s*\|\s*round=(\d+)\s+train_s=([\d\.]+)\s+total_fit_s=([\d\.]+)",
        text,
    ):
        rd = int(m.group(1))
        round_fits[rd] = float(m.group(3))
    return t_mac_connect, round_fits


def parse_e4_phases_and_energy(power_data_path: str, phases_path: str, mac_log_path: str, clock_offset: float) -> dict:
    load_ivs, ext_ivs, train_ivs, online_ivs = [], [], [], []
    cur = {}
    first_load_ts = None
    end_fl_ts = None

    with open(phases_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line.startswith("#phase"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            ts = float(parts[1]) + clock_offset
            mk = parts[2]
            if mk == "START_LOAD_MODEL":
                if first_load_ts is None:
                    first_load_ts = ts
                cur["load"] = ts
            elif mk == "END_LOAD_MODEL" and "load" in cur:
                load_ivs.append((cur.pop("load"), ts))
            elif mk == "START_EXTRACT_FEATURES":
                cur["ext"] = ts
            elif mk == "END_EXTRACT_FEATURES" and "ext" in cur:
                ext_ivs.append((cur.pop("ext"), ts))
            elif mk == "START_FEDERATED_LEARNING":
                cur["online"] = ts
            elif mk == "END_FEDERATED_LEARNING" and "online" in cur:
                online_ivs.append((cur.pop("online"), ts))
                end_fl_ts = ts
            elif mk == "START_TRAIN_HEAD":
                cur["train"] = ts
            elif mk == "END_TRAIN_HEAD" and "train" in cur:
                train_ivs.append((cur.pop("train"), ts))
            elif mk == "END_FL_CLIENT":
                end_fl_ts = ts

    load_ivs.sort()
    ext_ivs.sort()
    train_ivs.sort()
    online_ivs.sort()

    e2e_ivs = [(first_load_ts, end_fl_ts)] if (first_load_ts is not None and end_fl_ts is not None and end_fl_ts >= first_load_ts) else []

    t_mac_connect, mac_round_fits = parse_mac_straggler_log(mac_log_path)

    wait_ivs = []
    initial_wait_s = 0.0
    if online_ivs and train_ivs and t_mac_connect is not None:
        t_online_start = online_ivs[0][0]
        w_end = min(train_ivs[0][0], max(t_online_start, t_mac_connect))
        if w_end > t_online_start:
            wait_ivs.append((t_online_start, w_end))
            initial_wait_s = w_end - t_online_start

    round_wait_s = 0.0
    if online_ivs and train_ivs:
        t_online_end = online_ivs[-1][1]
        for idx, (tr_s, tr_e) in enumerate(train_ivs):
            rd = idx + 1
            pi_tr_dur = tr_e - tr_s
            mac_fit_dur = mac_round_fits.get(rd, 0.0)
            gap_end = train_ivs[idx + 1][0] if (idx + 1) < len(train_ivs) else t_online_end
            raw_wait = max(0.0, mac_fit_dur - pi_tr_dur)
            w_end = min(gap_end, tr_e + raw_wait)
            if w_end > tr_e:
                wait_ivs.append((tr_e, w_end))
                round_wait_s += w_end - tr_e

    wait_ivs.sort()

    def dur_sum(ivs):
        return sum(max(0.0, b - a) for a, b in ivs)

    def overlap_fraction(t0: float, t1: float, ivs) -> float:
        if t1 <= t0:
            return 0.0
        tot = 0.0
        for a, b in ivs:
            if b <= t0:
                continue
            if a >= t1:
                break
            ov = min(t1, b) - max(t0, a)
            if ov > 0.0:
                tot += ov
        return tot

    buckets = {
        "load": load_ivs,
        "ext": ext_ivs,
        "train": train_ivs,
        "online": online_ivs,
        "e2e": e2e_ivs,
        "wait": wait_ivs,
    }
    e_mJ = {k: 0.0 for k in buckets}
    sample_count = 0
    prev_t = None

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
                    for k, ivs in buckets.items():
                        ov = overlap_fraction(t_start, t_end, ivs)
                        if ov > 0.0:
                            e_mJ[k] += p * ov * 1000.0
            prev_t = t

    load_s = dur_sum(load_ivs)
    ext_s = dur_sum(ext_ivs)
    offline_s = load_s + ext_s
    train_s = dur_sum(train_ivs)
    online_s = dur_sum(online_ivs)
    e2e_s = dur_sum(e2e_ivs)
    waiting_s = dur_sum(wait_ivs)
    total_comm_wait_s = max(0.0, online_s - train_s)
    sending_s = max(0.0, total_comm_wait_s - waiting_s)

    load_J = e_mJ["load"] / 1000.0
    ext_J = e_mJ["ext"] / 1000.0
    offline_J = load_J + ext_J
    train_J = e_mJ["train"] / 1000.0
    online_J = e_mJ["online"] / 1000.0
    e2e_J = e_mJ["e2e"] / 1000.0
    waiting_J = e_mJ["wait"] / 1000.0
    sending_J = max(0.0, online_J - train_J - waiting_J)

    return {
        "num_rounds_observed": len(train_ivs),
        "load_s": load_s,
        "extract_s": ext_s,
        "offline_s": offline_s,
        "train_head_s": train_s,
        "sending_s": sending_s,
        "waiting_s": waiting_s,
        "initial_wait_s": initial_wait_s,
        "round_wait_s": round_wait_s,
        "online_total_s": online_s,
        "e2e_s": e2e_s,
        "load_J": load_J,
        "extract_J": ext_J,
        "offline_J": offline_J,
        "train_head_J": train_J,
        "sending_J": sending_J,
        "waiting_J": waiting_J,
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
    parser = argparse.ArgumentParser(description="E4: Straggler Test (Pi 5 vs. slowed MacBook matching Pi 3B)")
    parser.add_argument("--pi_host", default="ayeminkhant@172.20.10.4")
    parser.add_argument("--pi_pass", default=DEFAULT_PI_PASS)
    parser.add_argument("--pi_python", default=DEFAULT_PI_PYTHON)
    parser.add_argument("--offline_delay", type=float, default=177.49)
    parser.add_argument("--round_delay", type=float, default=1.0105)
    parser.add_argument("--num_rounds", type=int, default=10)
    parser.add_argument("--num_seeds", type=int, default=5)
    parser.add_argument("--ssh_timeout", type=int, default=900)
    args = parser.parse_args()

    if not check_fnb58_connected():
        print("ERROR: FNIRSI FNB58 not detected via HID!", file=sys.stderr)
        sys.exit(1)

    model_key = "mobilenet"
    cfg = BACKBONES[model_key]
    pi_ip = args.pi_host.split("@")[-1]
    mac_ip = detect_local_ip_for_peer(pi_ip)
    server_address = f"{mac_ip}:8080"
    print(
        f"E4 Config: pi_host={args.pi_host} | server={server_address} | model={model_key} | "
        f"rounds={args.num_rounds} | mac_offline={args.offline_delay}s | mac_round={args.round_delay}s"
    )

    os.makedirs(RESPONSE_E4_DIR, exist_ok=True)
    os.makedirs(MAC_CACHE_DIR, exist_ok=True)
    raw_dir = os.path.join(RESPONSE_E4_DIR, model_key, "raw_logs_E4")
    os.makedirs(raw_dir, exist_ok=True)

    # Pre-populate Mac Client 2 embeddings before FNB58 trials
    ensure_mac_client2_cache(model_key, MAC_CACHE_DIR)

    venv_py = os.path.join(PROJECT_ROOT, ".venv", "bin", "python")
    fnb_script = os.path.join(SCRIPT_DIR, "fnb58_mac_logger.py")

    all_rows = []
    for mode_label, model_path_key in [("CPU4", "cpu_model"), ("EdgeTPU", "edgetpu_model")]:
        for run_idx in range(1, args.num_seeds + 1):
            seed = SEEDS[run_idx - 1]
            stem = f"{mode_label}_L0_R{args.num_rounds}_straggler_run{run_idx}_seed{seed}"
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
                    if cached.get("power_samples", 0) > 0 and cached.get("num_rounds_observed") == args.num_rounds:
                        print(f"⏭️  [RESUME] Skipping completed {stem}", flush=True)
                        all_rows.append(cached)
                        continue
                except Exception:
                    pass

            last_err = None
            for attempt in range(1, 4):
                print(f"\n=== E4 [{attempt}/3]: {model_key} | {mode_label} | R={args.num_rounds} | run {run_idx} (seed={seed}) ===", flush=True)
                server_proc, server_fp = None, None
                mac_proc, mac_fp = None, None
                fnb_proc = None
                child = None
                try:
                    clock_offset = measure_clock_offset(args.pi_host, args.pi_pass)
                    thermal_before = get_pi_thermal(args.pi_host, args.pi_pass)

                    server_proc, server_fp = start_flower_server_for_trial(
                        num_rounds=args.num_rounds,
                        min_clients=2,
                        seed=seed,
                        hidden_dim=HIDDEN_DIM,
                        num_classes=10,
                        log_path=server_log_path,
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
                        f"--local_epochs 10 "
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
                            # Launch slowed MacBook straggler at the same moment Pi 5 starts
                            mac_proc, mac_fp = start_straggler_mac_client(
                                backbone_key=model_key,
                                seed=seed,
                                cache_dir=MAC_CACHE_DIR,
                                log_path=mac_log_path,
                                offline_delay=args.offline_delay,
                                round_delay=args.round_delay,
                            )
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

                    if mac_proc is not None:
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
                    metrics = parse_e4_phases_and_energy(fnb_path, phases_path, mac_log_path, clock_offset)

                    if metrics["power_samples"] == 0 or metrics["num_rounds_observed"] != args.num_rounds or metrics["e2e_J"] <= 0:
                        raise RuntimeError(
                            f"Incomplete E4 capture: samples={metrics['power_samples']} rounds={metrics['num_rounds_observed']} e2e_J={metrics['e2e_J']:.3f}"
                        )

                    avg_power_W = metrics["e2e_J"] / metrics["e2e_s"] if metrics["e2e_s"] > 0 else 0.0
                    thermal_info = {"before": thermal_before, "after": thermal_after}
                    with open(thermal_path, "w") as tf:
                        json.dump(thermal_info, tf, indent=2)

                    row = {
                        "model": model_key,
                        "mode": mode_label,
                        "rounds": args.num_rounds,
                        "run_idx": run_idx,
                        "seed": seed,
                        "clock_offset_s": round(clock_offset, 4),
                        "num_rounds_observed": metrics["num_rounds_observed"],
                        "load_s": round(timings["load_base_model"], 3),
                        "extract_s": round(timings["extract_features"], 3),
                        "offline_s": round(metrics["offline_s"], 3),
                        "train_head_s": round(metrics["train_head_s"], 3),
                        "sending_s": round(metrics["sending_s"], 3),
                        "waiting_s": round(metrics["waiting_s"], 3),
                        "initial_wait_s": round(metrics["initial_wait_s"], 3),
                        "round_wait_s": round(metrics["round_wait_s"], 3),
                        "online_total_s": round(metrics["online_total_s"], 3),
                        "e2e_s": round(metrics["e2e_s"], 3),
                        "offline_J": round(metrics["offline_J"], 3),
                        "train_head_J": round(metrics["train_head_J"], 3),
                        "sending_J": round(metrics["sending_J"], 3),
                        "waiting_J": round(metrics["waiting_J"], 3),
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
                        f"send={row['sending_s']}s ({row['sending_J']}J) | "
                        f"wait={row['waiting_s']}s [init={row['initial_wait_s']}s, rds={row['round_wait_s']}s] ({row['waiting_J']}J) | "
                        f"e2e={row['e2e_s']}s ({row['e2e_J']}J)",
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

    all_csv = os.path.join(RESPONSE_E4_DIR, "E4_all_runs.csv")
    with open(all_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    grouped = {}
    for r in all_rows:
        grouped.setdefault(r["mode"], []).append(r)

    cpu_grp = grouped.get("CPU4", [])
    cpu_e2e_s = statistics.mean([x["e2e_s"] for x in cpu_grp]) if cpu_grp else 0.0
    cpu_e2e_J = statistics.mean([x["e2e_J"] for x in cpu_grp]) if cpu_grp else 0.0

    summary_rows = []
    for mode_label in ["CPU4", "EdgeTPU"]:
        grp = grouped.get(mode_label, [])
        if not grp:
            continue
        m_s = statistics.mean([x["e2e_s"] for x in grp])
        m_J = statistics.mean([x["e2e_J"] for x in grp])
        sp = (cpu_e2e_s / m_s) if (mode_label == "EdgeTPU" and m_s > 0) else None
        er = (cpu_e2e_J / m_J) if (mode_label == "EdgeTPU" and m_J > 0) else None
        summary_rows.append({
            "model": model_key,
            "mode": mode_label,
            "offline_s": fmt_ms([x["offline_s"] for x in grp]),
            "train_head_s": fmt_ms([x["train_head_s"] for x in grp]),
            "sending_s": fmt_ms([x["sending_s"] for x in grp]),
            "waiting_s": fmt_ms([x["waiting_s"] for x in grp]),
            "online_total_s": fmt_ms([x["online_total_s"] for x in grp]),
            "e2e_s": fmt_ms([x["e2e_s"] for x in grp]),
            "offline_J": fmt_ms([x["offline_J"] for x in grp]),
            "train_head_J": fmt_ms([x["train_head_J"] for x in grp]),
            "sending_J": fmt_ms([x["sending_J"] for x in grp]),
            "waiting_J": fmt_ms([x["waiting_J"] for x in grp]),
            "online_total_J": fmt_ms([x["online_total_J"] for x in grp]),
            "e2e_J": fmt_ms([x["e2e_J"] for x in grp]),
            "avg_power_W": fmt_ms([x["avg_power_W"] for x in grp]),
            "speedup": f"{sp:.2f}x" if sp else "-",
            "energy_reduction": f"{er:.2f}x" if er else "-",
            "max_temp_C": max(x["temp_after_C"] for x in grp if x["temp_after_C"] is not None),
            "throttled_flags": ",".join(sorted(set(str(x["throttled_after"]) for x in grp))),
        })

    summary_csv = os.path.join(RESPONSE_E4_DIR, "E4_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    md_path = os.path.join(RESPONSE_E4_DIR, "E4_summary.md")
    with open(md_path, "w") as f:
        f.write("# E4: Straggler Impact — Pi 5 vs. Slowed MacBook Matching Pi 3B (MobileNetV1, L=0, 10 Rounds)\n\n")
        f.write("## Experimental Setup\n")
        f.write(f"- **Client 1 (Fast Board):** Raspberry Pi 5 (MobileNetV1, `CPU4` vs. `EdgeTPU` USB 3.0 `5000M`, `OPENBLAS_NUM_THREADS=1`)\n")
        f.write(f"- **Client 2 (Simulated Pi 3B Straggler):** MacBook slowed to match Pi 3B MobileNetV1 (`--simulate_offline_delay {args.offline_delay}s`, `--simulate_round_delay {args.round_delay}s/round`)\n")
        f.write("- **FL Protocol:** `10` rounds, `10` local epochs/round, `L = 0`, `5` seeds (`42–46`, Mean ± Std)\n")
        f.write("- **Code Split:** Communication/idle interval explicitly separated into **Sending Time** (`sending_s`) vs. **Straggler Waiting Time** (`waiting_s`)\n\n")

        f.write("## Pi 5 Execution Time Breakdown (s)\n\n")
        f.write("| Mode | Offline (s) | Head Train (s) | Sending (s) | Waiting (s) | Online Total (s) | End-to-End (s) | Speedup |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for sr in summary_rows:
            f.write(
                f"| `{sr['mode']}` | {sr['offline_s']} | {sr['train_head_s']} | {sr['sending_s']} | **{sr['waiting_s']}** | "
                f"{sr['online_total_s']} | **{sr['e2e_s']}** | {sr['speedup']} |\n"
            )
        f.write("\n## Pi 5 Energy Breakdown (J) & Thermal Telemetry\n\n")
        f.write("| Mode | Offline (J) | Head Train (J) | Sending (J) | Waiting (J) | Online Total (J) | End-to-End (J) | Avg Power (W) | Energy Red. | Max Temp / Throttled |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for sr in summary_rows:
            f.write(
                f"| `{sr['mode']}` | {sr['offline_J']} | {sr['train_head_J']} | {sr['sending_J']} | **{sr['waiting_J']}** | "
                f"{sr['online_total_J']} | **{sr['e2e_J']}** | {sr['avg_power_W']} | {sr['energy_reduction']} | `{sr['max_temp_C']}°C` (`{sr['throttled_flags']}`) |\n"
            )
        f.write("\n## Raw Files\n")
        f.write("- All 10 runs CSV: [`E4_all_runs.csv`](./E4_all_runs.csv)\n")
        f.write("- Aggregated summary CSV: [`E4_summary.csv`](./E4_summary.csv)\n")
        f.write("- Raw logs & FNB58 traces: [`mobilenet/raw_logs_E4/`](./mobilenet/raw_logs_E4/)\n")

    print(f"\n[DONE] Saved E4 summary CSV ({summary_csv}) and Markdown ({md_path})")


if __name__ == "__main__":
    main()
