# E4: Straggler Impact — Pi 5 vs. Slowed MacBook Matching Pi 3B (MobileNetV1, L=0, 10 Rounds)

## Experimental Setup
- **Client 1 (Fast Board):** Raspberry Pi 5 (MobileNetV1, `CPU4` vs. `EdgeTPU` USB 3.0 `5000M`, `OPENBLAS_NUM_THREADS=1`)
- **Client 2 (Simulated Pi 3B Straggler):** MacBook slowed to match Pi 3B MobileNetV1 (`--simulate_offline_delay 177.49s`, `--simulate_round_delay 1.0105s/round`)
- **FL Protocol:** `10` rounds, `10` local epochs/round, `L = 0`, `5` seeds (`42–46`, Mean ± Std)
- **Code Split:** Communication/idle interval explicitly separated into **Sending Time** (`sending_s`) vs. **Straggler Waiting Time** (`waiting_s`)

## Pi 5 Execution Time Breakdown (s)

| Mode | Offline (s) | Head Train (s) | Sending (s) | Waiting (s) | Online Total (s) | End-to-End (s) | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CPU4` | 25.59 ± 0.09 | 1.16 ± 0.01 | 0.63 ± 0.17 | **160.97 ± 0.13** | 162.76 ± 0.13 | **188.37 ± 0.14** | - |
| `EdgeTPU` | 10.81 ± 0.02 | 1.16 ± 0.02 | 0.48 ± 0.04 | **175.72 ± 0.05** | 177.36 ± 0.03 | **188.20 ± 0.03** | 1.00x |

## Pi 5 Energy Breakdown (J) & Thermal Telemetry

| Mode | Offline (J) | Head Train (J) | Sending (J) | Waiting (J) | Online Total (J) | End-to-End (J) | Avg Power (W) | Energy Red. | Max Temp / Throttled |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `CPU4` | 228.16 ± 1.11 | 5.48 ± 0.15 | 2.47 ± 0.74 | **536.08 ± 1.77** | 544.03 ± 1.51 | **772.30 ± 2.19** | 4.10 ± 0.01 | - | `56.5°C` (`0xf0000`) |
| `EdgeTPU` | 48.79 ± 0.26 | 5.40 ± 0.15 | 1.89 ± 0.16 | **571.76 ± 3.65** | 579.05 ± 3.60 | **627.94 ± 3.75** | 3.34 ± 0.02 | 1.23x | `52.7°C` (`0xf0000`) |

## Raw Files
- All 10 runs CSV: [`E4_all_runs.csv`](./E4_all_runs.csv)
- Aggregated summary CSV: [`E4_summary.csv`](./E4_summary.csv)
- Raw logs & FNB58 traces: [`mobilenet/raw_logs_E4/`](./mobilenet/raw_logs_E4/)
