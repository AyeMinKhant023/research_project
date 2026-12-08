# E3: Energy & Runtime With 1 and 5 Local Epochs (L = 0, 1 FL Round)

## Experimental Setup
- **Device:** Raspberry Pi 5 (headless, Coral Edge TPU on USB 3.0 `5000M`, `OPENBLAS_NUM_THREADS=1`) + MacBook Client 2
- **Protocol:** CIFAR-10 `80-20` split (`2,000` train / `500` test per client), `L = 0` linear head, **1 FL round** full run (offline extraction + 1 online round), **1 & 5 local epochs**, `5` seeds (`42–46`, Mean ± Std)
- **Energy Meter:** FNIRSI FNB58 (~100 Hz) + pre/post `vcgencmd` thermal/throttling

## MobileNetV1

| Epochs | Mode | Offline (s) | Head Train (s) | Comm (s) | End-to-End (s) | Offline (J) | Head Train (J) | Comm (J) | End-to-End (J) | Avg Power (W) | Speedup | Energy Red. | Max Temp / Throttled |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `CPU4` | 28.89 ± 2.31 | 0.12 ± 0.00 | 0.23 ± 0.05 | **29.25 ± 2.30** | 217.95 ± 6.67 | 0.54 ± 0.06 | 1.24 ± 0.25 | **219.78 ± 6.64** | 7.54 ± 0.49 | - | - | `77.9°C` (`0x80000,0xe0000`) |
| `1` | `EdgeTPU` | 11.36 ± 1.20 | 0.12 ± 0.01 | 0.22 ± 0.03 | **11.70 ± 1.20** | 52.87 ± 4.55 | 0.57 ± 0.03 | 1.08 ± 0.13 | **54.56 ± 4.55** | 4.67 ± 0.12 | 2.50x | 4.03x | `69.2°C` (`0xe0000`) |
| `5` | `CPU4` | 31.25 ± 2.32 | 0.13 ± 0.01 | 0.22 ± 0.02 | **31.61 ± 2.34** | 240.55 ± 3.09 | 0.66 ± 0.04 | 1.30 ± 0.13 | **242.57 ± 3.20** | 7.70 ± 0.50 | - | - | `80.7°C` (`0xe0000`) |
| `5` | `EdgeTPU` | 10.82 ± 0.01 | 0.11 ± 0.00 | 0.20 ± 0.04 | **11.14 ± 0.03** | 51.64 ± 1.35 | 0.57 ± 0.03 | 1.01 ± 0.15 | **53.27 ± 1.43** | 4.78 ± 0.12 | 2.84x | 4.55x | `71.9°C` (`0xe0000`) |

## InceptionV3

| Epochs | Mode | Offline (s) | Head Train (s) | Comm (s) | End-to-End (s) | Offline (J) | Head Train (J) | Comm (J) | End-to-End (J) | Avg Power (W) | Speedup | Energy Red. | Max Temp / Throttled |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `CPU4` | 324.55 ± 7.24 | 0.23 ± 0.02 | 1.74 ± 1.98 | **326.53 ± 8.03** | 2224.89 ± 24.26 | 1.30 ± 0.06 | 8.68 ± 9.83 | **2234.95 ± 28.62** | 6.85 ± 0.19 | - | - | `80.1°C` (`0xe0000,0xf0000`) |
| `1` | `EdgeTPU` | 106.43 ± 2.01 | 0.22 ± 0.01 | 0.86 ± 0.84 | **107.52 ± 2.78** | 502.73 ± 15.54 | 1.16 ± 0.01 | 3.73 ± 3.23 | **507.66 ± 18.44** | 4.72 ± 0.05 | 3.04x | 4.40x | `64.2°C` (`0xf0000`) |
| `5` | `CPU4` | 327.48 ± 9.09 | 0.24 ± 0.02 | 0.49 ± 0.15 | **328.22 ± 9.13** | 2230.90 ± 14.08 | 1.36 ± 0.06 | 2.44 ± 0.79 | **2234.77 ± 13.67** | 6.81 ± 0.17 | - | - | `81.2°C` (`0xf0000`) |
| `5` | `EdgeTPU` | 105.54 ± 0.02 | 0.22 ± 0.01 | 0.31 ± 0.06 | **106.09 ± 0.08** | 497.65 ± 6.86 | 1.17 ± 0.01 | 1.51 ± 0.26 | **500.38 ± 7.10** | 4.72 ± 0.06 | 3.09x | 4.47x | `65.3°C` (`0xf0000`) |

## Raw Files
- All 40 individual runs CSV: [`E3_all_runs.csv`](./E3_all_runs.csv)
- Aggregated summary CSV: [`E3_summary.csv`](./E3_summary.csv)
- mobilenet raw logs & FNB58 traces: [`mobilenet/raw_logs_E3/`](./mobilenet/raw_logs_E3/)
- inception_v3 raw logs & FNB58 traces: [`inception_v3/raw_logs_E3/`](./inception_v3/raw_logs_E3/)
