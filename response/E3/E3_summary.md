# E3: Energy & Runtime With 1 and 5 Local Epochs (L = 0, 1 FL Round)

## Experimental Setup
- **Device:** Raspberry Pi 5 (headless, Coral Edge TPU on USB 3.0 `5000M`, `OPENBLAS_NUM_THREADS=1`) + MacBook Client 2
- **Protocol:** CIFAR-10 `80-20` split (`2,000` train / `500` test per client), `L = 0` linear head, **1 FL round** full run (offline extraction + 1 online round), **1 epoch (`10` iterations) & 5 epochs (`50` iterations)** verified in client logs, `5` seeds (`42–46`, Mean ± Std)
- **Pre-Run Thermal Gate:** Pi 5 cooled to **`≤ 58.0°C`** before starting every single seed
- **Energy Meter:** FNIRSI FNB58 (~100 Hz) + pre/post `vcgencmd` thermal/throttling

## MobileNetV1

| Epochs | Mode | Offline (s) | Head Train (s) | Comm (s) | End-to-End (s) | Offline (J) | Head Train (J) | Comm (J) | End-to-End (J) | Avg Power (W) | Speedup | Energy Red. | Start → Max Temp (`throttled`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `CPU4` | 28.16 ± 3.38 | 0.0180 ± 0.0118 | 0.518 ± 0.731 | **28.75 ± 4.20** | 219.64 ± 11.31 | 0.075 ± 0.038 | 2.41 ± 2.88 | **222.30 ± 14.43** | 7.79 ± 0.54 | - | - | `≤57.6°C → 74.1°C` (`0x0,0x80000,0xe0000`) |
| `1` | `EdgeTPU` | 11.42 ± 1.32 | 0.0136 ± 0.0016 | 0.188 ± 0.038 | **11.64 ± 1.30** | 51.33 ± 4.40 | 0.060 ± 0.007 | 0.84 ± 0.17 | **52.28 ± 4.32** | 4.50 ± 0.12 | 2.47x | 4.25x | `≤57.6°C → 59.3°C` (`0xe0000`) |
| `5` | `CPU4` | 26.39 ± 0.28 | 0.0580 ± 0.0016 | 0.256 ± 0.088 | **26.72 ± 0.34** | 231.57 ± 1.25 | 0.284 ± 0.027 | 1.65 ± 0.48 | **233.55 ± 1.47** | 8.74 ± 0.09 | - | - | `≤57.6°C → 74.7°C` (`0xe0000`) |
| `5` | `EdgeTPU` | 10.85 ± 0.01 | 0.0643 ± 0.0075 | 0.243 ± 0.039 | **11.16 ± 0.03** | 49.90 ± 0.19 | 0.270 ± 0.020 | 1.14 ± 0.17 | **51.35 ± 0.27** | 4.60 ± 0.02 | 2.39x | 4.55x | `≤57.6°C → 58.7°C` (`0xe0000`) |

## InceptionV3

| Epochs | Mode | Offline (s) | Head Train (s) | Comm (s) | End-to-End (s) | Offline (J) | Head Train (J) | Comm (J) | End-to-End (J) | Avg Power (W) | Speedup | Energy Red. | Start → Max Temp (`throttled`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `CPU4` | 316.54 ± 3.83 | 0.0232 ± 0.0007 | 0.343 ± 0.154 | **316.92 ± 3.84** | 2217.32 ± 14.92 | 0.106 ± 0.012 | 1.76 ± 0.67 | **2219.25 ± 14.66** | 7.00 ± 0.08 | - | - | `≤57.6°C → 81.2°C` (`0xe0000`) |
| `1` | `EdgeTPU` | 106.57 ± 2.18 | 0.0247 ± 0.0031 | 0.276 ± 0.063 | **106.88 ± 2.21** | 498.88 ± 8.24 | 0.104 ± 0.013 | 1.26 ± 0.28 | **500.30 ± 8.38** | 4.68 ± 0.02 | 2.97x | 4.44x | `≤57.6°C → 60.4°C` (`0xe0000`) |
| `5` | `CPU4` | 317.84 ± 2.23 | 0.1212 ± 0.0078 | 0.260 ± 0.076 | **318.23 ± 2.26** | 2214.43 ± 5.85 | 0.657 ± 0.029 | 1.41 ± 0.32 | **2216.56 ± 6.01** | 6.97 ± 0.05 | - | - | `≤57.6°C → 81.8°C` (`0xe0000`) |
| `5` | `EdgeTPU` | 105.61 ± 0.08 | 0.1140 ± 0.0090 | 0.254 ± 0.060 | **105.99 ± 0.07** | 495.59 ± 0.80 | 0.544 ± 0.045 | 1.25 ± 0.26 | **497.43 ± 0.76** | 4.69 ± 0.01 | 3.00x | 4.46x | `≤57.6°C → 60.9°C` (`0xe0000`) |

## Raw Files
- All 40 individual runs CSV: [`E3_all_runs.csv`](./E3_all_runs.csv)
- Aggregated summary CSV: [`E3_summary.csv`](./E3_summary.csv)
- mobilenet raw logs & FNB58 traces: [`mobilenet/raw_logs_E3/`](./mobilenet/raw_logs_E3/)
- inception_v3 raw logs & FNB58 traces: [`inception_v3/raw_logs_E3/`](./inception_v3/raw_logs_E3/)
