# E1: 1-Round Online Measurement & Energy Consumption (L = 0, 10 Epochs, 5 Seeds)

## Experimental Setup
- **Device:** Raspberry Pi 5 (headless, Coral Edge TPU on USB 3.0 `5000M`, `OPENBLAS_NUM_THREADS=1`) + MacBook Client 2
- **Protocol:** CIFAR-10 `80-20` split (`2,000` train / `500` test per client), `L = 0` linear head, **1 online FL round**, `10` local epochs, `5` seeds (`42–46`, Mean ± Std)
- **Energy Meter:** FNIRSI FNB58 (~100 Hz) + pre/post `vcgencmd` thermal/throttling

## Results Summary

| Backbone | Mode | Offline (s) | Head Train (s) | Comm (s) | End-to-End (s) | Offline (J) | Head Train (J) | Comm (J) | End-to-End (J) | Avg Power (W) | Speedup | Energy Red. | Max Temp / Throttled |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV1** | `CPU4` | 28.23 ± 2.41 | 0.12 ± 0.00 | 0.20 ± 0.03 | **28.56 ± 2.39** | 235.43 ± 7.25 | 0.67 ± 0.05 | 1.33 ± 0.19 | **237.48 ± 7.16** | 8.35 ± 0.47 | - | - | `79.0°C` (`0xf0000`) |
| **MobileNetV1** | `EdgeTPU` | 10.84 ± 0.03 | 0.12 ± 0.01 | 0.23 ± 0.06 | **11.20 ± 0.06** | 51.02 ± 0.65 | 0.58 ± 0.03 | 1.13 ± 0.26 | **52.78 ± 0.54** | 4.71 ± 0.07 | 2.55x | 4.50x | `69.2°C` (`0xf0000`) |
| **InceptionV3** | `CPU4` | 328.87 ± 13.49 | 0.24 ± 0.01 | 0.33 ± 0.05 | **329.46 ± 13.52** | 2211.97 ± 10.44 | 1.35 ± 0.06 | 1.72 ± 0.25 | **2215.10 ± 10.48** | 6.73 ± 0.26 | - | - | `81.8°C` (`0xf0000`) |
| **InceptionV3** | `EdgeTPU` | 105.53 ± 0.05 | 0.21 ± 0.01 | 0.35 ± 0.04 | **106.10 ± 0.08** | 499.84 ± 6.42 | 1.16 ± 0.02 | 1.67 ± 0.20 | **502.73 ± 6.59** | 4.74 ± 0.06 | 3.11x | 4.41x | `67.5°C` (`0xf0000`) |

## Raw Files
- All 20 individual runs CSV: [`E1_all_runs.csv`](./E1_all_runs.csv)
- Aggregated summary CSV: [`E1_summary.csv`](./E1_summary.csv)
- mobilenet raw logs & FNB58 traces: [`mobilenet/raw_logs_E1/`](./mobilenet/raw_logs_E1/)
- inception_v3 raw logs & FNB58 traces: [`inception_v3/raw_logs_E1/`](./inception_v3/raw_logs_E1/)
