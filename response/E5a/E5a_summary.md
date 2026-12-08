# E5a: Raspberry Pi 5 Offline-Only Feature Extraction Summary

## Experimental Setup
- **Device:** Raspberry Pi 5 (headless; HDMI/mouse/keyboard unplugged)
- **Accelerator:** Google Coral Edge TPU USB Accelerator connected to **USB 3.0 (`5000M`)** (`libedgetpu1-std 16.0`)
- **Workload:** Offline feature extraction only (**0 online FL rounds**), `2,000` CIFAR-10 training images (`client1_data`, `80/20` split, `seed = 42`)
- **Power / Energy Meter:** FNIRSI FNB58 sampled at ~100 Hz
- **Thermal / Throttling:** `vcgencmd measure_temp` & `vcgencmd get_throttled` recorded before and after each run (outside timed intervals)
- **Environment Snapshot:** [`../env/pi5_env.txt`](../env/pi5_env.txt)

---

## Results (`CPU4` vs. `EdgeTPU`)

| Backbone | Mode | Load (s) | Extract (s) | Offline Total (s) | Load Energy (J) | Extract Energy (J) | Offline Total Energy (J) | Avg Power (W) | Temp Before → After | `throttled` Before → After | Speedup | Energy Reduction |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV1** | `CPU4` | `0.001` | `25.430` | `25.431` | `0.017` | `203.446` | `203.463` | `8.001` | `47.2°C → 70.3°C` | `0x0 → 0x0` | — | — |
| **MobileNetV1** | `EdgeTPU` | `4.980` | `8.310` | **`13.290`** | `19.835` | `38.102` | **`57.937`** | `4.360` | `63.1°C → 57.1°C` | `0x0 → 0x0` | **`1.91×`** | **`3.51×`** |
| **InceptionV3** | `CPU4` | `1.877` | `307.050` | `308.927` | `8.416` | `2,228.986` | `2,237.402` | `7.242` | `57.1°C → 81.8°C` | `0x0 → 0xe0000` | — | — |
| **InceptionV3** | `EdgeTPU` | `6.893` | `102.860` | **`109.753`** | `29.588` | `488.397` | **`517.985`** | `4.720` | `77.9°C → 64.8°C` | `0xe0000 → 0xe0000` | **`2.81×`** | **`4.32×`** |

---

## Thermal & Throttle Notes
- **`0xe0000`** (`0x20000 | 0x40000 | 0x80000`) indicates **no under-voltage** (bits 0 and 16 are `0`), while **historical arm frequency capping, thermal throttling, and soft temperature limit occurred** during `InceptionV3 CPU4` when SoC temperature reached **`81.8°C`**.
- On both backbones, **EdgeTPU reduced board power (`4.36–4.72 W` vs. `7.24–8.00 W`) and cooled the SoC** (`63.1°C → 57.1°C` for MobileNetV1; `77.9°C → 64.8°C` for InceptionV3).

## Raw Files
- Summary CSV: [`E5a_summary.csv`](./E5a_summary.csv)
- MobileNetV1 raw logs & FNB58 traces: [`mobilenet/`](./mobilenet/)
- InceptionV3 raw logs & FNB58 traces: [`inception_v3/`](./inception_v3/)
- Pi 5 environment snapshot: [`../env/pi5_env.txt`](../env/pi5_env.txt)
