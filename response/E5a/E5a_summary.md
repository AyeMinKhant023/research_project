# E5a: Raspberry Pi 5 Offline Feature Extraction & Saved `.npz` Archives

## Extracted Feature Files (`.npz`)
All `2,500` CIFAR-10 images in `client1_data` (`250` per class across `10` classes) were extracted directly on **Raspberry Pi 5** for both `CPU4` and `EdgeTPU` (USB 3.0 `5000M`). Each `.npz` file contains `embeddings` (`float32`), `labels` (`int64`), `class_names`, and `image_paths`.

| Backbone | Mode | File | Shape | Dtype | Size (MB) | Keys |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **MobileNetV1** | `CPU4` | [`mobilenet/CPU4_features.npz`](./mobilenet/CPU4_features.npz) | `(2500, 1024)` | `float32` | `2.874` | `embeddings`, `labels`, `class_names`, `image_paths` |
| **MobileNetV1** | `EdgeTPU` | [`mobilenet/EdgeTPU_features.npz`](./mobilenet/EdgeTPU_features.npz) | `(2500, 1024)` | `float32` | `2.879` | `embeddings`, `labels`, `class_names`, `image_paths` |
| **InceptionV3** | `CPU4` | [`inception_v3/CPU4_features.npz`](./inception_v3/CPU4_features.npz) | `(2500, 2048)` | `float32` | `5.483` | `embeddings`, `labels`, `class_names`, `image_paths` |
| **InceptionV3** | `EdgeTPU` | [`inception_v3/EdgeTPU_features.npz`](./inception_v3/EdgeTPU_features.npz) | `(2500, 2048)` | `float32` | `5.483` | `embeddings`, `labels`, `class_names`, `image_paths` |

---

## `CPU4` vs. `EdgeTPU` Feature Comparison (`2,500` Samples)

| Backbone | Feature Dim | Mean Abs Diff | Max Abs Diff | RMSE | Mean Cosine Similarity | Min Cosine Similarity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV1** | `1,024` | `0.021884` | `0.470569` | `0.038827` | **`0.999376`** | `0.997867` |
| **InceptionV3** | `2,048` | `0.017004` | `0.372747` | `0.026718` | **`0.998623`** | `0.995952` |

*(Raw metrics JSON: [`E5a_feature_comparison.json`](./E5a_feature_comparison.json))*

---

## Supporting Offline Runtime, Energy & Thermal Measurements (`2,000` Train Samples, `seed = 42`)
- **Device:** Raspberry Pi 5 (headless, Coral Edge TPU on USB 3.0 `5000M`, `libedgetpu1-std 16.0`)
- **Meter & Telemetry:** FNIRSI FNB58 (~100 Hz); `vcgencmd measure_temp` & `vcgencmd get_throttled` captured before and after each run (outside timed intervals)
- **Environment Snapshot:** [`../env/pi5_env.txt`](../env/pi5_env.txt)

| Backbone | Mode | Load (s) | Extract (s) | Offline Total (s) | Load Energy (J) | Extract Energy (J) | Offline Total Energy (J) | Avg Power (W) | Temp Before → After | `throttled` Before → After | Speedup | Energy Reduction |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV1** | `CPU4` | `0.001` | `25.430` | `25.431` | `0.017` | `203.446` | `203.463` | `8.001` | `47.2°C → 70.3°C` | `0x0 → 0x0` | — | — |
| **MobileNetV1** | `EdgeTPU` | `4.980` | `8.310` | **`13.290`** | `19.835` | `38.102` | **`57.937`** | `4.360` | `63.1°C → 57.1°C` | `0x0 → 0x0` | **`1.91×`** | **`3.51×`** |
| **InceptionV3** | `CPU4` | `1.877` | `307.050` | `308.927` | `8.416` | `2,228.986` | `2,237.402` | `7.242` | `57.1°C → 81.8°C` | `0x0 → 0xe0000` | — | — |
| **InceptionV3** | `EdgeTPU` | `6.893` | `102.860` | **`109.753`** | `29.588` | `488.397` | **`517.985`** | `4.720` | `77.9°C → 64.8°C` | `0xe0000 → 0xe0000` | **`2.81×`** | **`4.32×`** |

- **`0xe0000`** (`0x20000 | 0x40000 | 0x80000`) indicates **no under-voltage** (bits 0 and 16 are `0`), while historical frequency capping / thermal throttling occurred during `InceptionV3 CPU4` when SoC temperature reached **`81.8°C`**.
- Summary CSV: [`E5a_summary.csv`](./E5a_summary.csv)
