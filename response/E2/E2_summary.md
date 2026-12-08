# E2: Layer-1 ($L = 1$) Accuracy Evaluation & Comparison vs. $L = 0$

## Experimental Setup
- **Protocol:** Identical 2-client (`Pi 5` + `MacBook`), 80–20 split (`2,000` train / `500` test per client), `40` FL rounds, `10` local epochs/round, batch size `200`, lr `1e-2`, across `5` seeds (`42, 43, 44, 45, 46`)
- **Head Architecture:** $L = 1$ hidden layer of `512` neurons + ReLU → 10-class Softmax (`529,930` params / `2.12 MB` for MobileNetV1; `1,054,218` params / `4.22 MB` for InceptionV3)
- **Pi 5 Telemetry:** `54.3°C`, `throttled=0x0` after completing all 20 trials (`OPENBLAS_NUM_THREADS=1` on Pi 5)

---

## Round 40 Accuracy Comparison: $L = 0$ vs. $L = 1$ vs. $L = 12$ (5-Seed Mean ± Std)

| Backbone | Mode | $L = 0$ Test Acc (%) | $L = 1$ Test Acc (%) | $\Delta$ ($L=1 - L=0$) | $L = 12$ Test Acc (%) | $L = 1$ Train Acc (%) | $L = 1$ Test Loss (vs. $L=0$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV1** | `CPU4` | `70.32 ± 3.17` | **`69.24 ± 3.58`** | `-1.08 pp` | `65.16 ± 3.42` | `93.80` *(vs. `83.40`)* | `0.8745` *(vs. `0.8462`)* |
| **MobileNetV1** | `EdgeTPU` | `70.40 ± 3.52` | **`69.44 ± 3.50`** | `-0.96 pp` | `65.44 ± 3.21` | `93.90` *(vs. `83.59`)* | `0.8743` *(vs. `0.8451`)* |
| **InceptionV3** | `CPU4` | `81.16 ± 1.26` | **`81.60 ± 1.96`** | `+0.44 pp` | `78.72 ± 1.63` | `96.72` *(vs. `91.76`)* | `0.5727` *(vs. `0.5544`)* |
| **InceptionV3** | `EdgeTPU` | `81.48 ± 1.15` | **`81.36 ± 1.68`** | `-0.12 pp` | `78.60 ± 1.73` | `96.74` *(vs. `91.72`)* | `0.5741` *(vs. `0.5555`)* |

---

## Per-Seed Round 40 Test Accuracy ($L = 1$, %)

| Backbone | Mode | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean ± Std | Peak Mean (Round) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV1** | `CPU4` | `68.80` | `68.40` | `73.40` | `64.00` | `71.60` | `69.24 ± 3.58` | `70.12 ± 3.58` (R38) |
| **MobileNetV1** | `EdgeTPU` | `69.40` | `67.40` | `73.40` | `64.80` | `72.20` | `69.44 ± 3.50` | `70.20 ± 2.86` (R39) |
| **InceptionV3** | `CPU4` | `79.60` | `83.20` | `81.80` | `79.60` | `83.80` | `81.60 ± 1.96` | `81.96 ± 2.23` (R35) |
| **InceptionV3** | `EdgeTPU` | `79.80` | `82.60` | `81.40` | `79.60` | `83.40` | `81.36 ± 1.68` | `81.76 ± 1.75` (R37) |

---

## Key Takeaways ($L = 1$ vs. $L = 0$)
1. **No accuracy improvement overall:** On MobileNetV1, $L = 1$ drops test accuracy by **`0.96–1.08 pp`** compared to $L = 0$. On InceptionV3, `EdgeTPU` drops **`0.12 pp`** (`81.48% → 81.36%`), while `CPU4` shows only `+0.44 pp` (`81.16% → 81.60%`), well within noise (`±1.96 pp`).
2. **Early overfitting already appears at $L = 1$:** Across all 4 configurations, $L = 1$ raises training accuracy (`83.4% → 93.8%` on MobileNetV1, `91.7% → 96.7%` on InceptionV3) while slightly **increasing test loss** (`0.846 → 0.875` and `0.555 → 0.574`), reinforcing that the linear head ($L = 0$) remains optimal.
3. **EdgeTPU vs. CPU4 parity holds at $L = 1$:** Mean accuracies differ by only `0.20–0.24 pp`.

## Files
- **MobileNetV1 $L=1$ CSVs & Plots:** [`mobilenet/`](./mobilenet/) (`accuracy_L1_rounds_CPU4_pi5_v2.csv`, `accuracy_L1_rounds_ETPU_pi5_v2.csv`, `graph_accuracy_L1_pi5_v2.png`)
- **InceptionV3 $L=1$ CSVs & Plots:** [`inception_v3/`](./inception_v3/) (`accuracy_L1_rounds_CPU4_pi5_v2.csv`, `accuracy_L1_rounds_ETPU_pi5_v2.csv`, `graph_accuracy_L1_pi5_v2.png`)
