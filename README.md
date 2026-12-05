# RILA-Net: Window-Level Sensor Laws in a Causal Recurrence Network for Activity Recognition on Microcontrollers

**Authors:** Hoale Duc¹, Minhhuy Le¹,²\*
¹ Intelligent Communication System Laboratory (ICSLab), Phenikaa School of Engineering, Phenikaa University, Hanoi 12116, Vietnam
² Faculty of Electrical and Electronic Engineering, Phenikaa University, Hanoi 12116, Vietnam
\* Corresponding author: `huy.leminh@phenikaa-uni.edu.vn`

![RILA-Net Graphical Abstract](figures/fig11_graphical_abstract_landscape.png)

## Overview

**RILA-Net** (**R**ecurrence + **I**nvariant **LA**ws) is a compact causal network (**29.5k parameters**, geometric mean over held-out dataset shapes) for human activity recognition (HAR) on wearable microcontrollers. Two paths run in parallel and are fused by a linear head:

1. **Causal recurrence trunk (`RecurrenceBlock`).** Each sample is projected into learned 2-D planes. Soft recurrence rows and a differentiable diagonal-line determinism term are computed over the sparse past lags `{1, 2, 4, 6, 8, 12, 16, 24, 32, 48}`. Small ring buffers allow sample-by-sample streaming without storing an L×L recurrence matrix.
2. **Closed-form per-window sensor law path.** Each 3-axis sensor is treated as a small linear dynamical system. Ridge-regularised lagged operators and cross-sensor canonical correlations are fitted in closed form with explicit 3×3 adjugate inversions (no learned weights inside the fits). Only their characteristic invariants (tr, e₂, det) are passed on.
3. **Fusion head.** The time-averaged trunk output and the law features are normalised, concatenated and read by one linear layer.

![RILA-Net Architecture](figures/schem_architecture.png)

## Results

Protocol: leave-subjects-out WHAR Arena, 10 development and 8 held-out datasets (held-out set and frozen configurations fixed in a dated internal record before any held-out run), three training seeds.

| Comparison / metric | Result |
|---|---|
| RILA-Net vs. parameter-matched S4D (8 held-out datasets) | **+4.53 macro-F1**, 95% CI [+1.40, +7.65], 7/8 wins, Wilcoxon p = 0.016 |
| Law path over trunk alone (8 held-out datasets) | **+3.02 macro-F1**, 95% CI [+0.81, +5.23], 8/8 wins, p = 0.008 |
| Held-out mean macro-F1 (3 seeds) | 66.91 (S4D 62.38, trunk alone 63.88) |
| Position vs. published models (quoted single runs) | Within 1.6 points of the best published held-out mean (68.45) |
| Parameters (held-out geometric mean) | 29.5k, about 10× fewer than TinyHAR (296.4k) and about 78× fewer than DynamicWHAR (2301.8k) |

![Held-out head-to-head comparison](figures/fig01_heldout_head_to_head.png)

Scores are macro-F1 over all classes on people never seen in training. They are not comparable with accuracies from random window splits.

## On-device deployment (STM32L4R5ZI)

Measured on a NUCLEO-L4R5ZI board (Cortex-M4F @ 120 MHz) at the UCI-HAR shape (9 channels × 150 samples @ 50 Hz):

- **Streaming INT8 C kernel:** 44.9 KB Flash, 21.3 KB RAM, 1.37 ms per sample (6.8 % CPU at 50 Hz), decision 6.24 ms after the last sample of a window.
- **Agreement:** 100.0 % argmax agreement with PyTorch on the 868 test windows of split 0.
- **Vendor code generator (ST Edge AI, INT8):** 428.6 ms per window, versus 555.6 ms for S4D and 494.4 to 900.2 ms for TinyHAR, CNN-HAR and Triple-Cross-Attn.

![STM32L4R5ZI deployment](figures/fig12_mcu_deployment.png)

## Notes on scope

- Published-model numbers are quoted single runs from WHAR Arena; RILA-Net numbers are three-seed means.
- The development datasets were used for design, so only held-out results are confirmatory.
- Ablations on development data associate the cross-subject gain with closed-form second-order statistics of small channel groups; plain window statistics perform comparably there.
- The law-feature rotation invariance holds for the model input, not under per-channel z-scoring.
- Energy is estimated from the datasheet, and measurements cover one board and one dataset shape.

## Repository contents

```text
├── configs/models/lawnet_rec.yaml           # Frozen RILA-Net configuration
├── src/models/
│   ├── layers.py                            # RecurrenceBlock and closed-form 3x3 law layers
│   ├── round6.py                            # RILA-Net (lawnet_rec) architecture
│   ├── round8.py                            # Reference and ablation variants
│   └── registry.py                          # Model registry
├── tables/                                  # Summary CSV tables (dev, held-out, stats, cost, MCU)
└── figures/                                 # Key figures and graphical abstract
```

## Acknowledgments

We thank the creators and maintainers of the WHAR benchmark datasets (`whar-datasets`) and WHAR Arena (`whar-arena`), and the authors of the 18 public HAR datasets, for the dataset parsers, evaluation protocol and baseline benchmarks used here.
