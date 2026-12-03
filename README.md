# RILA-Net: Window-Level Sensor Laws in a Causal Recurrence Network for Activity Recognition on Microcontrollers

**Authors:** Hoale Duc¹, Minhhuy Le¹,²\*  
**Affiliations:**  
¹ Intelligent Communication System Laboratory (ICSLab), Phenikaa School of Engineering, Phenikaa University, Hanoi 12116, Vietnam  
² Faculty of Electrical and Electronic Engineering, Phenikaa University, Hanoi 12116, Vietnam  
\* Corresponding author: `huy.leminh@phenikaa-uni.edu.vn`

---

> **Release Notice:**  
> This public repository currently provides the **core RILA-Net model implementation** and **key benchmark & microcontroller deployment results** accompanying our manuscript under review at *Internet of Things; Engineering Cyber Physical Human Systems* (Elsevier).  
> **The full codebase**—including training and evaluation pipelines, pre-registered experiment records, ablation scripts, and the STM32 streaming INT8 C kernel—**will be made publicly available upon acceptance of the paper.**

---

![RILA-Net Graphical Abstract](figures/fig11_graphical_abstract_landscape.png)

## Overview

**RILA-Net** (**R**ecurrence + **I**nvariant **LA**ws) is a compact, causal neural network (**29.5k parameters**, geometric mean over held-out datasets) designed for real-time human activity recognition (HAR) on wearable microcontrollers. It combines two complementary paths in parallel:

1. **Causal Recurrence Trunk (`RecurrenceBlock`):** Projects each sample into learned 2-D embedding planes and computes soft recurrence-plot rows together with a differentiable diagonal-line determinism feature over sparse past lags `{1, 2, 4, 6, 8, 12, 16, 24, 32, 48}` using small ring buffers for sample-by-sample streaming.
2. **Closed-Form Per-Window Sensor Law Path:** Models each 3-axis sensor as a small linear dynamical system, fits ridge-regularised lagged operators and cross-sensor canonical correlations in closed form via explicit $3\times3$ adjugate inversions (no learned weights inside the operator fits), and passes forward only their characteristic polynomial invariants $(\mathrm{tr}, e_2, \det)$.
3. **Lightweight Fusion Head:** Normalises and concatenates the time-averaged trunk output with the law features through a single linear classifier.

![RILA-Net Architecture](figures/schem_architecture.png)

## Key Results (Leave-Subjects-Out WHAR Arena Protocol)

Evaluated across **18 WHAR Arena datasets** (10 development + **8 pre-registered held-out datasets**) under strict person-disjoint splits:

| Comparison / Metric | Result |
|---|---|
| **RILA-Net vs. parameter-matched S4D** (8 held-out datasets) | **+4.53 macro-F1** (95% CI `[+1.40, +7.65]`, 7/8 wins, Wilcoxon $p = 0.016$) |
| **Law path over recurrence trunk alone** (8 held-out datasets) | **+3.02 macro-F1** (95% CI `[+0.81, +5.23]`, 8/8 wins, Wilcoxon $p = 0.008$) |
| **Held-out mean macro-F1** (3 seeds) | **66.91%** (vs. 62.38% S4D, 63.88% trunk alone; on par with TinyHAR 67.40% at 296.4k params) |
| **Parameter count** (held-out geometric mean) | **29.5k** (~10× smaller than TinyHAR, ~78× smaller than DynamicWHAR) |

![Held-out Head-to-Head Comparison](figures/fig01_heldout_head_to_head.png)

## On-Device Microcontroller Deployment (STM32L4R5ZI)

Measured on an **STM32 NUCLEO-L4R5ZI** board (ARM Cortex-M4F @ 120 MHz, UCI-HAR shape: 9 channels × 150 samples @ 50 Hz):

- **Streaming INT8 C Kernel:** **44.9 KB Flash**, **21.3 KB RAM**, **1.37 ms/sample** (**6.8% CPU** at 50 Hz), **6.24 ms** post-window decision latency, **100.0%** argmax agreement with PyTorch on split-0 test windows.

![STM32L4R5ZI Microcontroller Deployment](figures/fig12_mcu_deployment.png)

## Repository Contents (Pre-Acceptance Release)

```text
├── configs/models/lawnet_rec.yaml           # Frozen RILA-Net model configuration
├── src/models/
│   ├── layers.py                            # RecurrenceBlock & closed-form 3x3 law layers
│   ├── round6.py                            # RILA-Net (lawnet_rec) architecture
│   ├── round8.py                            # Reference & ablation variants
│   └── registry.py                          # Model registry
├── tables/                                  # Summary CSV tables (dev, held-out, stats, cost, MCU)
└── figures/                                 # Key paper figures & graphical abstract
```

Full code and reproducibility artifacts will be released here upon acceptance.

## Acknowledgments

We gratefully acknowledge the creators and maintainers of the WHAR benchmark datasets (`whar-datasets`) and **WHAR Arena** (`whar-arena`), as well as the authors of the 18 public HAR datasets, for providing the standardised dataset parsers, evaluation protocol, and open-source baseline benchmarks used in this work.
